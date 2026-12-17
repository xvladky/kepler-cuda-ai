# FP32 FlashAttention Kernel Architecture for NVIDIA Kepler (`sm_30`)

This document details the design, memory hierarchy optimizations, and hardware trade-offs behind the custom `GGML_OP_FLASH_ATTN_EXT` implementation (`fattn.cu`) targeting first-generation NVIDIA Kepler (`sm_30`, Compute Capability 3.0) GPUs under CUDA 10.2.

---

## 1. Architectural Constraints on Kepler (`sm_30`)

Upstream GGML FlashAttention kernels rely on hardware features introduced in Volta (`sm_70`) and Turing (`sm_75`):
* **Tensor Cores (`mma.sync`):** Absent on Kepler. All matrix operations execute on standard FP32 CUDA cores (SIMT).
* **Native Half-Precision ALUs:** `sm_30` lacks native FP16 arithmetic (`__hadd2`, `__hfma2`). Emulating FP16 math in software is slower than native FP32 execution and risks exponent overflow (`±65504`) in modern DiT models.
* **Shared Memory & Bank Width:** Each Kepler SMX provides **48 KB** of shared memory organized into **32 banks** (configurable to 4-byte or 8-byte mode). Unpadded power-of-two strides (such as `128` floats) cause severe 32-way bank conflicts during warp-strided access.
* **Register File Pressure:** GK208 (`sm_30`) enforces strict per-thread register limits for maintaining active warp occupancy across its 192 CUDA cores per SMX.

---

## 2. Dual-Kernel Dispatch Strategy

To balance shared-memory bandwidth savings against register pressure across varying head dimensions (`DKQ`, `DV`), `launch_sm30_fattn_typed` dispatches between two specialized execution paths:

| Head Dimension | Kernel Path | Shared Memory / Block | Registers / Thread (`Q` + `O`) | Primary Workloads |
| :--- | :--- | :---: | :---: | :--- |
| **`D <= 128`** | `flash_attn_ext_sm30_tiled128_kernel` | **16,512 B (~16.1 KB)** | 4 + 4 = **8 floats** | Qwen-Image 2.1 DiT (`D=128`), Llama-3, Qwen3-8B |
| **`128 < D <= 256`** | `flash_attn_ext_sm30_kernel<..., 8>` | **0 B** (Direct Register) | 8 + 8 = **16 floats** | Qwen3.5-4B hybrid attention layers (`D=256`) |

### Why `D = 256` Uses Direct-Register Execution
Empirical benchmarking on `Qwen3.5-4B` (`head_dim = 256`) demonstrated that shared-memory tiling with `TILE_KV = 8` (`2 * 8 * 257 * 4 B = 16,448 B`) increases per-thread register usage (`16` floats for `Q`/`O` plus tile indices) and doubles `__syncthreads()` barrier frequency per KV token, reducing prefill throughput (`17.66 t/s` vs. `19.25 t/s`). Keeping `128 < D <= 256` on the barrier-free register path avoids register spilling while preserving `O(N)` VRAM complexity.

---

## 3. Shared-Memory Tiling & Memory Optimizations (`D <= 128`)

### A. Bank-Conflict-Free Padding (`16 x 129`)
The tiled kernel launches blocks of `dim3(32, 4, 1)` (4 warps = 128 threads, processing 4 query rows per block) and caches `TILE_KV = 16` rows of `K` and `V` in shared memory:

```cpp
__shared__ float s_K[16][129];
__shared__ float s_V[16][129];
```

Adding a 1-element pad (`PAD_D = 129`) shifts each row by one 32-bit bank, ensuring conflict-free access when 32 lanes of a warp read `s_K[r][lane + i * 32]` simultaneously. Total shared memory per block is `16,512 B`, allowing two concurrent blocks (8 warps) per SMX within the 48 KB hardware limit.

### B. Vectorized Global-to-Shared Loads (`float4` / `half2`)
When the innermost tensor stride is contiguous (`k_nb0 == sizeof(T_K)`) and row pointers satisfy 16-byte (`float4`) or 4-byte (`half2`) alignment, all 128 threads cooperatively load the entire `16 x 128` tile in **4 vectorized iterations** instead of 16 scalar loads, reducing DDR3 memory transaction overhead by 4×. Non-contiguous sliced tensor views (common in DiT architectures) automatically fall back to explicit byte-offset loads (`nb0..nb3`).

### C. Warp-Cooperative Causal Tile Skipping (`__syncthreads_or`)
During causal autoregressive prefill (`llama.cpp`), upper-triangular tiles are masked with `-INF` (`<= -65000.0f`). Before loading `s_K` and `s_V` from global VRAM, lanes `0..15` of each warp check their corresponding mask entries and vote via a single hardware reduction instruction:

```cpp
if (!__syncthreads_or(has_unmasked)) {
    continue;
}
```

If all 4 warps in a block have fully masked columns across `[kv_start, kv_start + 16)`, the entire tile load and both `__syncthreads()` barriers are bypassed.

---

## 4. Numerical Stability & Online Softmax

* **Full FP32 Accumulation:** `Q`, `K`, `V`, running maximum `M`, and denominator `S` are accumulated strictly in FP32. FP16 inputs are sanitized (`isnan` -> `0.0f`, clamped to `±65504.0f`) upon load.
* **Warp-Shuffle Dot Product:** Query-key dot products across `D` are reduced across the 32 lanes of each warp via `__shfl_xor_sync(0xffffffff, val, offset)` without touching shared memory.
* **Supported Features:** Grouped-Query Attention (`rk2`, `rk3`, `rv2`, `rv3`), ALiBi positional slopes (`max_bias`), logit softcapping (`tanhf`), `F16`/`F32` masks, and arbitrary 4D byte strides (`nb0..nb3`).

---

## 5. Diffusion Performance Trade-Offs (`fa=on` vs. `fa=off`)

Benchmarks on **Qwen-Image 2.1 Turbo** (`512x512`, `8` steps, `qwen_image_2_1_prefix_cache_type=f32`) highlight the trade-off between memory footprint and cuBLAS throughput on Kepler:

| Mode | Compute Buffer VRAM | Step 1 (Cold) | Step 2+ (Steady) | Recommendation |
| :--- | :---: | :---: | :---: | :--- |
| **`--flash-attn off`** | 464.48 MB | 159.27 s/it | **76.06 s/it** | Fastest at `<= 512x512` (uses assembly `cublasSgemm`) |
| **`--flash-attn on`** | **431.68 MB** (-32.8 MB) | 372.96 s/it | 216.47 s/it | Prevents `O(N^2)` VRAM spikes at higher resolutions |

At moderate resolutions (`<= 512x512`), `--flash-attn off` leverages NVIDIA's hand-tuned assembly `cublasSgemm` routines for higher throughput while fitting within 4 GB VRAM. At higher resolutions or with multiple high-res reference images, `--flash-attn on` keeps attention memory linear (`O(N)`) and prevents out-of-memory failures.

### Resolution Scaling & SFU Bottleneck Analysis (`384x384` vs. `512x512`)

In multimodal DiT edit mode (`Qwen-Image 2.1` with a matching-resolution reference image), the total attention token sequence length is $N = N_{\text{latent}} + N_{\text{ref}} + N_{\text{text}}$:
* **`384x384` (`97.86 s/it`):** $576 + 576 + 80 \approx 1,232$ tokens.
* **`512x512` (`242.75 s/it`):** $1,024 + 1,024 + 80 \approx 2,128$ tokens ($1.78\times$ pixel count, but $(2128 / 1232)^2 \approx \mathbf{2.98\times}$ attention operations due to $O(N^2)$ scaling).

#### SFU Reduction & 4-Way KV Unrolling (Implemented)
On Kepler `sm_30`, Special Function Units (SFUs executing `expf()`) are limited to **32 operations per clock per SMX** (versus 192 FP32 ALU cores). Currently, all 32 lanes in a warp redundantly compute identical scalar `expf()` values per KV row, and rescale `o_acc` on every single KV step. Computing `expf()` exclusively on `lane == 0` (broadcasting via `__shfl_sync`) and unrolling 4 KV rows per online-softmax rescaling step for unmasked DiT attention (`mask_base == nullptr`) reduces SFU pressure by up to **32×** and accumulator rescaling overhead by **4×**.

### GQA-4 KV-Tile Sharing & Ballot Mask Precomputation
* **GQA-4 Shared KV Path (`flash_attn_ext_sm30_gqa4_tiled128_kernel`):** When the GQA ratio is divisible by 4 (`rk2 % 4 == 0`, e.g., `Qwen3-4B` and `Qwen3-8B` with 32 Q heads and 8 KV heads), each 4-warp block processes **4 GQA query heads of a single query token simultaneously**, loading `K` and `V` tiles (`TILE_KV = 20`, `20.15 KB` SMEM) once instead of 4× from 128-bit DDR3 VRAM.
* **Warp-Ballot Mask Precomputation (`__ballot_sync`):** Instead of reading mask values from global VRAM on every KV step, each warp scans its mask row via `__ballot_sync` at block entry to compute `first_kv`, `last_kv`, and `all_zero_mask`, enabling early loop termination (`kv_start <= last_kv`) and unmasked 4-way unrolled execution across all off-diagonal causal tiles.
