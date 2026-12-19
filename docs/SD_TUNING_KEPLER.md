# Tuning `stable-diffusion.cpp` for NVIDIA Kepler (`sm_30`, 4 GB VRAM)

This guide explains the recommended CLI flags and memory strategies for running modern Diffusion Transformer (DiT) architectures—such as **Qwen-Image 2.1 Turbo + Qwen3-VL 8B**—on legacy **Kepler (`sm_30`)** GPUs constrained to 4 GB of VRAM.

---

## 1. Hardware Constraints of Kepler (`sm_30`)

Compared to modern GPUs, `sm_30` has three architectural bottlenecks that dictate optimal `ggml` / `stable-diffusion.cpp` settings:

1. **No Native `FP16` Compute:** Kepler can store `FP16` values in memory, but lacks native half-precision ALUs and Tensor Cores. Every `FP16` operation must be unpacked to `FP32` in registers and converted back, making emulated `FP16` slower than pure `FP32`.
2. **No `DP4A` Integer Dot-Product Instructions:** Complex block quantizations (`K-quants` such as `Q3_K` or `Q4_K_M`) are dequantized in software using multiple `FP32` instructions.
3. **4 GB VRAM & 48 KB Shared Memory per SM:** Multimodal DiT + VLM pipelines exceed 4 GB VRAM and rely on `ggml_graph_cut` to partition the compute graph into dozens of segments streamed dynamically between system RAM and VRAM over PCIe.

---

## 2. Reference Docker Command (`sd-cli`)

The following command runs **Qwen-Image 2.1 Turbo** with **Qwen3-VL 8B** inside 4 GB VRAM (~3.45 GB peak VRAM on a GT 740M) using native `sm_30` FlashAttention, tiled CPU VAE decoding, and an FP32 prefix cache:

```bash
docker run --rm -it --runtime=nvidia \
  -e GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32 \
  -v /path/to/models:/models \
  kepler-sd:fa \
  --diffusion-model /models/qwen-image-2.1-turbo-Q4_K_M.gguf \
  --llm /models/Qwen3VL-8B-Instruct-Q4_K_S.gguf \
  --llm_vision /models/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf \
  --vae /models/qwen_image_2.1_vae_bf16.safetensors \
  --model-args qwen_image_2_1_prefix_cache_type=f32 \
  -p "Natural raw photograph, preserve exact photographic realism, fine natural skin texture, subtle film grain, and original lighting." \
  -r /models/input_512x512.png \
  -W 512 -H 512 \
  --steps 4 \
  --cfg-scale 1.0 \
  --sigmas qwen-image-2.1-turbo \
  --sampling-method euler \
  --flash-attn diffusion=on,te=off,vae=off \
  --offload-to-cpu \
  --clip-on-cpu \
  --backend vae=cpu \
  --vae-tiling \
  --vae-tile-size 256 \
  -o /models/output.png
```

---

## 3. Breakdown of Key Parameters

### Precision & Cache Tuning (`sm_30` Specifics)
* **`--model-args qwen_image_2_1_prefix_cache_type=f32`**
  Forces a 32-bit cache for prefix/conditioning tokens (especially beneficial when passing reference images via `-r`). Eliminates `f16 <-> f32` conversion overhead inside attention kernels for a negligible VRAM cost (a few tens of megabytes).
* **`-e GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32`**
  Optional runtime safeguard for upstream `ggml-cuda` builds to ensure `cuBLAS` matrix multiplications execute in `FP32` (already enforced at compile time via our `cublasSgemm` patches).

### Memory Management (Fitting into 4 GB VRAM)
* **`--offload-to-cpu`**
  Allows `ggml_graph_cut` to keep diffusion weights in pinned host RAM (`CUDA_Host`) and stream layers to VRAM on demand. Mandatory for models larger than ~3.5 GB.
* **`--clip-on-cpu`**
  Runs the `Qwen3-VL` text/vision encoder entirely on the CPU. Since text/image conditioning runs only once at the start of generation, offloading it frees maximum VRAM for the iterative diffusion loop.
* **`--backend vae=cpu --vae-tiling --vae-tile-size 256`**
  Executes final image decoding on the CPU in `256×256` tiles, preventing out-of-memory (OOM) crashes at the end of generation and avoiding system RAM swap spikes.

### Speed Optimization for `turbo` Models
* **`--steps 4` (or `8`) and `--cfg-scale 1.0`**
  Step-distilled `turbo` models (`--sigmas qwen-image-2.1-turbo`) are trained to operate without Classifier-Free Guidance. Setting `--cfg-scale 1.0` disables the unconditional forward pass at every step, **cutting total generation time in half**.
* **`--flash-attn diffusion=on,te=off,vae=off`**
  Enables our custom warp-shuffle `FP32` FlashAttention kernel on the diffusion transformer, avoiding quadratic `O(N^2)` attention memory spikes (critical when reference images `-r` double the sequence length).

---

## 4. Additional Performance Tips

* **Resolution Scaling (`-W` / `-H`):** Attention memory and compute scale quadratically (`O(N^2)`) with token count, while linear/convolutional layers scale linearly with pixel count. Dropping from `1024×1024` to `512×512` (or `512×288` / `384×384` for drafts) speeds up inference by **4× to 16×**. Always keep dimensions **divisible by 32**.
* **Quantization Choice (`Q4_0` vs. `K-Quants`):** When available, simple legacy block formats like `Q4_0` or `Q4_1` dequantize faster on `sm_30` than complex super-block formats (`Q3_K`, `Q2_K`), provided the model fits within your system RAM and PCIe transfer budget.
* **Pre-Warming the OS Page Cache:** When loading multi-gigabyte `.gguf` files from a mechanical HDD or SATA SSD, the first run incurs heavy I/O stalls. If you have sufficient free RAM (e.g., 16 GB+), pre-load the models into the Linux page cache before launching Docker:
  ```bash
  cat /path/to/models/*.gguf > /dev/null
  ```

---

## 5. Benchmark Comparison: `--flash-attn on` vs. `--flash-attn off`

Measured on **NVIDIA GeForce GT 740M (4 GB DDR3 VRAM)** using `./benchmark_sd.sh` (`Qwen-Image 2.1 Turbo Q3_K_XL` + `Qwen3-VL-8B Q2_K`, `8` Euler steps, `--cfg-scale 1.0`, `qwen_image_2_1_prefix_cache_type=f32`):

| Resolution | FlashAttention | Compute Buffer VRAM | Step 1 (Cold) | Step 2+ (Steady) | Best Use Case |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **`512x512`** | **`off`** | 464.48 MB | 159.27 s/it | **76.06 s/it** | Fastest throughput at `<= 512x512` (uses assembly `cublasSgemm`) |
| **`512x512`** | **`on`** | **431.68 MB** (-32.8 MB) | 372.96 s/it | 216.47 s/it | Prevents `O(N^2)` VRAM spikes at higher resolutions |
| **`384x384`** | **`on`** | **247.86 MB** | 162.65 s/it | **89.64 s/it** | Fast, ultra-low VRAM footprint for rapid iteration |

### 5. Optional Online Softmax Tile Pruning (`GGML_CUDA_SM30_FA_PRUNE`)
* **Default (`0`):** Disabled (100% exact FP32 FlashAttention).
* **Tuning (`-e GGML_CUDA_SM30_FA_PRUNE=7.0` or `10.0`):** Skips `V` tile global memory reads and accumulations when all warps in a block have `tile_max < M - threshold`. Verified at `384x384` (8 steps): `10.0` achieves **63.46 dB PSNR** (-2.1% step time), `7.0` achieves **56.59 dB PSNR** (-5.3% step time).
