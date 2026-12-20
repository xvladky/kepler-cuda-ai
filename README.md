# Kepler CUDA AI

Native CUDA 10.2 acceleration and a custom FP32 FlashAttention kernel for `llama.cpp` and `stable-diffusion.cpp` on legacy NVIDIA Kepler (`sm_30`, Compute Capability 3.0) GPUs.

## Overview

Current GGML inference backends depend on C++17, CUDA 11+ headers, and hardware Tensor Cores found in Turing and newer architectures. Official NVIDIA support for Kepler (`sm_30`) ended with **CUDA 10.2**, leaving these GPUs without native acceleration in modern builds.

This repository bridges that gap by backporting modern C++17 and CUDA 11+ inference constructs down to **CUDA 10.2 / C++14**, paired with a custom **FP32 warp-shuffle FlashAttention kernel** and an isolated multi-stage Docker build system.

---

## Prerequisites

* **Host Driver:** Linux system with NVIDIA Legacy Driver **470.xx** (`470.256.02`) and `nvidia-container-toolkit` (`--runtime=nvidia`).
  * For modern Linux kernels (6.10 – 7.x, e.g., Ubuntu 24.04 / 26.04), apply the community DKMS kernel patches from Arch AUR [`nvidia-470xx-utils`](https://aur.archlinux.org/packages/nvidia-470xx-dkms).
* **Docker:** Docker Engine with NVIDIA Container Runtime configured.

---

## Technical Implementation

1. **Isolated Multi-Stage Docker Pipeline:**
   * **Builder (`kepler-cuda-base:10.2`):** Ubuntu 18.04 + CUDA Toolkit 10.2 (stream-extracted without samples or driver bloat) + GCC 7/9 + CMake 3.28.
   * **Minimal Runtime Images (`kepler-llama:fa`, `kepler-sd:fa`):** Lightweight containers (~368–527 MB) bundling only the compiled binaries and required CUDA 10.2 shared libraries (`libcudart`, `libcublas`), keeping the host OS clean.
2. **CUDA 10.2 / C++14 Build Compatibility:**
   * Backports C++17 constructs to CUDA 10.2 / C++14 across `stable-diffusion.cpp`, `llama.cpp`, `ggml`, and `cutlass`, replacing `cublasGemmEx` FP32 paths with native `cublasSgemm`, compiling for `-DCMAKE_CUDA_ARCHITECTURES=30`, and excluding unsupported template instantiations.
3. **Custom `sm_30` FlashAttention Kernel (`fattn.cu`):**
   * Replaces the unsupported `GGML_OP_FLASH_ATTN_EXT` stub with a bank-conflict-padded (`16x129`) tiled warp-level CUDA kernel designed for `sm_30` without Tensor Cores.
   * Uses warp-level shuffle intrinsics (`__shfl_xor_sync`) and FP32 Online Softmax, supporting Grouped-Query Attention (GQA), ALiBi slopes, and logit softcapping.
   * Implements Shared-Memory Tiling (`TILE_KV=16`, `float4`/`half2` vectorized loads, `__syncthreads_or` causal tile skipping) for `head_dim <= 128`, plus a barrier-free register path up to `head_dim <= 256`, with full 4D tensor striding (`nb0..nb3`). See [`docs/KERNEL_ARCHITECTURE.md`](docs/KERNEL_ARCHITECTURE.md) for deep-dive details.
4. **Precision & Overflow Handling (FP32 Compute):**
   * **`stable-diffusion.cpp`:** Keeps Key and Value (K/V) tensors in FP32 on backends without hardware MMA (`!sd_backend_supports_cuda_mma`) and clamps outputs to `±65504`, avoiding half-precision activation overflows in Qwen-Image 2.1 while maintaining O(N) memory complexity.
   * **`llama.cpp`:** Keeps the KV cache in FP16 by default to conserve 4 GB VRAM, converting to FP32 on the fly inside the attention kernel for stable accumulation (optional `-ctk f32 -ctv f32` is also supported).

---

## Benchmarks (Acer Aspire V3-771G — GT 740M 4 GB + Core i7-3632QM)

Tested on **Ubuntu 26.04** on an **Acer Aspire V3-771G** equipped with an **NVIDIA GeForce GT 740M (GK107 Kepler `sm_30`, 384 CUDA cores, 128-bit 4039 MiB DDR3 VRAM, PCIe 3.0)**, **Intel Core i7-3632QM (4c/8t Ivy Bridge @ 2.20 GHz)**, and **16 GB dual-channel DDR3 RAM**:

### 1. Multimodal Image Diffusion (`sd-cli` — Qwen-Image 2.1 Turbo + Qwen3-VL 8B)

| Resolution (`1× ref`) | Steps | Precision / Offload Setup | Steady Speed | Total Time | Compute Buffer VRAM |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `384x384` | 8 (Turbo) | FP32 FA ON, `prefix_cache=f32`, VLM/VAE on CPU | 89.6 s/it | 948 s (~15.8 min) | **247.9 MB** |
| `512x512` | 8 (Turbo) | FA OFF (`cublasSgemm`), `prefix_cache=f32` | **76.1 s/it** | **1012 s (~16.9 min)** | 464.5 MB |
| `512x512` | 8 (Turbo) | FP32 FA ON, `prefix_cache=f32` | 216.5 s/it | 2213 s (~36.9 min) | **431.7 MB** |

> **Diffusion Takeaway:** At moderate resolutions (`<= 512x512`), `FA OFF` leverages NVIDIA's assembly `cublasSgemm` for maximum speed (`76.1 s/it`), whereas `FP32 FA ON` trades throughput for linear $O(N)$ attention memory (`431.7 MB` vs. `464.5 MB` compute buffer; total `nvidia-smi` allocation stays within **~3.1–3.45 GiB / 4039 MiB**), preventing out-of-memory crashes at higher resolutions or multi-reference workloads.

### 2. LLM Inference (`llama-bench` — `e922afc6e`)

#### A. Full GPU Offload (`Qwen3.5-4B-Q4_K_M`, 2.54 GiB, `-ngl 99`): FlashAttention OFF vs. ON

| Test | FlashAttention OFF (`-fa 0`) | FP32 FlashAttention ON (`-fa 1`) | Notes |
| :--- | :---: | :---: | :--- |
| **Prompt Processing (`pp512`)** | **29.81 t/s** | 26.89 t/s | `cuBLAS` GEMM vs. warp-shuffle kernel |
| **Prompt Processing (`pp2048`)** | **29.22 t/s** | 19.26 t/s | `FA ON` avoids quadratic VRAM growth |
| **Token Generation (`tg128`)** | 1.61 t/s | 1.60 t/s | ALU-bound on `sm_30` (software K-quant dequant without `DP4A`) |
| **Peak VRAM (`-c 4096`)** | 3114 MiB | **3008 MiB** | **Saves 106 MiB VRAM** at 4K context |

#### B. CPU (`-ngl 0`) vs. Hybrid GPU Offload (`-fa 1`)

| Model | Size | Mode | `pp512` (Prefill) | `tg128` (Generation) |
| :--- | :---: | :--- | :---: | :---: |
| **Qwen3.5-4B (`Q6_K`)** | 3.27 GiB | CPU Only (`-ngl 0`) | 27.38 t/s | **5.15 t/s** |
| **Qwen3.5-4B (`Q6_K`)** | 3.27 GiB | Hybrid GPU (`-ngl 24`) | **27.76 t/s** | 1.63 t/s |
| **Qwen3-8B (`Q4_K_M`)** | 4.68 GiB | CPU Only (`-ngl 0`) | 10.67 t/s | **4.25 t/s** |
| **Qwen3-8B (`Q4_K_M`)** | 4.68 GiB | Hybrid GPU (`-ngl 20`) | **10.70 t/s** | 1.39 t/s |
| **Qwen3-4B (`Q4_K_M`)** | 2.32 GiB | CPU Only (`-ngl 0 -t 4`) | 14.56 t/s | **7.55 t/s** |
| **Qwen3-4B (`Q4_K_M`)** | 2.32 GiB | Full GPU (`-ngl 99 -fa 0`) | **29.34 t/s** | 1.68 t/s |
| **Qwen3-Coder-30B-A3B (`UD-Q3_K_XL`)** | 12.88 GiB | GPU Attn + CPU Exps (`-ot ".ffn_.*_exps.=CPU" -fa 0`) | **12.15 t/s** | 3.78 t/s |
| **Qwen3-Coder-30B-A3B (`UD-Q3_K_XL`)** | 12.88 GiB | GPU Attn + CPU Exps (`-ot ".ffn_.*_exps.=CPU" -fa 1`) | 8.95 t/s | **4.43 t/s** |

> **Hardware Takeaway:** Even on the 128-bit DDR3 variant of the GT 740M (~28.8 GB/s, PCIe 3.0), single-token autoregressive generation (`tg`) remains faster on dual-channel DDR3 system RAM (Intel Core i7-3632QM) because Kepler `sm_30` lacks hardware `DP4A` integer dot-product instructions (even with CUDA 10.2 CUDA Graphs active), adding heavy software K-quant dequantization overhead per token at batch size 1. However, for **compute-bound workloads**—such as **DiT image diffusion (`sd-cli`)** and long-context prefill without OOM—the 384 CUDA cores paired with native `sm_30` FlashAttention enable tasks that would otherwise be impossible on legacy CPUs—and for Sparse MoE models (`30B-A3B`), keeping Attention/KV cache in VRAM while streaming routed experts from system RAM achieves **4.43 t/s** decode.

---

## Repository Structure

```text
.
├── AGENTS.md                 # Machine-readable architecture constraints & patch rules for AI agents
├── build.sh                  # Automated build helper for base, llama, and sd images
├── benchmark.sh              # Reproducible benchmark suite for llama-bench & VRAM tracking
├── benchmark_sd.sh           # Reproducible diffusion benchmark suite for Qwen-Image 2.1 Turbo
├── docker/
│   ├── Dockerfile.base       # Ubuntu 18.04 + GCC 7/9 + CUDA 10.2 + CMake 3.28 + OpenSSL 3.0.15 + ccache builder image
│   ├── Dockerfile.llama      # Minimal runtime image for llama-cli, llama-bench & llama-server (llama-cli, llama-bench & llama-server)
│   └── Dockerfile.sd         # Minimal runtime image for sd-cli & sd-server
├── docs/
│   ├── CUDA102_PORTING_NOTES.md # C++17->C++14 backports, CUDA 10.2 API shims & MoE benchmarks
│   ├── KERNEL_ARCHITECTURE.md # Deep-dive into sm_30 FP32 FlashAttention tiling & register dispatch
│   ├── SD_TUNING_KEPLER.md   # Tuning guide & FA trade-offs for DiT models on 4 GB sm_30 GPUs
│   └── TROUBLESHOOTING.md    # Fixing NVRM: Xid 8 GPU watchdog timeouts & Optimus isolation
└── patches/
    ├── llama/                # llama.cpp (e922afc6e) sm_30 CUDA 10.2 & FP32 FlashAttention patches
    └── sd/                   # stable-diffusion.cpp (da36a8e) & ggml-cuda FP32 FlashAttention patches
```

---

## Building the Docker Images

```bash
# Build all images (base -> llama -> sd)
./build.sh all

# Or build individual targets:
./build.sh base
./build.sh llama
./build.sh sd
```

---

## Usage Examples

### 1. Multimodal Image Editing (`sd-cli` with Qwen-Image 2.1 + Qwen3-VL 8B)

Fits an 8B Vision-Language encoder alongside a 4B diffusion model into **4 GB of VRAM** (~3.45 GB peak usage on GT 740M) by streaming diffusion layers dynamically (`--offload-to-cpu`) and keeping the VLM/VAE in system RAM *(note: the VAE file is also commonly distributed as `wan_vae_bf16.safetensors`)*:

```bash
docker run --rm -it --runtime=nvidia \
  -v /path/to/models:/models \
  kepler-sd:fa \
  --diffusion-model /models/qwen-image-2.1-turbo-Q4_K_M.gguf \
  --llm /models/Qwen3VL-8B-Instruct-Q4_K_S.gguf \
  --vae /models/qwen_image_2.1_vae_bf16.safetensors \
  --llm_vision /models/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf \
  -r /models/room_512x288.png \
  -r /models/armchair_512x512.png \
  -p "Place the armchair from Image 2 into the foreground of the room from Image 1, matching the perspective, scale, natural daylight and realistic shadows on the wooden floor." \
  --flash-attn diffusion=on,te=off,vae=off \
  --sigmas qwen-image-2.1-turbo \
  --steps 4 \
  --cfg-scale 1.0 \
  --sampling-method euler \
  --seed 123 \
  --offload-to-cpu \
  --clip-on-cpu --backend vae=cpu \
  -W 512 -H 288 \
  -o /models/output.png
```

For advanced memory flags (`--vae-tiling`, `qwen_image_2_1_prefix_cache_type=f32`) and performance optimization, see [Tuning `stable-diffusion.cpp` for Kepler `sm_30`](docs/SD_TUNING_KEPLER.md).

### 2. LLM Inference (`llama-cli`, `llama-server` & `llama-bench`)

#### Interactive CLI (`llama-cli`)
```bash
docker run --rm -it --runtime=nvidia \
  -v /path/to/models:/models \
  --entrypoint llama-cli \
  kepler-llama:fa \
  -m /models/Qwen3.5-4B-Q4_K_M.gguf \
  -ngl 99 \
  -c 4096 \
  -fa on \
  -p "Explain how warp-level shuffle intrinsics work in CUDA." \
  -n 256
```

#### OpenAI-Compatible API Server (`llama-server`)
```bash
docker run --rm -d --runtime=nvidia \
  -p 8080:8080 \
  -v /path/to/models:/models \
  --entrypoint llama-server \
  kepler-llama:fa \
  -m /models/Qwen3.5-4B-Q4_K_M.gguf \
  --host 0.0.0.0 \
  --port 8080 \
  -ngl 99 \
  -c 8192 \
  -fa on
```

#### Sparse MoE Offloading (`llama-server` with 30B-A3B Models)
```bash
docker run --rm -d --runtime=nvidia \
  -p 8080:8080 \
  -v /path/to/models:/models \
  --entrypoint llama-server \
  kepler-llama:fa \
  -m /models/Qwen3-Coder-30B-A3B-Instruct-1M-UD-Q3_K_XL.gguf \
  --host 0.0.0.0 --port 8080 \
  -ngl 99 -ot ".ffn_.*_exps.=CPU" \
  --override-kv qwen3moe.expert_used_count=int:4 \
  --cache-reuse 256 -fa on -c 16384 -t 4
```

#### HTTPS / TLS Mode (`llama-server` with OpenSSL)
```bash
openssl req -x509 -newkey rsa:2048 -keyout /tmp/key.pem -out /tmp/cert.pem -days 365 -nodes -subj "/CN=localhost"

docker run --rm -d --runtime=nvidia \
  -p 8443:8443 \
  -v /path/to/models:/models \
  -v /tmp:/certs \
  --entrypoint llama-server \
  kepler-llama:fa \
  -m /models/Qwen3.5-4B-Q4_K_M.gguf \
  --host 0.0.0.0 \
  --port 8443 \
  --ssl-key-file /certs/key.pem \
  --ssl-cert-file /certs/cert.pem \
  -ngl 99 \
  -c 4096 \
  -fa on
```

---

## Practical Tips & Known Limitations

* **Preventing `NVRM: Xid 8` GPU Watchdog Crashes:** Long-running `sm_30` kernels without Tensor Cores can trigger driver timeouts if Xorg attaches to the GPU. See [Troubleshooting `Xid 8` & Watchdog Timeouts](docs/TROUBLESHOOTING.md) to isolate the GPU for headless compute and increase `RmWatchDogTimeout`.
* **Reference Image Dimensions (`-r`):** Always resize or pad reference images to dimensions **divisible by 32** (e.g., `512x288`, `512x512`). Odd resolutions can cause tensor shape mismatches in the Qwen3-VL / VAE pipeline.
* **No Hardware FP16 / Tensor Cores:** `GGML_CUDA_F16` is intentionally disabled (`OFF`) because emulated FP16 is slower than native FP32 on Kepler `sm_30`. Models quantized in FP8 or INT8 tensorwise formats will fall back to F16/F32 conversion at load time.
* **Optional Online Softmax Tile Pruning (`GGML_CUDA_SM30_FA_PRUNE`):** Disabled by default (`0` = bit-exact). Setting `-e GGML_CUDA_SM30_FA_PRUNE=7.0` (or `10.0`) skips `V` tile loads and accumulations via `__syncthreads_and` when a block's max logit falls below `M - threshold`, cutting diffusion step times by **5.3–6.1%** at **56.6–63.5 dB PSNR**.
* **CUDA 10.2 CUDA Graphs Enabled (`-DGGML_CUDA_GRAPHS=ON`):** Backported to Kepler (`cc >= 3.0`) using CUDA 10.2's 4-argument `cudaGraphExecUpdate` API, eliminating CPU launch overhead during autoregressive decoding (`graphs reused` verified).
* **When to Enable FlashAttention (`-fa`):**
  * **`sd-cli` (Diffusion / DiT):** Use `--flash-attn diffusion=off` for maximum speed at `<= 512x512` (leveraging assembly `cublasSgemm`), and `--flash-attn diffusion=on` at higher resolutions or multi-reference setups to maintain `O(N)` VRAM usage (see [`docs/SD_TUNING_KEPLER.md`](docs/SD_TUNING_KEPLER.md)).
  * **`llama.cpp`:** Use `-fa on` when maximizing context length (`-c 4096+`) within 4 GB VRAM; use `-fa off` for maximum prompt-processing throughput on shorter contexts. For pure CPU inference on 4-core Ivy Bridge CPUs (like the i7-3632QM), pinning `-t 4` (physical cores) typically outperforms 8-thread Hyper-Threading on memory-bound token generation.
* **Supported Image Formats (`sd-cli`):** WebP and WebM support is disabled at compile time (`-DSD_WEBP=OFF -DSD_WEBM=OFF`); use standard **PNG** or **JPEG** inputs.
* **Upstream Snapshot Compatibility (`e922afc6e` / `da36a8e`):** C++17-to-C++14 device code backports, CUDA 10.2 API shims, and FP32 `cublasSgemm` fallbacks for `sm_30` are documented in [`docs/CUDA102_PORTING_NOTES.md`](docs/CUDA102_PORTING_NOTES.md).

---

## Project Status & B2B Inquiries

This repository is published as a feature-complete reference implementation ("as-is"). To keep focus on new R&D projects across other technical domains, GitHub Issues and free community support are disabled—the provided patches, Dockerfiles, and documentation are self-contained for experienced engineers or **AI-assisted workflows** (see [`AGENTS.md`](AGENTS.md) for machine-readable architecture rules, toolchain constraints, and patch conventions).

While built and tested on Linux, the setup runs out of the box on **Windows via WSL2** with Docker and the legacy `470.xx` NVIDIA driver, and AI coding agents can readily adapt the standalone patches and CMake flags for native Windows (MSVC + CUDA 10.2) builds.

* **B2B Consulting & Custom Engineering:** Available for commercial consulting, custom R&D, and contract engineering (including low-level CUDA/C++ optimization, constrained-hardware AI inference, and systems engineering). For business inquiries, reach out via the contact details on my [GitHub profile](https://github.com/xvladky/).

---

## Acknowledgments

* Kernel design, CMake backporting, Docker pipeline optimization, and documentation were developed in collaboration with **Google Gemini**.

---

## License

The patches, Dockerfiles, and build scripts in this repository are licensed under the [MIT License](LICENSE). Upstream projects (`llama.cpp` and `stable-diffusion.cpp`) remain subject to their respective MIT licenses.
