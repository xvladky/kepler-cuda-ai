# Kepler (`sm_30`) CUDA 10.2 AI Inference & FP32 Flash Attention

Custom CUDA/C++ patches and reproducible Docker build pipeline enabling modern LLM and Diffusion inference (`llama.cpp` and `stable-diffusion.cpp`) on legacy NVIDIA Kepler (`sm_30`, Compute Capability 3.0) GPUs.

## Highlights
- **Custom FP32 Shared-Memory Flash Attention (`sm_30`)**: Implemented a bank-conflict-padded (`16x129`) tiled warp-level Flash Attention kernel supporting `F32` and `F16` KV cache, Grouped-Query Attention (GQA), ALiBi slopes, and logit softcapping on GPUs lacking hardware FP16/TensorCore MMA.
- **CUDA 10.2 / C++14 Compatibility**: Backported modern C++17 constructs and replaced `cublasGemmEx` FP32 paths with native `cublasSgemm` for legacy Kepler hardware.
- **Verified Hardware & Memory Savings**: Tested on **NVIDIA GeForce GT 740M (4 GB VRAM, `sm_30`)** running Ubuntu 26.04 with patched `470.256.02` kernel modules:
  - `Qwen3-4B (Q6_K)`, `-ngl 20`, `-c 2048` (FA off): `2415 MiB` VRAM
  - `Qwen3-4B (Q6_K)`, `-ngl 20`, `-c 4096` (**FP32 FA on**): **`2406 MiB` VRAM** (2× context length with lower VRAM footprint)

## Prerequisites
- Host system with NVIDIA Legacy Driver **470.xx** (`470.256.02`) and `nvidia-container-toolkit`.
  - For modern Linux kernels (6.10 – 7.x, e.g. Ubuntu 24.04/26.04), apply the community DKMS patches from Arch AUR [`nvidia-470xx-utils`](https://archlinux.org).

## Quick Start
```bash
# 1. Build the CUDA 10.2 + GCC 7/9 container image
./build.sh base

# 2. Clone, patch, and compile llama-cli for sm_30 with FP32 Flash Attention
./build.sh llama
```

## Repository Structure
- `docker/Dockerfile.base` — Ubuntu 18.04 + GCC 7/9 + CUDA 10.2 + CMake 3.28 builder image
- `patches/llama/` — `llama.cpp` (`9fba51d2c`) Kepler `sm_30` & FP32 Flash Attention patches
- `patches/sd/` — `stable-diffusion.cpp` (`0f8a467`) & `ggml-cuda` FP32 Flash Attention patches
- `build.sh` — Automated build helper
