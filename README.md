# Kepler (`sm_30`) CUDA 10.2 AI Inference & FP32 Flash Attention

Custom patches and reproducible Docker build environment enabling modern AI inference (`stable-diffusion.cpp` and `llama.cpp`) on NVIDIA Kepler (`sm_30`, Compute Capability 3.0) GPUs using CUDA 10.2.

## Key Features
- **Custom FP32 Flash Attention (`sm_30`)**: Shared-memory tiled (`16x129` padded to avoid bank conflicts) warp-level attention kernel supporting `F32` and `F16` KV tensors, GQA, ALiBi, and logit softcapping without hardware FP16/TensorCore MMA.
- **CUDA 10.2 / C++14 Compatibility**: Backports C++17 constructs (`std::size`, structured bindings, `inline constexpr` traits) and replaces `cublasGemmEx` FP32 paths with native `cublasSgemm` for legacy Kepler hardware.
- **Reproducible Docker Environment**: Self-contained Ubuntu 18.04 + GCC 7/9 + CUDA 10.2 + CMake 3.28 builder image.

## Prerequisites
- Host system with NVIDIA Legacy Driver **470.xx** (`470.256.02`) and `nvidia-container-toolkit`.
  - On modern Linux kernels (6.10 – 7.x, e.g. Ubuntu 24.04/26.04), use the community DKMS patches from Arch AUR [`nvidia-470xx-utils`](https://archlinux.org).

## Repository Structure
- `docker/Dockerfile.base` — Base CUDA 10.2 + GCC 7/9 + CMake 3.28 build container
- `patches/sd/` — `stable-diffusion.cpp` & `ggml-cuda` patches (`sm_30` + FP32 Flash Attention)
- `patches/llama/` — `llama.cpp` patches (`sm_30` + FP32 Flash Attention)
