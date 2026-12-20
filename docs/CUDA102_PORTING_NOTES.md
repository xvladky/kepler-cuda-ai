# Upstream Porting Notes: Kepler (`sm_30`) & CUDA 10.2

This document summarizes the technical adjustments required to compile and run modern upstream snapshots of `llama.cpp` and `stable-diffusion.cpp` on NVIDIA Kepler (`sm_30`, e.g., GeForce GT 740M 4 GB) using the legacy CUDA 10.2 Toolkit (`nvcc` + `g++-7` host compiler).

## Target Upstream Snapshots

* **`llama.cpp` (`e922afc6e`)**: Adds support for Qwen4 / Qwen3.5 (hybrid Gated DeltaNet + Attention) and Gemma 4 architectures.
* **`stable-diffusion.cpp` (`da36a8e`)**: Adds Z-Image Turbo support, memory-aware split fallbacks, and GPU-accelerated tiled VAE decoding.

## Key Technical Adaptations

### 1. C++17 to C++14 Device Code Backporting (`nvcc 10.2`)
CUDA 10.2 (`nvcc` with `g++-7`) supports up to `-std=c++14` in device code, whereas upstream `ggml-cuda` relies heavily on C++17 constructs:
* **Compile-time branching**: Replaced `if constexpr` with standard runtime `if` and explicit template specializations (e.g., `block_reduce_policy` for `SUM`/`MAX` and `ggml_cuda_cast_impl` in `convert.cuh`) so inactive branches for unsupported types (`half2`, `nv_bfloat16`, `ggml_fp8_e4m3_t`) do not fail type checking.
* **Fold expressions & type traits**: Replaced unary fold expressions (`(... || expr)`) with C++14 initializer-list pack expansion (`softmax.cu`) and converted `std::is_same_v` / `std::is_void_v` to `::value`.
* **Structured bindings & inline variables**: Converted C++17 structured bindings (`auto & [k, v]`) in `ggml-cuda.cu` and `graph.cuh` to `std::pair` accessors, and changed `static inline const` members in `batched_mul_mat_traits` to `static constexpr`.
* **GCC 7 `<filesystem>`**: Routed `<filesystem>` to `<experimental/filesystem>` with `-lstdc++fs` when `__GNUC__ < 8`.

### 2. CUDA 10.2 Runtime & cuBLAS Compatibility (`sm_30`)
* **Stream synchronization signature**: Passed explicit `flags = 0` to `cudaStreamWaitEvent(stream, event, 0)` (mandatory 3-argument signature prior to CUDA 11.0).
* **FP32 cuBLAS GEMM fallback (`cublasSgemm`)**: Kepler (`sm_30`) lacks Tensor Cores and native FP16/BF16 `cublasGemmEx` support (`CUBLAS_STATUS_ARCH_MISMATCH`). For `cc < 600`, `ggml_cuda_mul_mat_cublas` routes all matrix multiplications through `GGML_TYPE_F32` (`cublasSgemm` with `CUBLAS_GEMM_DEFAULT`).
* **FP32 Flash Attention (`fattn.cu`)**: Excluded legacy `fattn-*.cu` kernels requiring `sm_60+` / `sm_70+` intrinsics and routed attention through the custom `sm_30` FP32 Flash Attention kernel (`-DGGML_CUDA_F16=OFF`).
* **Architecture-gated stubs**: Disabled `sm_60+`/`sm_70+` hardware-specific paths (`MMQ`, `MMF`, `MMQ-few`, `GDN-MMA`, `Lightning Indexer`, multi-GPU `allreduce`, and `cooperative_groups::grid_group` in `softmax.cu`) with clean fallback stubs.

### 3. Build Infrastructure (`Docker`)
* **Base image (`kepler-cuda-base:10.2`)**: Pre-builds static **OpenSSL 3.0.15** (`/usr/local/openssl-3`) and configures `/ccache` once, avoiding redundant rebuilds across `kepler-llama:fa` and `kepler-sd:fa`.
