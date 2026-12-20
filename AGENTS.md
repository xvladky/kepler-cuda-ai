# AGENTS.md - Guidelines for AI Agents

This repository provides native CUDA 10.2 and FP32 FlashAttention support for `llama.cpp` and `stable-diffusion.cpp` on legacy NVIDIA Kepler (`sm_30`, Compute Capability 3.0) GPUs.

## 1. Architecture & Hardware Constraints (`sm_30`)

When modifying kernels, patches, or build configurations, strictly respect these hardware and toolchain limits:

* **CUDA Toolkit & C++ Standard:** Target `nvcc` from **CUDA 10.2** with `-DCMAKE_CUDA_ARCHITECTURES=30` and **C++14** (`CUDA_STANDARD 14`). Do **NOT** introduce C++17 constructs (`if constexpr`, fold expressions, structured bindings, `std::is_same_v`, `std::size`, or `<charconv>`) in `.cu` or `.cuh` files.
* **No Tensor Cores or Hardware FP16:** `sm_30` lacks `mma` instructions and native FP16 ALUs. Emulated FP16 is slower than FP32. Keep `GGML_CUDA_F16=OFF` and perform attention and GEMM accumulation in **FP32** (`cublasSgemm`).
* **No DP4A Instructions:** `sm_30` lacks `__dp4a`. Do not enable `MMQ` kernels.
* **CUDA Graphs (`sm_30` + CUDA 10.2):** Supported in `llama.cpp` (`-DGGML_CUDA_GRAPHS=ON`) by lowering the architecture guard to `cc >= 300` and using C++14 loops in `ggml-cuda.cu` (uses CUDA 10.2's 4-argument `cudaGraphExecUpdate`). Keep `-DGGML_CUDA_GRAPHS=OFF` in `stable-diffusion.cpp` due to dynamic CPU layer streaming.
* **Shared Memory Limit:** 48 KB per SM. Always pad shared memory tiles (e.g., `16x129`) to prevent 32-way bank conflicts.
* **Register Pressure (`D > 128`):** Do **NOT** wrap `128 < D <= 256` into shared-memory tiles (`TILE_KV = 8` doubles `__syncthreads()` barriers and causes register spilling on `sm_30`). Keep `D > 128` on the barrier-free register path.
* **Warp-Level Synchronization:** Use `__shfl_xor_sync(0xffffffff, val, offset)` for CUDA 9+ compatibility and avoid `constexpr __device__` functions.

## 2. Repository Structure & Patch Workflow

This repository does not host full upstream source trees; it applies curated patches during Docker builds:

* `patches/llama/` - Patches for `llama.cpp` (pinned commit `e922afc6e`):
  * `01-llama-sm30-cuda102.patch`: C++14 backports, `nv_bfloat16` emulation in `vendors/cuda.h`, `cublasSgemm` redirections, and safe stubs for unsupported kernels (`allreduce`, `mmq`, `mmq-few`, `mmf`, `gated-delta-net-mma`, `lightning-indexer`, `fattn-tile`).
  * `02-llama-sm30-fattn-fp32.patch`: Custom warp-shuffle FP32 FlashAttention kernel in `ggml/src/ggml-cuda/fattn.cu` (`16x129` tiled kernel with `float4`/`half2` loads and `__syncthreads_or` causal tile skipping for `D <= 128`, plus a barrier-free register path up to `D <= 256`).
  * `03-cmake-exclude-legacy-fattn.patch`: Excludes `template-instances/*.cu` files from `CMakeLists.txt` to speed up compilation and reduce binary size.
* `patches/sd/` - Patches for `stable-diffusion.cpp` (pinned commit `da36a8e`, submodule `ggml` at `9bad7ce3`):
  * `01-sd-f32-attention-cuda14.patch`: Sets `CUDA_STANDARD 14` and modifies `ggml_ext_attention_ext` in `src/core/ggml_extend.cpp` to keep K/V tensors in **FP32** when `!sd_backend_supports_cuda_mma(backend) && !sd_backend_is_cpu(backend)` to prevent FP16 overflows in DiT models.
  * `02-ggml-cuda-sm30-fattn-fp32.patch`: C++14 backports and `ggml-cuda/fattn.cu` FP32 FlashAttention kernel for the embedded `ggml` submodule.
  * `03-cmake-exclude-legacy-fattn.patch`: Excludes `template-instances/*.cu` from `src/ggml-cuda/CMakeLists.txt`.
* `docker/` - Multi-stage Dockerfiles (`Dockerfile.base`, `Dockerfile.llama`, `Dockerfile.sd`).
* `benchmark.sh` & `benchmark_sd.sh` - Reproducible benchmark suites for LLM (`llama-bench`) and DiT diffusion (`sd-cli`).
* `docs/` - Technical architecture (`KERNEL_ARCHITECTURE.md`), diffusion tuning (`SD_TUNING_KEPLER.md`), and Xid 8 watchdog recovery (`TROUBLESHOOTING.md`).

## 3. Coding & Patch Conventions

* **Preserve 4D Tensor Striding:** Any modifications to `fattn.cu` must compute memory addresses using explicit byte strides (`nb0 .. nb3`) rather than assuming contiguous tensors. DiT models (Qwen-Image 2.1) pass non-contiguous sliced views.
* **Keep `llama.cpp` & `stable-diffusion.cpp` Kernels Synced:** The FP32 FlashAttention implementation in `patches/llama/02-llama-sm30-fattn-fp32.patch` and `patches/sd/02-ggml-cuda-sm30-fattn-fp32.patch` must remain functionally identical.
* **Verify Patch Application:** When editing `.patch` files directly or regenerating them, ensure `git apply --check` passes cleanly against the pinned upstream commits (`e922afc6e` for `llama.cpp`, `9bad7ce3` for `sd`'s `ggml` submodule).

## 4. Build & Verification Commands

* Build base image: `./build.sh base`
* Build llama runtime image: `./build.sh llama`
* Build stable-diffusion runtime image: `./build.sh sd`
* Run benchmarks: `./benchmark.sh`
