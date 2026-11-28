#!/usr/bin/env bash
set -euo pipefail

TARGET="${1:-all}"

build_base() {
    echo "==> Building CUDA 10.2 base image (kepler-cuda-base:10.2)..."
    docker build -f docker/Dockerfile.base -t kepler-cuda-base:10.2 .
}

build_llama() {
    echo "==> Building llama.cpp with sm_30 & FP32 Flash Attention..."
    mkdir -p build/llama
    if [ ! -d build/llama/src ]; then
        git clone https://github.com build/llama/src
        git -C build/llama/src checkout 9fba51d2c
        git -C build/llama/src apply ../../../patches/llama/01-llama-sm30-cuda102.patch
        git -C build/llama/src apply ../../../patches/llama/02-llama-sm30-fattn-fp32.patch
    fi
    docker run --rm -v "$(pwd)/build/llama/src:/work" kepler-cuda-base:10.2 bash -c '
        mkdir -p /work/build && cd /work/build && \
        cmake .. \
          -DGGML_CUDA=ON \
          -DGGML_CUDA_F16=OFF \
          -DGGML_CUDA_FA=ON \
          -DGGML_CUDA_GRAPHS=OFF \
          -DCMAKE_CUDA_STANDARD=14 \
          -DCMAKE_CUDA_STANDARD_REQUIRED=OFF \
          -DCMAKE_CUDA_ARCHITECTURES=30 \
          -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-7 \
          -DBUILD_SHARED_LIBS=OFF \
          -DLLAMA_BUILD_TESTS=OFF \
          -DLLAMA_BUILD_SERVER=ON \
          -DLLAMA_USE_PREBUILT_UI=ON && \
        cmake --build . --target llama-cli -j$(nproc)
    '
}

case "$TARGET" in
    base)  build_base ;;
    llama) build_llama ;;
    all)   build_base && build_llama ;;
    *)     echo "Usage: $0 [base|llama|all]"; exit 1 ;;
esac
