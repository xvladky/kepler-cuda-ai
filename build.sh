#!/usr/bin/env bash
set -euo pipefail

TARGET="${1:-all}"

build_base() {
    echo "==> Building CUDA 10.2 base builder image (kepler-cuda-base:10.2)..."
    docker build -f docker/Dockerfile.base -t kepler-cuda-base:10.2 .
}

build_llama() {
    echo "==> Building minimal runtime image kepler-llama:fa..."
    docker build -f docker/Dockerfile.llama -t kepler-llama:fa .
}

build_sd() {
    echo "==> Building minimal runtime image kepler-sd:fa..."
    docker build -f docker/Dockerfile.sd -t kepler-sd:fa .
}

case "$TARGET" in
    base)  build_base ;;
    llama) build_llama ;;
    sd)    build_sd ;;
    all)   build_base && build_llama && build_sd ;;
    *)     echo "Usage: $0 [base|llama|sd|all]"; exit 1 ;;
esac
