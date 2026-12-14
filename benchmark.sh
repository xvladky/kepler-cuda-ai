#!/usr/bin/env bash
set -euo pipefail

MODELS_DIR="${1:-./models}"
OUT_FILE="benchmark_results_$(date +%Y%m%d_%H%M).md"

if [ ! -d "$MODELS_DIR" ]; then
    echo "Error: Models directory '$MODELS_DIR' not found."
    echo "Usage: $0 /path/to/models"
    exit 1
fi

GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader -i 0 2>/dev/null | head -n 1 || echo "NVIDIA Kepler GPU (sm_30)")
echo "# ${GPU_INFO} — Benchmark Results" > "$OUT_FILE"
echo "Date: $(date)" >> "$OUT_FILE"
echo "" >> "$OUT_FILE"

measure_vram_bg() {
    local log_file="$1"
    rm -f "$log_file"
    while true; do
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$log_file" 2>/dev/null || true
        sleep 1
    done
}

echo "==> 1. llama-bench: Qwen3.5-4B-Q4_K_M (-ngl 99, FA OFF vs FA ON)..."
echo "## 1. Qwen3.5-4B-Q4_K_M (2.54 GiB) — Full GPU Offload (-ngl 99): FA OFF vs FA ON" >> "$OUT_FILE"
docker run --rm --runtime=nvidia \
  -v "$MODELS_DIR":/models \
  --entrypoint llama-bench \
  kepler-llama:fa \
  -m /models/Qwen3.5-4B-Q4_K_M.gguf \
  -ngl 99 \
  -p 512,2048 \
  -n 128 \
  -fa 0,1 \
  -r 3 \
  -o md >> "$OUT_FILE"

echo "" >> "$OUT_FILE"
echo "==> 2. llama-bench: Qwen3.5-4B-Q6_K (-ngl 0 CPU vs -ngl 24 Hybrid)..."
echo "## 2. Qwen3.5-4B-Q6_K (3.27 GiB) — CPU (-ngl 0) vs Hybrid GPU (-ngl 24)" >> "$OUT_FILE"
docker run --rm --runtime=nvidia \
  -v "$MODELS_DIR":/models \
  --entrypoint llama-bench \
  kepler-llama:fa \
  -m /models/Qwen3.5-4B-Q6_K.gguf \
  -ngl 0,24 \
  -p 512 \
  -n 128 \
  -fa 1 \
  -r 3 \
  -o md >> "$OUT_FILE"

MODEL_8B="Qwen3-8B-Q3_K_M.gguf"
if [ -s "$MODELS_DIR/Qwen3-8B-Q4_K_M.gguf" ]; then
    MODEL_8B="Qwen3-8B-Q4_K_M.gguf"
fi

echo "" >> "$OUT_FILE"
echo "==> 3. llama-bench: $MODEL_8B (-ngl 0 CPU vs -ngl 20 Hybrid)..."
echo "## 3. $MODEL_8B — CPU (-ngl 0) vs Hybrid GPU (-ngl 20)" >> "$OUT_FILE"
docker run --rm --runtime=nvidia \
  -v "$MODELS_DIR":/models \
  --entrypoint llama-bench \
  kepler-llama:fa \
  -m "/models/$MODEL_8B" \
  -ngl 0,20 \
  -p 512 \
  -n 128 \
  -fa 1 \
  -r 3 \
  -o md >> "$OUT_FILE"

echo "" >> "$OUT_FILE"
echo "==> 4. Measuring Peak VRAM at Context 4096 (FA OFF vs FA ON)..."
TOTAL_VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 2>/dev/null | head -n 1 || echo "0")
echo "## 4. Peak VRAM Footprint (-c 4096, Qwen3.5-4B-Q4_K_M, -ngl 99)" >> "$OUT_FILE"
echo "| Mode | Context | Peak Used | Free / Total |" >> "$OUT_FILE"
echo "| :--- | :---: | :---: | :---: |" >> "$OUT_FILE"

for fa_mode in 0 1; do
    measure_vram_bg "/tmp/vram_fa_${fa_mode}.log" &
    MON_PID=$!
    docker run --rm --runtime=nvidia \
      -v "$MODELS_DIR":/models \
      --entrypoint llama-cli \
      kepler-llama:fa \
      -m /models/Qwen3.5-4B-Q4_K_M.gguf \
      -ngl 99 -c 4096 -fa "$fa_mode" \
      -p "Write a concise technical summary of GPU warp shuffle operations." -n 32 >/dev/null 2>&1 || true
    kill "$MON_PID" 2>/dev/null || true
    PEAK_VRAM=$(sort -nr "/tmp/vram_fa_${fa_mode}.log" | head -n 1)
    FREE_VRAM=$((TOTAL_VRAM - PEAK_VRAM))
    LABEL=$([ "$fa_mode" -eq 1 ] && echo "FP32 FlashAttention ON" || echo "FlashAttention OFF")
    echo "| $LABEL | 4096 | ${PEAK_VRAM} MiB | ${FREE_VRAM} / ${TOTAL_VRAM} MiB |" >> "$OUT_FILE"
    rm -f "/tmp/vram_fa_${fa_mode}.log"
done

echo ""
echo "DONE! Results saved to: $OUT_FILE"
