#!/usr/bin/env bash
set -euo pipefail

MODELS_DIR="${1:-./models}"
REF_IMAGE="${2:-}"
TEST_FILTER="${3:-all}"
IMAGE="kepler-sd:fa"
OUT_DIR="./sd_benchmark_$(date +%Y%m%d_%H%M%S)"
STEPS=8
PROMPT="Natural raw photograph, preserve exact photographic realism, fine natural skin texture, subtle film grain, and original lighting while keeping the exact composition and subjects. The subject is smiling directly to camera."

if [ ! -d "$MODELS_DIR" ]; then
    echo "Error: Models directory '$MODELS_DIR' not found."
    echo "Usage: $0 /path/to/models [ref_image.png] [all|01|02|03|04]"
    exit 1
fi

mkdir -p "$OUT_DIR"
SUMMARY_MD="$OUT_DIR/RESULTS.md"

# Resolve or auto-generate reference image
REF_MOUNT_DIR="$MODELS_DIR"
if [ -n "$REF_IMAGE" ] && [ -f "$MODELS_DIR/$REF_IMAGE" ]; then
    REF_FILE="$REF_IMAGE"
elif [ -f "$MODELS_DIR/ref_image.png" ]; then
    REF_FILE="ref_image.png"
else
    echo "[*] No reference image provided/found; generating synthetic 256x256 test PNG..."
    python3 - "$OUT_DIR/auto_ref_256.png" << 'PYEOF'
import sys, zlib, struct
w, h = 256, 256
raw = bytearray()
for y in range(h):
    raw.append(0)
    for x in range(w):
        raw.extend((x ^ y) & 0xff for _ in range(3))
def chunk(tag, data):
    return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xffffffff)
png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b"")
with open(sys.argv[1], "wb") as f:
    f.write(png)
PYEOF
    REF_MOUNT_DIR="$(pwd)/$OUT_DIR"
    REF_FILE="auto_ref_256.png"
fi

GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader -i 0 2>/dev/null | head -n 1 || echo "NVIDIA Kepler GPU (sm_30)")

echo "[*] Pre-warming Linux OS page cache..."
cat "$MODELS_DIR/qwen-image-2.1-turbo-Q3_K_XL.gguf" \
    "$MODELS_DIR/Qwen3-VL-8B.Q2_K.gguf" \
    "$MODELS_DIR/Qwen3-VL-8B.mmproj-Q8_0.gguf" \
    "$MODELS_DIR/qwen_image_2.1_vae_bf16.safetensors" > /dev/null 2>&1 || true

cat << EOF > "$SUMMARY_MD"
# ${GPU_INFO} — Diffusion Benchmark Results (Qwen-Image 2.1 Turbo)
Date: $(date)

| Test | Prefix Cache | FlashAttention | Resolution | Segments | Compute VRAM | Peak Total VRAM | Iter 1 (s/it) | Iter 2+ (s/it) | Total Time | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
EOF

run_test() {
    local NAME="$1"
    local CACHE="$2"
    local FA="$3"
    local RES="$4"

    if [ "$TEST_FILTER" != "all" ] && [[ "$NAME" != "${TEST_FILTER}"* ]]; then
        return 0
    fi

    local LOG_FILE="$OUT_DIR/${NAME}.log"
    local OUT_IMG="/out/bench_${NAME}.png"

    echo "=========================================================="
    echo "[*] Running test: $NAME (cache=$CACHE, fa=$FA, res=${RES}x${RES})"
    echo "=========================================================="

    local VRAM_LOG="/tmp/sd_vram_${NAME}.log"
    rm -f "$VRAM_LOG"
    (while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 >> "$VRAM_LOG" 2>/dev/null || true; sleep 2; done) &
    local MON_PID=$!

    local START_TS=$(date +%s)

    set +e
    docker run --rm \
      --runtime=nvidia \
      -e NVIDIA_VISIBLE_DEVICES=all \
      -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
      -e GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32 \
      -v "$MODELS_DIR":/models:ro \
      -v "$REF_MOUNT_DIR":/ref:ro \
      -v "$(pwd)/$OUT_DIR":/out \
      --entrypoint sd-cli \
      "$IMAGE" -v \
        --diffusion-model /models/qwen-image-2.1-turbo-Q3_K_XL.gguf \
        --llm /models/Qwen3-VL-8B.Q2_K.gguf \
        --llm_vision /models/Qwen3-VL-8B.mmproj-Q8_0.gguf \
        --vae /models/qwen_image_2.1_vae_bf16.safetensors \
        --model-args "qwen_image_2_1_prefix_cache_type=$CACHE" \
        -p "$PROMPT" \
        -W "$RES" -H "$RES" \
        --steps "$STEPS" \
        --cfg-scale 1.0 \
        --sigmas qwen-image-2.1-turbo \
        --sampling-method euler \
        --flash-attn "$FA" \
        --offload-to-cpu \
        --clip-on-cpu \
        --vae-on-cpu \
        --vae-tiling \
        --vae-tile-size 256 \
        -r "/ref/$REF_FILE" \
        -o "$OUT_IMG" > "$LOG_FILE" 2>&1
    local EXIT_CODE=$?
    set -e
    kill "$MON_PID" 2>/dev/null || true
    local PEAK_TOTAL_VRAM=$(sort -nr "$VRAM_LOG" 2>/dev/null | head -n 1 || echo "N/A")
    [ -n "$PEAK_TOTAL_VRAM" ] && PEAK_TOTAL_VRAM="${PEAK_TOTAL_VRAM} MiB" || PEAK_TOTAL_VRAM="N/A"
    rm -f "$VRAM_LOG"

    local END_TS=$(date +%s)
    local TOTAL_SEC=$((END_TS - START_TS))

    local CLEAN_LOG=$(tr '\r' '\n' < "$LOG_FILE")
    local SEGMENTS=$(echo "$CLEAN_LOG" | grep -oE "using [0-9]+ segments" | tail -n1 | awk '{print $2}')
    local VRAM=$(echo "$CLEAN_LOG" | grep -oE "qwen_image_2_1 compute buffer size: [0-9.]+ MB\(VRAM\)" | tail -n1 | awk '{print $5 " MB"}')
    local IT1=$(echo "$CLEAN_LOG" | grep -oE "1/$STEPS - +[0-9.]+s/it" | tail -n1 | grep -oE "[0-9.]+s/it")
    local IT2=$(echo "$CLEAN_LOG" | grep -oE "2/$STEPS - +[0-9.]+s/it" | tail -n1 | grep -oE "[0-9.]+s/it")

    local STATUS="OK"
    if [ $EXIT_CODE -ne 0 ]; then
        STATUS="FAIL (exit $EXIT_CODE)"
    fi
    if dmesg -T 2>/dev/null | tail -n 30 | grep -q "Xid.*: 8,"; then
        STATUS="Xid 8!"
    fi

    echo "| **$NAME** | \`$CACHE\` | \`$FA\` | ${RES}x${RES} | ${SEGMENTS:-N/A} | ${VRAM:-N/A} | ${IT1:-N/A} | ${IT2:-N/A} | ${TOTAL_SEC}s | $STATUS |" >> "$SUMMARY_MD"
    echo "[+] Completed in ${TOTAL_SEC}s | Status: $STATUS | IT1: ${IT1:-N/A} | IT2+: ${IT2:-N/A}"

    sleep 5
}

run_test "01_f16_fa_on_512"  "f16" "on"  512
run_test "02_f32_fa_on_512"  "f32" "on"  512
run_test "03_f32_fa_off_512" "f32" "off" 512
run_test "04_f32_fa_on_384"  "f32" "on"  384

echo ""
echo "DONE! Results saved to: $SUMMARY_MD"
cat "$SUMMARY_MD"
