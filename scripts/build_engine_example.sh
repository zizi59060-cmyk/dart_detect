#!/usr/bin/env bash
set -e

# Example only. Modify paths and shapes according to your model.
ONNX_MODEL="${1:-/home/user/model/best.onnx}"
ENGINE_OUT="${2:-/home/user/model/best_fp16.engine}"
TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"

if [ ! -x "$TRTEXEC" ]; then
  TRTEXEC="$(command -v trtexec || true)"
fi

if [ -z "$TRTEXEC" ] || [ ! -x "$TRTEXEC" ]; then
  echo "ERROR: trtexec not found. Set TRTEXEC=/path/to/trtexec"
  exit 1
fi

if [ ! -f "$ONNX_MODEL" ]; then
  echo "ERROR: ONNX not found: $ONNX_MODEL"
  exit 1
fi

"$TRTEXEC" \
  --onnx="$ONNX_MODEL" \
  --saveEngine="$ENGINE_OUT" \
  --fp16 \
  --workspace=2048 \
  --verbose

echo "Engine saved to: $ENGINE_OUT"
