#!/usr/bin/env bash

LOG_BOOT="/home/h/dart_detect/logs/autostart_debug.log"

mkdir -p /home/h/dart_detect/logs

{
echo "=============================="
echo "[autostart] time: $(date)"
echo "[autostart] user: $(whoami)"
echo "[autostart] pwd: $(pwd)"

PROJECT_DIR="/home/h/dart_detect"
EXECUTABLE="${PROJECT_DIR}/build/nn_bbox_trt8_cuda"
CONFIG="${PROJECT_DIR}/config/vision.yaml"
LOG_DIR="${PROJECT_DIR}/logs"

export LD_LIBRARY_PATH=/home/h/src/opencv/build/lib:/usr/local/cuda-11.4/targets/aarch64-linux/lib:/usr/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH}
export DISPLAY=:0
export XAUTHORITY=/home/h/.Xauthority

echo "[autostart] PROJECT_DIR=$PROJECT_DIR"
echo "[autostart] EXECUTABLE=$EXECUTABLE"
echo "[autostart] CONFIG=$CONFIG"
echo "[autostart] screen=$(which screen 2>/dev/null || echo not_found)"

if [ ! -x "$EXECUTABLE" ]; then
    echo "[autostart] ERROR: executable not found or not executable: $EXECUTABLE"
    ls -lh "$EXECUTABLE" 2>&1 || true
    exit 1
fi

if [ ! -f "$CONFIG" ]; then
    echo "[autostart] ERROR: config not found: $CONFIG"
    exit 1
fi

if ! command -v screen >/dev/null 2>&1; then
    echo "[autostart] ERROR: screen not installed"
    exit 1
fi

if screen -ls | grep -q "dart_detect"; then
    echo "[autostart] dart_detect already running"
    exit 0
fi

cd "$PROJECT_DIR" || exit 1

SCREEN_LOG="${LOG_DIR}/$(date '+%Y-%m-%d_%H-%M-%S').screenlog"
echo "[autostart] SCREEN_LOG=$SCREEN_LOG"
echo "[autostart] starting screen..."

screen -L -Logfile "$SCREEN_LOG" -dmS dart_detect bash -lc "export LD_LIBRARY_PATH='/home/h/src/opencv/build/lib:/usr/local/cuda-11.4/targets/aarch64-linux/lib:/usr/lib/aarch64-linux-gnu:'\$LD_LIBRARY_PATH; cd '$PROJECT_DIR' && '$EXECUTABLE' '$CONFIG'; echo '[screen] program exited with code:' \$?; sleep 20"

RET=$?
echo "[autostart] screen ret=$RET"

sleep 1
echo "[autostart] screen list after start:"
screen -ls || true

echo "[autostart] done"
} >> "$LOG_BOOT" 2>&1
