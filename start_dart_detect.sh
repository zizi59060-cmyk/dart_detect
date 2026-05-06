#!/usr/bin/env bash
set -e

# =========================
# 项目路径
# =========================
PROJECT_DIR="/home/h/dart_detect"
EXECUTABLE="${PROJECT_DIR}/build/nn_bbox_trt8_cuda"
CONFIG="${PROJECT_DIR}/config/vision.yaml"

# =========================
# CUDA / TensorRT / OpenCV 动态库路径
# 根据你的 Jetson 环境保留这些路径
# =========================
export LD_LIBRARY_PATH=/usr/local/cuda-11.4/targets/aarch64-linux/lib:${LD_LIBRARY_PATH}
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH}
export LD_LIBRARY_PATH=/home/h/src/opencv/build/lib:${LD_LIBRARY_PATH}

# =========================
# 显示环境
# 如果你要显示 OpenCV 窗口，需要 DISPLAY
# 如果是纯后台运行，可在 yaml 里设置 show_image: 0
# =========================
export DISPLAY=:0
export XAUTHORITY=/home/h/.Xauthority

# =========================
# 等待系统设备初始化
# =========================
sleep 5

# =========================
# 检查文件
# =========================
if [ ! -f "$EXECUTABLE" ]; then
    echo "[start_dart_detect] executable not found: $EXECUTABLE"
    exit 1
fi

if [ ! -f "$CONFIG" ]; then
    echo "[start_dart_detect] config not found: $CONFIG"
    exit 1
fi

# =========================
# 启动程序
# =========================
cd "$PROJECT_DIR"
exec "$EXECUTABLE" "$CONFIG"
