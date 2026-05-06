#!/usr/bin/env bash
set -e

echo "============================================================"
echo " 1. GPU / NVIDIA driver"
echo "============================================================"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
else
  echo "ERROR: nvidia-smi not found. NVIDIA driver may not be installed."
fi

echo
echo "============================================================"
echo " 2. CUDA compiler / runtime"
echo "============================================================"
if command -v nvcc >/dev/null 2>&1; then
  nvcc --version
else
  echo "WARN: nvcc not found. Runtime may exist, but CUDA toolkit is not complete."
fi

echo "CUDA library paths:"
ldconfig -p | grep -E "libcudart|libcuda.so" || true

echo
echo "============================================================"
echo " 3. TensorRT"
echo "============================================================"
if command -v trtexec >/dev/null 2>&1; then
  trtexec --version || true
else
  echo "WARN: trtexec not found in PATH. Try /usr/src/tensorrt/bin/trtexec"
  if [ -x /usr/src/tensorrt/bin/trtexec ]; then
    /usr/src/tensorrt/bin/trtexec --version || true
  fi
fi

echo "TensorRT packages:"
dpkg -l | grep -Ei "tensorrt|nvinfer|nvonnxparser|nvparsers" || true

echo "TensorRT libraries:"
ldconfig -p | grep -E "libnvinfer|libnvonnxparser|libnvinfer_plugin" || true

echo
echo "============================================================"
echo " 4. OpenCV"
echo "============================================================"
if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists opencv4; then
  echo "OpenCV pkg-config version:"
  pkg-config --modversion opencv4
  echo "OpenCV pkg-config libs:"
  pkg-config --libs opencv4
else
  echo "ERROR: pkg-config opencv4 not found. Install libopencv-dev or your CUDA OpenCV pkgconfig."
fi

echo
echo "============================================================"
echo " 5. Compile and run OpenCV CUDA check"
echo "============================================================"
if pkg-config --exists opencv4; then
  g++ tools/check_opencv_cuda.cpp -o /tmp/check_opencv_cuda $(pkg-config --cflags --libs opencv4)
  /tmp/check_opencv_cuda
else
  echo "SKIP: opencv4 pkg-config not available."
fi

echo
echo "============================================================"
echo " 6. Compile and run TensorRT check"
echo "============================================================"
TRT_INC=""
if [ -f /usr/include/x86_64-linux-gnu/NvInfer.h ]; then
  TRT_INC="-I/usr/include/x86_64-linux-gnu"
elif [ -f /usr/include/NvInfer.h ]; then
  TRT_INC="-I/usr/include"
else
  echo "ERROR: NvInfer.h not found in /usr/include or /usr/include/x86_64-linux-gnu"
fi

if [ -n "$TRT_INC" ]; then
  g++ tools/check_trt.cpp -o /tmp/check_trt $TRT_INC -lnvinfer -lcudart -L/usr/local/cuda/lib64
  /tmp/check_trt
fi

echo
echo "============================================================"
echo " 7. Summary hints"
echo "============================================================"
echo "If OpenCV CUDA device count is 0, your OpenCV is CPU-only."
echo "If TensorRT compile fails, install TensorRT dev packages, not only runtime."
echo "If trtexec exists but engine cannot run, check engine build GPU/TRT version compatibility."
