cmake_minimum_required(VERSION 3.10)

project(nn_bbox_trt8_cuda LANGUAGES CXX CUDA)

# ============================================================
# 基础编译设置
# ============================================================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -DNDEBUG")

# ============================================================
# Jetson CUDA 11.4 路径
# ============================================================
set(CUDA_ROOT "/usr/local/cuda-11.4" CACHE PATH "CUDA root path")

set(CUDA_INCLUDE_DIR
    "${CUDA_ROOT}/targets/aarch64-linux/include"
)

set(CUDA_LIB_DIR
    "${CUDA_ROOT}/targets/aarch64-linux/lib"
)

if(NOT EXISTS "${CUDA_INCLUDE_DIR}/cuda_runtime.h")
    message(FATAL_ERROR "Cannot find cuda_runtime.h at ${CUDA_INCLUDE_DIR}/cuda_runtime.h")
endif()

if(NOT EXISTS "${CUDA_LIB_DIR}/libcudart.so")
    message(FATAL_ERROR "Cannot find libcudart.so at ${CUDA_LIB_DIR}/libcudart.so")
endif()

message(STATUS "CUDA_ROOT: ${CUDA_ROOT}")
message(STATUS "CUDA_INCLUDE_DIR: ${CUDA_INCLUDE_DIR}")
message(STATUS "CUDA_LIB_DIR: ${CUDA_LIB_DIR}")

# ============================================================
# OpenCV CUDA
# 推荐 cmake 时显式指定：
# cmake .. -DOpenCV_DIR=/home/h/src/opencv/build
# ============================================================
find_package(OpenCV REQUIRED)

message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV include dirs: ${OpenCV_INCLUDE_DIRS}")
message(STATUS "OpenCV libs: ${OpenCV_LIBS}")

# ============================================================
# TensorRT
# Jetson 上常见位置：
# include: /usr/include/aarch64-linux-gnu
# lib    : /usr/lib/aarch64-linux-gnu
# ============================================================
set(TENSORRT_ROOT "" CACHE PATH "TensorRT root path")

find_path(TENSORRT_INCLUDE_DIR
    NvInfer.h
    HINTS
        ${TENSORRT_ROOT}/include
        /usr/include
        /usr/include/aarch64-linux-gnu
        /usr/include/x86_64-linux-gnu
)

find_library(NVINFER_LIB
    nvinfer
    HINTS
        ${TENSORRT_ROOT}/lib
        ${TENSORRT_ROOT}/lib64
        /usr/lib
        /usr/lib/aarch64-linux-gnu
        /usr/lib/x86_64-linux-gnu
        ${CUDA_LIB_DIR}
)

find_library(NVINFER_PLUGIN_LIB
    nvinfer_plugin
    HINTS
        ${TENSORRT_ROOT}/lib
        ${TENSORRT_ROOT}/lib64
        /usr/lib
        /usr/lib/aarch64-linux-gnu
        /usr/lib/x86_64-linux-gnu
        ${CUDA_LIB_DIR}
)

find_library(NVONNXPARSER_LIB
    nvonnxparser
    HINTS
        ${TENSORRT_ROOT}/lib
        ${TENSORRT_ROOT}/lib64
        /usr/lib
        /usr/lib/aarch64-linux-gnu
        /usr/lib/x86_64-linux-gnu
        ${CUDA_LIB_DIR}
)

find_library(CUDART_LIB
    cudart
    HINTS
        ${CUDA_LIB_DIR}
        /usr/local/cuda/lib64
        /usr/lib/aarch64-linux-gnu
        /usr/lib/x86_64-linux-gnu
)

if(NOT TENSORRT_INCLUDE_DIR)
    message(FATAL_ERROR "Cannot find NvInfer.h. Check TensorRT installation.")
endif()

if(NOT NVINFER_LIB)
    message(FATAL_ERROR "Cannot find libnvinfer.so. Check TensorRT installation.")
endif()

if(NOT CUDART_LIB)
    message(FATAL_ERROR "Cannot find libcudart.so. Check CUDA installation.")
endif()

message(STATUS "TensorRT include: ${TENSORRT_INCLUDE_DIR}")
message(STATUS "TensorRT nvinfer: ${NVINFER_LIB}")
message(STATUS "TensorRT plugin: ${NVINFER_PLUGIN_LIB}")
message(STATUS "TensorRT onnxparser: ${NVONNXPARSER_LIB}")
message(STATUS "CUDA cudart: ${CUDART_LIB}")

# ============================================================
# OpenCV contrib CUDA 头文件兜底路径
# 如果 OpenCV_DIR=/home/h/src/opencv/build 后仍然找不到 cudaimgproc.hpp，
# 这里可以直接补 opencv_contrib 的模块 include。
# ============================================================
set(OPENCV_CONTRIB_INCLUDE_DIRS
    /home/h/src/opencv_contrib/modules/cudaimgproc/include
    /home/h/src/opencv_contrib/modules/cudawarping/include
)

# ============================================================
# 主程序源文件
# ============================================================
set(PROJECT_SOURCES
    src/main.cpp
    src/app_config.cpp
    src/camera.cpp
    src/crc16.cpp
    src/debug_draw.cpp
    src/direction_solver.cpp
    src/pose_estimator.cpp
    src/serial_bridge.cpp
    src/trt8_yolo_detector.cpp
    src/cuda/cuda_preprocess.cu
)

add_executable(nn_bbox_trt8_cuda
    ${PROJECT_SOURCES}
)

target_include_directories(nn_bbox_trt8_cuda PRIVATE
    include
    ${OpenCV_INCLUDE_DIRS}
    ${TENSORRT_INCLUDE_DIR}
    ${CUDA_INCLUDE_DIR}
    ${OPENCV_CONTRIB_INCLUDE_DIRS}
)

target_link_libraries(nn_bbox_trt8_cuda PRIVATE
    ${OpenCV_LIBS}
    ${NVINFER_LIB}
    ${CUDART_LIB}
)

if(NVINFER_PLUGIN_LIB)
    target_link_libraries(nn_bbox_trt8_cuda PRIVATE
        ${NVINFER_PLUGIN_LIB}
    )
endif()

if(NVONNXPARSER_LIB)
    target_link_libraries(nn_bbox_trt8_cuda PRIVATE
        ${NVONNXPARSER_LIB}
    )
endif()

set_target_properties(nn_bbox_trt8_cuda PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    BUILD_RPATH "/home/h/src/opencv/build/lib;/usr/local/cuda-11.4/targets/aarch64-linux/lib;/usr/lib/aarch64-linux-gnu"
    INSTALL_RPATH "/home/h/src/opencv/build/lib;/usr/local/cuda-11.4/targets/aarch64-linux/lib;/usr/lib/aarch64-linux-gnu"
)

target_compile_definitions(nn_bbox_trt8_cuda PRIVATE
    TRT8_PROJECT=1
)

# ============================================================
# 离线视频推理测试程序
# tools/video_infer_test.cpp
# 用于测试：
#   视频文件 -> TensorRT 检测 -> 距离估计 -> 像素坐标 -> CRC PacketHex
# 不打开相机，不发串口。
# ============================================================
add_executable(video_infer_test
    src/video_infer_test.cpp
)

target_sources(video_infer_test PRIVATE
    src/app_config.cpp
    src/crc16.cpp
    src/debug_draw.cpp
    src/direction_solver.cpp
    src/pose_estimator.cpp
    src/trt8_yolo_detector.cpp
    src/cuda/cuda_preprocess.cu
)

target_include_directories(video_infer_test PRIVATE
    include
    ${OpenCV_INCLUDE_DIRS}
    ${TENSORRT_INCLUDE_DIR}
    ${CUDA_INCLUDE_DIR}
    ${OPENCV_CONTRIB_INCLUDE_DIRS}
)

target_link_libraries(video_infer_test PRIVATE
    ${OpenCV_LIBS}
    ${NVINFER_LIB}
    ${CUDART_LIB}
)

if(NVINFER_PLUGIN_LIB)
    target_link_libraries(video_infer_test PRIVATE
        ${NVINFER_PLUGIN_LIB}
    )
endif()

if(NVONNXPARSER_LIB)
    target_link_libraries(video_infer_test PRIVATE
        ${NVONNXPARSER_LIB}
    )
endif()

set_target_properties(video_infer_test PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    BUILD_RPATH "/home/h/src/opencv/build/lib;/usr/local/cuda-11.4/targets/aarch64-linux/lib;/usr/lib/aarch64-linux-gnu"
    INSTALL_RPATH "/home/h/src/opencv/build/lib;/usr/local/cuda-11.4/targets/aarch64-linux/lib;/usr/lib/aarch64-linux-gnu"
)

target_compile_definitions(video_infer_test PRIVATE
    TRT8_PROJECT=1
)

# ============================================================
# 可选安装
# ============================================================
install(TARGETS nn_bbox_trt8_cuda video_infer_test
    RUNTIME DESTINATION bin
)