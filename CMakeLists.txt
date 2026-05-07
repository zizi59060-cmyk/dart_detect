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

# 默认编译 video_infer_test
option(BUILD_VIDEO_INFER_TEST "Build video_infer_test tool" ON)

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
# OpenCV
# ============================================================
find_package(OpenCV REQUIRED COMPONENTS
    core
    imgproc
    highgui
    videoio
    calib3d
    dnn
    cudaimgproc
    cudawarping
    cudaarithm
)

message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV include dirs: ${OpenCV_INCLUDE_DIRS}")
message(STATUS "OpenCV libs from OpenCVConfig: ${OpenCV_LIBS}")

set(OPENCV_LIB_HINTS
    /home/h/src/opencv/build/lib
    /usr/local/lib
    /usr/lib/aarch64-linux-gnu
    /usr/lib/x86_64-linux-gnu
)

find_library(OPENCV_CORE_LIB
    opencv_core
    HINTS ${OPENCV_LIB_HINTS}
)

find_library(OPENCV_IMGPROC_LIB
    opencv_imgproc
    HINTS ${OPENCV_LIB_HINTS}
)

find_library(OPENCV_HIGHGUI_LIB
    opencv_highgui
    HINTS ${OPENCV_LIB_HINTS}
)

find_library(OPENCV_VIDEOIO_LIB
    opencv_videoio
    HINTS ${OPENCV_LIB_HINTS}
)

find_library(OPENCV_CALIB3D_LIB
    opencv_calib3d
    HINTS ${OPENCV_LIB_HINTS}
)

find_library(OPENCV_DNN_LIB
    opencv_dnn
    HINTS ${OPENCV_LIB_HINTS}
)

find_library(OPENCV_CUDAIMGPROC_LIB
    opencv_cudaimgproc
    HINTS ${OPENCV_LIB_HINTS}
)

find_library(OPENCV_CUDAWARPING_LIB
    opencv_cudawarping
    HINTS ${OPENCV_LIB_HINTS}
)

find_library(OPENCV_CUDAARITHM_LIB
    opencv_cudaarithm
    HINTS ${OPENCV_LIB_HINTS}
)

if(NOT OPENCV_CORE_LIB)
    message(FATAL_ERROR "Cannot find libopencv_core.so.")
endif()

if(NOT OPENCV_IMGPROC_LIB)
    message(FATAL_ERROR "Cannot find libopencv_imgproc.so.")
endif()

if(NOT OPENCV_HIGHGUI_LIB)
    message(FATAL_ERROR "Cannot find libopencv_highgui.so.")
endif()

if(NOT OPENCV_VIDEOIO_LIB)
    message(FATAL_ERROR "Cannot find libopencv_videoio.so.")
endif()

if(NOT OPENCV_CALIB3D_LIB)
    message(FATAL_ERROR "Cannot find libopencv_calib3d.so.")
endif()

if(NOT OPENCV_DNN_LIB)
    message(FATAL_ERROR "Cannot find libopencv_dnn.so.")
endif()

if(NOT OPENCV_CUDAIMGPROC_LIB)
    message(FATAL_ERROR "Cannot find libopencv_cudaimgproc.so.")
endif()

if(NOT OPENCV_CUDAWARPING_LIB)
    message(FATAL_ERROR "Cannot find libopencv_cudawarping.so.")
endif()

if(NOT OPENCV_CUDAARITHM_LIB)
    message(FATAL_ERROR "Cannot find libopencv_cudaarithm.so.")
endif()

message(STATUS "OpenCV core: ${OPENCV_CORE_LIB}")
message(STATUS "OpenCV imgproc: ${OPENCV_IMGPROC_LIB}")
message(STATUS "OpenCV highgui: ${OPENCV_HIGHGUI_LIB}")
message(STATUS "OpenCV videoio: ${OPENCV_VIDEOIO_LIB}")
message(STATUS "OpenCV calib3d: ${OPENCV_CALIB3D_LIB}")
message(STATUS "OpenCV dnn: ${OPENCV_DNN_LIB}")
message(STATUS "OpenCV cudaimgproc: ${OPENCV_CUDAIMGPROC_LIB}")
message(STATUS "OpenCV cudawarping: ${OPENCV_CUDAWARPING_LIB}")
message(STATUS "OpenCV cudaarithm: ${OPENCV_CUDAARITHM_LIB}")

# ============================================================
# TensorRT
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
# ============================================================
set(OPENCV_CONTRIB_INCLUDE_DIRS
    /home/h/src/opencv_contrib/modules/cudaimgproc/include
    /home/h/src/opencv_contrib/modules/cudawarping/include
    /home/h/src/opencv_contrib/modules/cudaarithm/include
)

# ============================================================
# OpenCV 链接库
#
# 使用 linker group 解决静态/半静态或库顺序导致的 undefined reference。
# ============================================================
set(OPENCV_EXTRA_LIBS
    -Wl,--start-group

    ${OpenCV_LIBS}

    ${OPENCV_CUDAIMGPROC_LIB}
    ${OPENCV_CUDAWARPING_LIB}
    ${OPENCV_CUDAARITHM_LIB}

    ${OPENCV_DNN_LIB}
    ${OPENCV_CALIB3D_LIB}
    ${OPENCV_VIDEOIO_LIB}
    ${OPENCV_HIGHGUI_LIB}
    ${OPENCV_IMGPROC_LIB}
    ${OPENCV_CORE_LIB}

    -Wl,--end-group
)

# ============================================================
# TensorRT 链接库
# ============================================================
set(TENSORRT_EXTRA_LIBS
    ${NVINFER_LIB}
)

if(NVINFER_PLUGIN_LIB)
    list(APPEND TENSORRT_EXTRA_LIBS
        ${NVINFER_PLUGIN_LIB}
    )
endif()

if(NVONNXPARSER_LIB)
    list(APPEND TENSORRT_EXTRA_LIBS
        ${NVONNXPARSER_LIB}
    )
endif()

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
    src/traditional_cv_detector.cpp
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
    ${OPENCV_EXTRA_LIBS}
    ${TENSORRT_EXTRA_LIBS}
    ${CUDART_LIB}
)

set_target_properties(nn_bbox_trt8_cuda PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    BUILD_RPATH "/home/h/src/opencv/build/lib;/usr/local/cuda-11.4/targets/aarch64-linux/lib;/usr/lib/aarch64-linux-gnu"
    INSTALL_RPATH "/home/h/src/opencv/build/lib;/usr/local/cuda-11.4/targets/aarch64-linux/lib;/usr/lib/aarch64-linux-gnu"
)

target_compile_definitions(nn_bbox_trt8_cuda PRIVATE
    TRT8_PROJECT=1
)

# ============================================================
# video_infer_test
#
# 现在支持：
#   detector.backend: "tensorrt"
#   detector.backend: "traditional_cv"
# ============================================================
if(BUILD_VIDEO_INFER_TEST)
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
        src/traditional_cv_detector.cpp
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
        ${OPENCV_EXTRA_LIBS}
        ${TENSORRT_EXTRA_LIBS}
        ${CUDART_LIB}
    )

    set_target_properties(video_infer_test PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
        BUILD_RPATH "/home/h/src/opencv/build/lib;/usr/local/cuda-11.4/targets/aarch64-linux/lib;/usr/lib/aarch64-linux-gnu"
        INSTALL_RPATH "/home/h/src/opencv/build/lib;/usr/local/cuda-11.4/targets/aarch64-linux/lib;/usr/lib/aarch64-linux-gnu"
    )

    target_compile_definitions(video_infer_test PRIVATE
        TRT8_PROJECT=1
    )
endif()

# ============================================================
# 可选安装
# ============================================================
install(TARGETS nn_bbox_trt8_cuda
    RUNTIME DESTINATION bin
)

if(BUILD_VIDEO_INFER_TEST)
    install(TARGETS video_infer_test
        RUNTIME DESTINATION bin
    )

# ============================================================
# 传统视觉离线视频测试程序
#
# 这个 target 完全不链接 TensorRT，不编译 cuda_preprocess.cu，
# 因此运行时不可能出现 [CUDA Preprocess]。
#
# 用法：
#   ./video_infer_test_cv ../config/vision.yaml /home/h/test_target.mp4
# ============================================================
add_executable(video_infer_test_cv
    src/video_infer_test_cv.cpp
)

target_sources(video_infer_test_cv PRIVATE
    src/app_config.cpp
    src/crc16.cpp
    src/debug_draw.cpp
    src/direction_solver.cpp
    src/pose_estimator.cpp
    src/traditional_cv_detector.cpp
)

target_include_directories(video_infer_test_cv PRIVATE
    include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(video_infer_test_cv PRIVATE
    ${OpenCV_LIBS}
    ${OPENCV_CORE_LIB}
    ${OPENCV_IMGPROC_LIB}
    ${OPENCV_HIGHGUI_LIB}
    ${OPENCV_VIDEOIO_LIB}
    ${OPENCV_CALIB3D_LIB}
)

set_target_properties(video_infer_test_cv PROPERTIES
    BUILD_RPATH "/home/h/src/opencv/build/lib;/usr/lib/aarch64-linux-gnu"
    INSTALL_RPATH "/home/h/src/opencv/build/lib;/usr/lib/aarch64-linux-gnu"
)

install(TARGETS video_infer_test_cv
    RUNTIME DESTINATION bin
)

endif()