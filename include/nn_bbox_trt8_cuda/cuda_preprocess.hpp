#pragma once

#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>

namespace nn_bbox_trt8_cuda {

struct LetterboxInfo {
    float scale = 1.0f;
    float pad_x = 0.0f;
    float pad_y = 0.0f;
    int input_w = 0;
    int input_h = 0;
    int src_w = 0;
    int src_h = 0;
};

// Uses OpenCV CUDA upload/cvtColor/resize/copyMakeBorder-like ROI copy,
// then a CUDA kernel converts RGB HWC uint8 to NCHW float32 [0,1].
bool preprocessBgrLetterboxCuda(
    const cv::Mat& bgr,
    float* dst_device_nchw,
    int input_w,
    int input_h,
    LetterboxInfo& info,
    cudaStream_t stream
);

}  // namespace nn_bbox_trt8_cuda
