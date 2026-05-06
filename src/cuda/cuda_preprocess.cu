#include "nn_bbox_trt8_cuda/cuda_preprocess.hpp"

#include <opencv2/core/cuda.hpp>
#include <opencv2/core/cuda_stream_accessor.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudawarping.hpp>
#include <cuda_runtime.h>
#include <iostream>
#include <algorithm>

namespace nn_bbox_trt8_cuda {

__global__ void rgbU8HwcToNchwF32Kernel(
    const unsigned char* src,
    size_t src_step,
    float* dst,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const unsigned char* p = src + y * src_step + x * 3;
    int idx = y * width + x;
    int hw = width * height;

    // Input canvas is RGB.
    dst[idx] = static_cast<float>(p[0]) / 255.0f;
    dst[hw + idx] = static_cast<float>(p[1]) / 255.0f;
    dst[2 * hw + idx] = static_cast<float>(p[2]) / 255.0f;
}

bool preprocessBgrLetterboxCuda(
    const cv::Mat& bgr,
    float* dst_device_nchw,
    int input_w,
    int input_h,
    LetterboxInfo& info,
    cudaStream_t stream
) {
    if (bgr.empty() || dst_device_nchw == nullptr || input_w <= 0 || input_h <= 0) {
        return false;
    }

    info.input_w = input_w;
    info.input_h = input_h;
    info.src_w = bgr.cols;
    info.src_h = bgr.rows;

    const float scale = std::min(input_w / static_cast<float>(bgr.cols),
                                 input_h / static_cast<float>(bgr.rows));
    const int resized_w = std::max(1, static_cast<int>(std::round(bgr.cols * scale)));
    const int resized_h = std::max(1, static_cast<int>(std::round(bgr.rows * scale)));
    const int pad_x = (input_w - resized_w) / 2;
    const int pad_y = (input_h - resized_h) / 2;

    info.scale = scale;
    info.pad_x = static_cast<float>(pad_x);
    info.pad_y = static_cast<float>(pad_y);

    try {
        cv::cuda::Stream cv_stream = cv::cuda::StreamAccessor::wrapStream(stream);

        cv::cuda::GpuMat gpu_bgr;
        cv::cuda::GpuMat gpu_rgb;
        cv::cuda::GpuMat gpu_resized;
        cv::cuda::GpuMat gpu_canvas(input_h, input_w, CV_8UC3);

        gpu_bgr.upload(bgr, cv_stream);
        cv::cuda::cvtColor(gpu_bgr, gpu_rgb, cv::COLOR_BGR2RGB, 0, cv_stream);
        cv::cuda::resize(gpu_rgb, gpu_resized, cv::Size(resized_w, resized_h), 0, 0, cv::INTER_LINEAR, cv_stream);

        gpu_canvas.setTo(cv::Scalar(114, 114, 114), cv_stream);
        cv::Rect roi(pad_x, pad_y, resized_w, resized_h);
        gpu_resized.copyTo(gpu_canvas(roi), cv_stream);

        dim3 block(16, 16);
        dim3 grid((input_w + block.x - 1) / block.x, (input_h + block.y - 1) / block.y);

        rgbU8HwcToNchwF32Kernel<<<grid, block, 0, stream>>>(
            gpu_canvas.ptr<unsigned char>(),
            gpu_canvas.step,
            dst_device_nchw,
            input_w,
            input_h
        );

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::cerr << "[CUDA Preprocess] kernel failed: " << cudaGetErrorString(err) << std::endl;
            return false;
        }

        return true;
    } catch (const cv::Exception& e) {
        std::cerr << "[CUDA Preprocess] OpenCV CUDA exception: " << e.what() << std::endl;
        return false;
    }
}

}  // namespace nn_bbox_trt8_cuda
