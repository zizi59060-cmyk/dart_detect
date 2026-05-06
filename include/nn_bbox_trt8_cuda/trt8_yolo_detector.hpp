#pragma once

#include "nn_bbox_trt8_cuda/app_config.hpp"
#include "nn_bbox_trt8_cuda/types.hpp"
#include "nn_bbox_trt8_cuda/cuda_preprocess.hpp"

#include <NvInfer.h>
#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace nn_bbox_trt8_cuda {

class TrtLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override;
};

struct DeviceBuffer {
    void* ptr = nullptr;
    std::size_t bytes = 0;

    void release() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }
};

class Trt8YoloDetector {
public:
    explicit Trt8YoloDetector(const DetectorConfig& cfg);
    ~Trt8YoloDetector();

    bool init();

    // 兼容旧代码：返回最高分目标；没有目标时返回 valid=false 的 Detection
    Detection detect(const cv::Mat& frame);

    // 新增：返回 NMS 后的全部目标，用于双目标发送逻辑
    std::vector<Detection> detectAll(const cv::Mat& frame);

private:
    bool loadEngine();
    bool allocateBuffers();

    bool inferRaw(
        const cv::Mat& frame,
        std::vector<float>& output,
        LetterboxInfo& lb
    );

    std::vector<Detection> parseOutputAll(
        const std::vector<float>& output,
        const LetterboxInfo& lb,
        int image_w,
        int image_h
    ) const;

    std::vector<Detection> parseDecoded6All(
        const std::vector<float>& output,
        const LetterboxInfo& lb,
        int image_w,
        int image_h
    ) const;

    std::vector<Detection> parseYolo5ChAll(
        const std::vector<float>& output,
        const LetterboxInfo& lb,
        int image_w,
        int image_h
    ) const;

    float restoreX(float x, const LetterboxInfo& lb) const;
    float restoreY(float y, const LetterboxInfo& lb) const;

private:
    DetectorConfig cfg_;
    TrtLogger logger_;

    nvinfer1::IRuntime* runtime_ = nullptr;
    nvinfer1::ICudaEngine* engine_ = nullptr;
    nvinfer1::IExecutionContext* context_ = nullptr;

    int input_index_ = -1;
    int output_index_ = -1;

    nvinfer1::Dims input_dims_{};
    nvinfer1::Dims output_dims_{};

    std::vector<void*> bindings_;

    DeviceBuffer input_buffer_;
    DeviceBuffer output_buffer_;

    std::size_t output_count_ = 0;

    cudaStream_t stream_ = nullptr;
};

}  // namespace nn_bbox_trt8_cuda