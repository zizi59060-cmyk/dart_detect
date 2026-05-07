#pragma once

#include "nn_bbox_trt8_cuda/app_config.hpp"
#include "nn_bbox_trt8_cuda/types.hpp"

#include <opencv2/opencv.hpp>

#include <vector>

namespace nn_bbox_trt8_cuda {

class TraditionalCvDetector {
public:
    explicit TraditionalCvDetector(const TraditionalCvConfig& cfg);

    bool init();

    // 兼容旧代码：返回面积最大的目标；没有目标时返回 valid=false 的 Detection
    Detection detect(const cv::Mat& frame);

    // 返回所有传统视觉检测目标
    std::vector<Detection> detectAll(const cv::Mat& frame);

private:
    cv::Mat preprocess(const cv::Mat& frame) const;

    std::vector<Detection> parseMask(
        const cv::Mat& mask,
        const cv::Size& image_size
    ) const;

private:
    TraditionalCvConfig cfg_;
};

}  // namespace nn_bbox_trt8_cuda