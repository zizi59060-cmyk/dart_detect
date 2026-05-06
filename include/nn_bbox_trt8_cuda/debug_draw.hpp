#pragma once

#include "nn_bbox_trt8_cuda/types.hpp"
#include <opencv2/opencv.hpp>

namespace nn_bbox_trt8_cuda {

void drawDebug(cv::Mat& frame, const TargetState& state);

}  // namespace nn_bbox_trt8_cuda
