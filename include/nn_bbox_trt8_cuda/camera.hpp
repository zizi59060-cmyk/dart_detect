#pragma once

#include "nn_bbox_trt8_cuda/app_config.hpp"
#include <opencv2/opencv.hpp>

namespace nn_bbox_trt8_cuda {

class Camera {
public:
    explicit Camera(const CameraConfig& cfg) : cfg_(cfg) {}

    bool open();
    bool read(cv::Mat& frame);
    void release();
    bool isOpened() const;

private:
    CameraConfig cfg_;
    cv::VideoCapture cap_;
};

}  // namespace nn_bbox_trt8_cuda
