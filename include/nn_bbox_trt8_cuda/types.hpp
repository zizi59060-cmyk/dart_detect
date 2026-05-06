#pragma once

#include <opencv2/opencv.hpp>
#include <cstdint>
#include <vector>

namespace nn_bbox_trt8_cuda {

struct Detection {
    bool valid = false;
    int class_id = -1;
    float score = 0.0f;

    // 原图坐标系下的 bbox: x, y, width, height
    cv::Rect2f bbox;

    float center_x = 0.0f;
    float center_y = 0.0f;
};

struct PoseEstimate {
    bool valid = false;

    // 相机坐标系，单位 m
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    float distance_m = 0.0f;
    bool intrinsic_used = false;
};

struct DirectionCode {
    char h = 'c';
    char v = 'c';
};

struct TargetState {
    bool tracking = false;

    Detection det;
    PoseEstimate pose;
    DirectionCode dir;
};

struct TargetForSend {
    bool valid = false;

    Detection det;
    PoseEstimate pose;

    // 相对于画面中心的像素误差
    float error_x = 0.0f;
    float error_y = 0.0f;
};

}  // namespace nn_bbox_trt8_cuda