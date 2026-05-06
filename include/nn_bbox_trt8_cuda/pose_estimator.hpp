#pragma once

#include "nn_bbox_trt8_cuda/types.hpp"
#include "nn_bbox_trt8_cuda/app_config.hpp"

#include <opencv2/opencv.hpp>

namespace nn_bbox_trt8_cuda {

class PoseEstimator {
public:
    PoseEstimator(
        const PoseConfig& pose_cfg,
        const CameraIntrinsicConfig& intrinsic_cfg
    );

    PoseEstimate estimate(const Detection& det) const;

private:
    PoseEstimate estimateByKDistance(const Detection& det) const;
    PoseEstimate estimateByIntrinsicBbox(const Detection& det) const;

private:
    PoseConfig pose_cfg_;
    CameraIntrinsicConfig intrinsic_cfg_;
};

}  // namespace nn_bbox_trt8_cuda