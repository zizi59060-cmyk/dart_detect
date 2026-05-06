#pragma once

#include "nn_bbox_trt8_cuda/types.hpp"
#include "nn_bbox_trt8_cuda/app_config.hpp"

namespace nn_bbox_trt8_cuda {

class DirectionSolver {
public:
    explicit DirectionSolver(const DirectionConfig& cfg);

    DirectionCode solve(
        const Detection& det,
        const PoseEstimate& pose,
        int image_w,
        int image_h
    ) const;

private:
    DirectionCode solveByPixelCenter(
        const Detection& det,
        int image_w,
        int image_h
    ) const;

    DirectionCode solveByMetricXY(
        const PoseEstimate& pose
    ) const;

private:
    DirectionConfig cfg_;
};

}  // namespace nn_bbox_trt8_cuda