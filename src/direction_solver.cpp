#include "nn_bbox_trt8_cuda/direction_solver.hpp"

namespace nn_bbox_trt8_cuda {

DirectionSolver::DirectionSolver(const DirectionConfig& cfg)
    : cfg_(cfg) {}

DirectionCode DirectionSolver::solve(
    const Detection& det,
    const PoseEstimate& pose,
    int image_w,
    int image_h
) const {
    if (cfg_.method == "metric_xy" && pose.valid) {
        return solveByMetricXY(pose);
    }

    return solveByPixelCenter(det, image_w, image_h);
}

DirectionCode DirectionSolver::solveByPixelCenter(
    const Detection& det,
    int image_w,
    int image_h
) const {
    DirectionCode code;

    if (!det.valid) {
        return code;
    }

    const float center_x = image_w * 0.5f;
    const float center_y = image_h * 0.5f;

    if (det.center_x < center_x - cfg_.deadzone_x_px) {
        code.h = 'l';
    } else if (det.center_x > center_x + cfg_.deadzone_x_px) {
        code.h = 'r';
    } else {
        code.h = 'c';
    }

    if (det.center_y < center_y - cfg_.deadzone_y_px) {
        code.v = 'u';
    } else if (det.center_y > center_y + cfg_.deadzone_y_px) {
        code.v = 'd';
    } else {
        code.v = 'c';
    }

    return code;
}

DirectionCode DirectionSolver::solveByMetricXY(
    const PoseEstimate& pose
) const {
    DirectionCode code;

    if (!pose.valid) {
        return code;
    }

    if (pose.x < -cfg_.deadzone_x_m) {
        code.h = 'l';
    } else if (pose.x > cfg_.deadzone_x_m) {
        code.h = 'r';
    } else {
        code.h = 'c';
    }

    if (pose.y < -cfg_.deadzone_y_m) {
        code.v = 'u';
    } else if (pose.y > cfg_.deadzone_y_m) {
        code.v = 'd';
    } else {
        code.v = 'c';
    }

    return code;
}

}  // namespace nn_bbox_trt8_cuda