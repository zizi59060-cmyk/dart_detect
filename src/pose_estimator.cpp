#include "nn_bbox_trt8_cuda/pose_estimator.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace nn_bbox_trt8_cuda {

PoseEstimator::PoseEstimator(
    const PoseConfig& pose_cfg,
    const CameraIntrinsicConfig& intrinsic_cfg
)
    : pose_cfg_(pose_cfg),
      intrinsic_cfg_(intrinsic_cfg) {}

PoseEstimate PoseEstimator::estimate(const Detection& det) const {
    if (!det.valid) {
        return PoseEstimate{};
    }

    if (pose_cfg_.method == "intrinsic_bbox") {
        PoseEstimate pose = estimateByIntrinsicBbox(det);

        // 如果内参估计失败，自动退回 Python 经验估距
        if (pose.valid) {
            return pose;
        }

        return estimateByKDistance(det);
    }

    return estimateByKDistance(det);
}

PoseEstimate PoseEstimator::estimateByKDistance(const Detection& det) const {
    PoseEstimate pose;

    if (!det.valid) {
        return pose;
    }

    float size = std::max(det.bbox.width, det.bbox.height);
    size = std::max(size, pose_cfg_.min_bbox_size_px);

    float distance = pose_cfg_.k_distance / size;

    if (!std::isfinite(distance)) {
        return pose;
    }

    distance = std::clamp(distance, 0.0f, pose_cfg_.max_distance_m);

    pose.valid = true;
    pose.distance_m = distance;
    pose.z = distance;
    pose.x = 0.0f;
    pose.y = 0.0f;
    pose.intrinsic_used = false;

    return pose;
}

PoseEstimate PoseEstimator::estimateByIntrinsicBbox(const Detection& det) const {
    PoseEstimate pose;

    if (!det.valid) {
        return pose;
    }

    const cv::Mat& K = intrinsic_cfg_.camera_matrix;
    const cv::Mat& D = intrinsic_cfg_.dist_coeffs;

    if (K.empty() || K.rows != 3 || K.cols != 3) {
        std::cerr << "[PoseEstimator] Invalid camera_matrix, fallback to k_distance." << std::endl;
        return pose;
    }

    const double fx = K.at<double>(0, 0);
    const double fy = K.at<double>(1, 1);

    if (fx <= 0.0 || fy <= 0.0) {
        std::cerr << "[PoseEstimator] Invalid fx/fy, fallback to k_distance." << std::endl;
        return pose;
    }

    const float bbox_w = std::max(det.bbox.width, pose_cfg_.min_bbox_size_px);
    const float bbox_h = std::max(det.bbox.height, pose_cfg_.min_bbox_size_px);

    float z_from_w = 0.0f;
    float z_from_h = 0.0f;
    int valid_z_count = 0;

    if (pose_cfg_.target_width_m > 1e-6f) {
        z_from_w = static_cast<float>(fx * pose_cfg_.target_width_m / bbox_w);
        valid_z_count++;
    }

    if (pose_cfg_.target_height_m > 1e-6f) {
        z_from_h = static_cast<float>(fy * pose_cfg_.target_height_m / bbox_h);
        valid_z_count++;
    }

    if (valid_z_count <= 0) {
        std::cerr << "[PoseEstimator] target_width_m and target_height_m invalid." << std::endl;
        return pose;
    }

    float z = 0.0f;

    if (valid_z_count == 2) {
        z = 0.5f * (z_from_w + z_from_h);
    } else if (pose_cfg_.target_width_m > 1e-6f) {
        z = z_from_w;
    } else {
        z = z_from_h;
    }
    std::cout << "[PoseDebug] "
          << "fx=" << fx
          << " fy=" << fy
          << " target_w=" << pose_cfg_.target_width_m
          << " target_h=" << pose_cfg_.target_height_m
          << " bbox_w=" << bbox_w
          << " bbox_h=" << bbox_h
          << " z_from_w=" << z_from_w
          << " z_from_h=" << z_from_h
          << " z=" << z
          << std::endl;
          
    if (!std::isfinite(z) || z <= 0.0f || z > pose_cfg_.max_distance_m) {
        return pose;
    }

    // 使用畸变参数把 bbox 中心点转成归一化相机坐标
    std::vector<cv::Point2f> img_pts;
    img_pts.emplace_back(det.center_x, det.center_y);

    std::vector<cv::Point2f> undist_norm_pts;

    if (!D.empty()) {
        cv::undistortPoints(img_pts, undist_norm_pts, K, D);
    } else {
        cv::Mat zeroD = cv::Mat::zeros(1, 5, CV_64F);
        cv::undistortPoints(img_pts, undist_norm_pts, K, zeroD);
    }

    if (undist_norm_pts.empty()) {
        return pose;
    }

    const float nx = undist_norm_pts[0].x;
    const float ny = undist_norm_pts[0].y;

    const float x = nx * z;
    const float y = ny * z;

    if (!std::isfinite(x) || !std::isfinite(y)) {
        return pose;
    }

    pose.valid = true;
    pose.x = x;
    pose.y = y;
    pose.z = z;
    pose.distance_m = z;
    pose.intrinsic_used = true;

    return pose;
}

}  // namespace nn_bbox_trt8_cuda