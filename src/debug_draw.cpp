#include "nn_bbox_trt8_cuda/debug_draw.hpp"

#include <cstdio>

namespace nn_bbox_trt8_cuda {

void drawDebug(cv::Mat& frame, const TargetState& state) {
    if (frame.empty()) {
        return;
    }

    int w = frame.cols;
    int h = frame.rows;

    cv::line(
        frame,
        cv::Point(w / 2, 0),
        cv::Point(w / 2, h),
        cv::Scalar(0, 0, 255),
        1
    );

    cv::line(
        frame,
        cv::Point(0, h / 2),
        cv::Point(w, h / 2),
        cv::Scalar(0, 0, 255),
        1
    );

    if (state.tracking && state.det.valid) {
        cv::rectangle(
            frame,
            state.det.bbox,
            cv::Scalar(0, 255, 0),
            2
        );

        cv::circle(
            frame,
            cv::Point(
                static_cast<int>(state.det.center_x),
                static_cast<int>(state.det.center_y)
            ),
            5,
            cv::Scalar(0, 255, 255),
            -1
        );

        char line1[256];
        std::snprintf(
            line1,
            sizeof(line1),
            "Dist: %.2fm Dir: %c%c Score: %.2f",
            state.pose.distance_m,
            state.dir.h,
            state.dir.v,
            state.det.score
        );

        cv::putText(
            frame,
            line1,
            cv::Point(20, 35),
            cv::FONT_HERSHEY_SIMPLEX,
            0.8,
            cv::Scalar(0, 255, 0),
            2
        );

        char line2[256];
        std::snprintf(
            line2,
            sizeof(line2),
            "xyz: %.3f %.3f %.3f | intrinsic: %d",
            state.pose.x,
            state.pose.y,
            state.pose.z,
            state.pose.intrinsic_used ? 1 : 0
        );

        cv::putText(
            frame,
            line2,
            cv::Point(20, 70),
            cv::FONT_HERSHEY_SIMPLEX,
            0.7,
            cv::Scalar(0, 255, 255),
            2
        );
    } else {
        cv::putText(
            frame,
            "NO TARGET",
            cv::Point(20, 35),
            cv::FONT_HERSHEY_SIMPLEX,
            0.8,
            cv::Scalar(0, 0, 255),
            2
        );
    }
}

}  // namespace nn_bbox_trt8_cuda