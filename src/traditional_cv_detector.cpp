#include "nn_bbox_trt8_cuda/traditional_cv_detector.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>

namespace nn_bbox_trt8_cuda {

TraditionalCvDetector::TraditionalCvDetector(const TraditionalCvConfig& cfg)
    : cfg_(cfg) {}

bool TraditionalCvDetector::init() {
    if (cfg_.d_threshold < 0) {
        cfg_.d_threshold = 0;
    }

    if (cfg_.d_threshold > 255) {
        cfg_.d_threshold = 255;
    }

    if (cfg_.one_one_diff < 0.0f) {
        cfg_.one_one_diff = 0.0f;
    }

    if (cfg_.min_area < 0.0f) {
        cfg_.min_area = 0.0f;
    }

    if (cfg_.max_detections <= 0) {
        cfg_.max_detections = 20;
    }

    if (cfg_.blur_size > 1 && cfg_.blur_size % 2 == 0) {
        cfg_.blur_size += 1;
    }

    if (cfg_.morph_size > 1 && cfg_.morph_size % 2 == 0) {
        cfg_.morph_size += 1;
    }

    std::cout << "[TraditionalCvDetector] init ok. "
              << "d_threshold=" << cfg_.d_threshold
              << ", one_one_diff=" << cfg_.one_one_diff
              << ", min_area=" << cfg_.min_area
              << ", blur_size=" << cfg_.blur_size
              << ", morph_size=" << cfg_.morph_size
              << ", max_detections=" << cfg_.max_detections
              << ", show_mask=" << cfg_.show_mask
              << std::endl;

    return true;
}

cv::Mat TraditionalCvDetector::preprocess(const cv::Mat& frame) const {
    cv::Mat src = frame;

    cv::Mat blurred;
    if (cfg_.blur_size > 1) {
        cv::GaussianBlur(
            frame,
            blurred,
            cv::Size(cfg_.blur_size, cfg_.blur_size),
            0.0
        );
        src = blurred;
    }

    std::vector<cv::Mat> channels;
    cv::split(src, channels);  // B, G, R

    cv::Mat max_rb;
    cv::max(channels[2], channels[0], max_rb);  // max(R, B)

    cv::Mat diff;
    cv::subtract(channels[1], max_rb, diff);    // G - max(R, B)

    cv::Mat mask;
    cv::threshold(
        diff,
        mask,
        cfg_.d_threshold,
        255,
        cv::THRESH_BINARY
    );

    if (cfg_.morph_size > 1) {
        cv::Mat kernel = cv::getStructuringElement(
            cv::MORPH_RECT,
            cv::Size(cfg_.morph_size, cfg_.morph_size)
        );

        cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);
        cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);
    }

    return mask;
}

std::vector<Detection> TraditionalCvDetector::parseMask(
    const cv::Mat& mask,
    const cv::Size& image_size
) const {
    std::vector<std::vector<cv::Point>> contours;
    contours.reserve(128);

    cv::findContours(
        mask,
        contours,
        cv::RETR_EXTERNAL,
        cv::CHAIN_APPROX_SIMPLE
    );

    std::vector<Detection> detections;
    detections.reserve(contours.size());

    for (const auto& contour : contours) {
        cv::Moments m = cv::moments(contour);
        float area = static_cast<float>(m.m00);

        if (area < cfg_.min_area) {
            continue;
        }

        if (area <= 0.0f) {
            continue;
        }

        cv::Rect box = cv::boundingRect(contour);

        if (box.width <= 0 || box.height <= 0) {
            continue;
        }

        float ratio = static_cast<float>(box.width) /
                      static_cast<float>(box.height);

        float ratio_min = 1.0f - cfg_.one_one_diff;
        float ratio_max = 1.0f + cfg_.one_one_diff;

        if (ratio < ratio_min || ratio > ratio_max) {
            continue;
        }

        float cx = static_cast<float>(m.m10 / m.m00);
        float cy = static_cast<float>(m.m01 / m.m00);

        if (cx < 0.0f ||
            cy < 0.0f ||
            cx >= static_cast<float>(image_size.width) ||
            cy >= static_cast<float>(image_size.height)) {
            continue;
        }

        Detection det;
        det.valid = true;
        det.class_id = 0;

        // 传统视觉没有神经网络置信度。
        // 这里用 area / bbox_area 生成一个 0~1 的伪 score，方便日志和排序。
        float box_area = static_cast<float>(box.area());

        if (box_area > 1.0f) {
            det.score = std::min(1.0f, area / box_area);
        } else {
            det.score = 1.0f;
        }

        det.bbox = cv::Rect2f(
            static_cast<float>(box.x),
            static_cast<float>(box.y),
            static_cast<float>(box.width),
            static_cast<float>(box.height)
        );

        det.center_x = cx;
        det.center_y = cy;

        detections.push_back(det);
    }

    // 面积大的优先
    std::sort(
        detections.begin(),
        detections.end(),
        [](const Detection& a, const Detection& b) {
            return a.bbox.area() > b.bbox.area();
        }
    );

    if (static_cast<int>(detections.size()) > cfg_.max_detections) {
        detections.resize(cfg_.max_detections);
    }

    return detections;
}

std::vector<Detection> TraditionalCvDetector::detectAll(const cv::Mat& frame) {
    if (frame.empty()) {
        return {};
    }

    cv::Mat mask = preprocess(frame);

    if (cfg_.show_mask) {
        cv::imshow("traditional_cv_mask", mask);
        cv::waitKey(1);
    }

    return parseMask(mask, frame.size());
}

Detection TraditionalCvDetector::detect(const cv::Mat& frame) {
    std::vector<Detection> detections = detectAll(frame);

    if (detections.empty()) {
        return Detection{};
    }

    return detections.front();
}

}  // namespace nn_bbox_trt8_cuda