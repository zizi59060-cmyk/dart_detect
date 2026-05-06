#include "nn_bbox_trt8_cuda/camera.hpp"

#include <iostream>
#include <thread>
#include <chrono>

namespace nn_bbox_trt8_cuda {

bool Camera::open() {
    release();

    int api = cfg_.use_v4l2 ? cv::CAP_V4L2 : cv::CAP_ANY;
    std::cout << "[Camera] Opening device " << cfg_.device_id << " api=" << api << std::endl;

    cap_.open(cfg_.device_id, api);
    if (!cap_.isOpened()) {
        std::cerr << "[Camera] Failed to open camera." << std::endl;
        return false;
    }

    cap_.set(cv::CAP_PROP_FRAME_WIDTH, cfg_.width);
    cap_.set(cv::CAP_PROP_FRAME_HEIGHT, cfg_.height);
    cap_.set(cv::CAP_PROP_FPS, cfg_.fps);

    // Same idea as the Python script. Different cameras may interpret these values differently.
    cap_.set(cv::CAP_PROP_AUTO_EXPOSURE, cfg_.auto_exposure);
    cap_.set(cv::CAP_PROP_EXPOSURE, cfg_.exposure);

    std::this_thread::sleep_for(std::chrono::milliseconds(500));

    cv::Mat tmp;
    if (!cap_.read(tmp) || tmp.empty()) {
        std::cerr << "[Camera] Opened but cannot read frame." << std::endl;
        release();
        return false;
    }

    std::cout << "[Camera] OK. Frame=" << tmp.cols << "x" << tmp.rows << std::endl;
    return true;
}

bool Camera::read(cv::Mat& frame) {
    if (!cap_.isOpened()) return false;
    return cap_.read(frame) && !frame.empty();
}

void Camera::release() {
    if (cap_.isOpened()) cap_.release();
}

bool Camera::isOpened() const {
    return cap_.isOpened();
}

}  // namespace nn_bbox_trt8_cuda
