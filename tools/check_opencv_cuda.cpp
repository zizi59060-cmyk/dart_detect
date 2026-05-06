#include <opencv2/opencv.hpp>
#include <opencv2/core/cuda.hpp>
#include <iostream>

int main() {
    std::cout << "OpenCV version: " << CV_VERSION << std::endl;
    std::cout << "CUDA device count from OpenCV: " << cv::cuda::getCudaEnabledDeviceCount() << std::endl;

    std::string info = cv::getBuildInformation();

    auto has = [&](const std::string& key) {
        return info.find(key) != std::string::npos;
    };

    std::cout << "---- OpenCV CUDA related lines ----" << std::endl;
    std::size_t pos = 0;
    while ((pos = info.find("CUDA", pos)) != std::string::npos) {
        std::size_t line_start = info.rfind('\n', pos);
        std::size_t line_end = info.find('\n', pos);
        if (line_start == std::string::npos) line_start = 0;
        if (line_end == std::string::npos) line_end = info.size();
        std::cout << info.substr(line_start + 1, line_end - line_start - 1) << std::endl;
        pos = line_end;
    }

    if (cv::cuda::getCudaEnabledDeviceCount() <= 0) {
        std::cerr << "ERROR: OpenCV CUDA device count <= 0. Your OpenCV may not be built with CUDA." << std::endl;
        return 2;
    }

    cv::cuda::GpuMat g(10, 10, CV_8UC3);
    g.setTo(cv::Scalar(1, 2, 3));
    std::cout << "OpenCV CUDA basic GpuMat test: OK" << std::endl;
    return 0;
}
