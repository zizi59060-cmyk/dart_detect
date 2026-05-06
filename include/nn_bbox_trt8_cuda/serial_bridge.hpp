#pragma once

#include <string>
#include <cstdint>

#include "nn_bbox_trt8_cuda/protocol.hpp"

namespace nn_bbox_trt8_cuda {

class SerialBridge {
public:
    SerialBridge() = default;
    ~SerialBridge();

    bool openPort(const std::string& device, int baudrate);
    void closePort();

    bool isOpened() const;

    bool sendTargets(
        uint8_t target_count,
        float z1,
        float error_x1,
        float error_y1,
        float z2,
        float error_x2,
        float error_y2
    );

private:
    int fd_ = -1;
};

}  // namespace nn_bbox_trt8_cuda