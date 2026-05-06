#pragma once

#include <cstddef>
#include <cstdint>

namespace nn_bbox_trt8_cuda {

// CRC-16/CCITT-FALSE: poly 0x1021, init 0xFFFF.
// Both MCU and vision side must use exactly the same implementation.
uint16_t crc16_ccitt_false(const uint8_t* data, std::size_t len);

}  // namespace nn_bbox_trt8_cuda
