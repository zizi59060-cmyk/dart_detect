#pragma once

#include <cstdint>

namespace nn_bbox_trt8_cuda {

#pragma pack(push, 1)

struct McuToVisionPacket {
    uint8_t head[2];   // 'V', 'S'
    uint8_t mode;
    uint16_t crc16;
};

// 上位机发送给下位机：
// 'S''P' + target_count
// + z1 + error_x1 + error_y1
// + z2 + error_x2 + error_y2
// + crc16
//
// target_count:
//   0: 没有有效目标
//   1: 只有目标1有效，目标2字段为 0
//   2: 两个目标都有效
//
// 排序规则：
//   z1 >= z2
//   距离大的目标作为目标1，距离小的目标作为目标2
struct VisionToMcuPacket {
    uint8_t head[2];        // 'S', 'P'
    uint8_t target_count;   // 0 / 1 / 2

    float z1;               // 目标1距离，单位 m
    float error_x1;         // 目标1中心x - 图像中心x，单位 px
    float error_y1;         // 目标1中心y - 图像中心y，单位 px

    float z2;               // 目标2距离，单位 m
    float error_x2;         // 目标2中心x - 图像中心x，单位 px
    float error_y2;         // 目标2中心y - 图像中心y，单位 px

    uint16_t crc16;         // CRC16-CCITT-FALSE
};

#pragma pack(pop)

static_assert(sizeof(McuToVisionPacket) == 5, "McuToVisionPacket must be 5 bytes");
static_assert(sizeof(VisionToMcuPacket) == 29, "VisionToMcuPacket must be 29 bytes");

}  // namespace nn_bbox_trt8_cuda