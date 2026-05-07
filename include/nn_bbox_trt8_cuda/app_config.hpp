#pragma once

#include <string>
#include <opencv2/core.hpp>

namespace nn_bbox_trt8_cuda {

struct CameraConfig {
    int device_id = 0;
    int width = 1280;
    int height = 720;
    int fps = 30;
    bool use_v4l2 = true;
    int auto_exposure = 1;
    int exposure = 1;
};

struct CameraIntrinsicConfig {
    cv::Mat camera_matrix;
    cv::Mat dist_coeffs;
};

struct SerialConfig {
    std::string device = "/dev/ttyUSB0";
    int baudrate = 115200;
    int send_every_n_frames = 10;
    int reconnect_interval_ms = 1000;
};

struct DetectorConfig {
    // 检测后端开关：
    //   "tensorrt" / "nn" / "neural_network" 使用 TensorRT 神经网络
    //   "traditional_cv" / "cv" / "traditional" 使用传统视觉
    std::string backend = "tensorrt";

    std::string engine_path = "/home/h/dart_detect/best.engine";
    int input_width = 640;
    int input_height = 640;

    // decoded6: [N, 6]
    // yolo_5_ch: [1, 5, N]
    std::string output_layout = "yolo_5_ch";

    // cxcywh or xyxy
    std::string bbox_format = "cxcywh";

    bool coords_normalized = false;

    float conf_threshold = 0.35f;
    float nms_threshold = 0.45f;
    int max_detections = 8400;
    int target_class_id = -1;
};

struct TraditionalCvConfig {
    // 参考 WUST-RM/wust_dart_vision 的 light_detector：
    // diff = G - max(R, B), 然后二值化
    int d_threshold = 15;
    float one_one_diff = 0.7f;
    float min_area = 10.0f;

    // 可选抗噪参数；0 或 1 表示不启用
    int blur_size = 0;
    int morph_size = 0;

    int max_detections = 20;
    bool show_mask = false;
};

struct PoseConfig {
    std::string method = "intrinsic_bbox";

    float target_width_m = 0.170f;
    float target_height_m = 0.170f;

    float k_distance = 340.0f;
    float min_bbox_size_px = 2.0f;
    float max_distance_m = 80.0f;

    // 只有 z 满足 min_z < z < max_z 才发送给下位机
    float min_z = 0.5f;
    float max_z = 50.0f;
};

struct DirectionConfig {
    std::string method = "pixel_center";

    float deadzone_x_px = 8.0f;
    float deadzone_y_px = 8.0f;

    float deadzone_x_m = 0.02f;
    float deadzone_y_m = 0.02f;
};

struct DebugConfig {
    bool show_image = true;
    bool draw_result = true;
    bool print_log = true;
};

struct AppConfig {
    CameraConfig camera;
    CameraIntrinsicConfig camera_intrinsic;
    SerialConfig serial;
    DetectorConfig detector;
    TraditionalCvConfig traditional_cv;
    PoseConfig pose;
    DirectionConfig direction;
    DebugConfig debug;

    bool load(const std::string& path);
};

}  // namespace nn_bbox_trt8_cuda