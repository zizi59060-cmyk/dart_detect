#include "nn_bbox_trt8_cuda/app_config.hpp"

#include <opencv2/core.hpp>
#include <iostream>
#include <vector>

namespace nn_bbox_trt8_cuda {

static std::string readString(const cv::FileNode& node, const std::string& key, const std::string& def) {
    if (node.empty() || node[key].empty()) return def;
    return static_cast<std::string>(node[key]);
}

static int readInt(const cv::FileNode& node, const std::string& key, int def) {
    if (node.empty() || node[key].empty()) return def;
    return static_cast<int>(node[key]);
}

static float readFloat(const cv::FileNode& node, const std::string& key, float def) {
    if (node.empty() || node[key].empty()) return def;
    return static_cast<float>(node[key]);
}

static cv::Mat readDoubleMat1xN(const cv::FileNode& node, const std::string& key, int expected_count) {
    cv::Mat out;

    if (node.empty() || node[key].empty()) {
        return out;
    }

    std::vector<double> vals;
    cv::FileNode seq = node[key];

    if (seq.type() != cv::FileNode::SEQ) {
        return out;
    }

    for (auto it = seq.begin(); it != seq.end(); ++it) {
        vals.push_back(static_cast<double>(*it));
    }

    if (expected_count > 0 && static_cast<int>(vals.size()) != expected_count) {
        std::cerr << "[Config] " << key << " size mismatch, expected "
                  << expected_count << ", got " << vals.size() << std::endl;
        return out;
    }

    out = cv::Mat(1, static_cast<int>(vals.size()), CV_64F);

    for (int i = 0; i < static_cast<int>(vals.size()); ++i) {
        out.at<double>(0, i) = vals[i];
    }

    return out;
}

static cv::Mat readCameraMatrix(const cv::FileNode& node, const std::string& key) {
    cv::Mat flat = readDoubleMat1xN(node, key, 9);

    if (flat.empty()) {
        return cv::Mat();
    }

    cv::Mat K(3, 3, CV_64F);

    for (int i = 0; i < 9; ++i) {
        K.at<double>(i / 3, i % 3) = flat.at<double>(0, i);
    }

    return K;
}

bool AppConfig::load(const std::string& path) {
    cv::FileStorage fs(path, cv::FileStorage::READ);

    if (!fs.isOpened()) {
        std::cerr << "[Config] Failed to open: " << path << std::endl;
        return false;
    }

    auto c = fs["camera"];
    camera.device_id = readInt(c, "device_id", camera.device_id);
    camera.width = readInt(c, "width", camera.width);
    camera.height = readInt(c, "height", camera.height);
    camera.fps = readInt(c, "fps", camera.fps);
    camera.use_v4l2 = readInt(c, "use_v4l2", camera.use_v4l2 ? 1 : 0) != 0;
    camera.auto_exposure = readInt(c, "auto_exposure", camera.auto_exposure);
    camera.exposure = readInt(c, "exposure", camera.exposure);

    auto ci = fs["camera_intrinsic"];
    camera_intrinsic.camera_matrix = readCameraMatrix(ci, "camera_matrix");
    camera_intrinsic.dist_coeffs = readDoubleMat1xN(ci, "dist_coeffs", 5);

    if (camera_intrinsic.camera_matrix.empty()) {
        std::cerr << "[Config] Warning: camera_intrinsic.camera_matrix is empty." << std::endl;
    }

    if (camera_intrinsic.dist_coeffs.empty()) {
        std::cerr << "[Config] Warning: camera_intrinsic.dist_coeffs is empty. Use zero distortion." << std::endl;
        camera_intrinsic.dist_coeffs = cv::Mat::zeros(1, 5, CV_64F);
    }

    auto s = fs["serial"];
    serial.device = readString(s, "device", serial.device);
    serial.baudrate = readInt(s, "baudrate", serial.baudrate);
    serial.send_every_n_frames = readInt(s, "send_every_n_frames", serial.send_every_n_frames);
    serial.reconnect_interval_ms = readInt(s, "reconnect_interval_ms", serial.reconnect_interval_ms);

    auto d = fs["detector"];
    detector.backend = readString(d, "backend", detector.backend);
    detector.engine_path = readString(d, "engine_path", detector.engine_path);
    detector.input_width = readInt(d, "input_width", detector.input_width);
    detector.input_height = readInt(d, "input_height", detector.input_height);
    detector.output_layout = readString(d, "output_layout", detector.output_layout);
    detector.bbox_format = readString(d, "bbox_format", detector.bbox_format);
    detector.coords_normalized = readInt(d, "coords_normalized", detector.coords_normalized ? 1 : 0) != 0;
    detector.conf_threshold = readFloat(d, "conf_threshold", detector.conf_threshold);
    detector.nms_threshold = readFloat(d, "nms_threshold", detector.nms_threshold);
    detector.max_detections = readInt(d, "max_detections", detector.max_detections);
    detector.target_class_id = readInt(d, "target_class_id", detector.target_class_id);

    auto cvd = fs["traditional_cv"];
    traditional_cv.d_threshold = readInt(cvd, "d_threshold", traditional_cv.d_threshold);
    traditional_cv.one_one_diff = readFloat(cvd, "one_one_diff", traditional_cv.one_one_diff);
    traditional_cv.min_area = readFloat(cvd, "min_area", traditional_cv.min_area);
    traditional_cv.blur_size = readInt(cvd, "blur_size", traditional_cv.blur_size);
    traditional_cv.morph_size = readInt(cvd, "morph_size", traditional_cv.morph_size);
    traditional_cv.max_detections = readInt(cvd, "max_detections", traditional_cv.max_detections);
    traditional_cv.show_mask = readInt(cvd, "show_mask", traditional_cv.show_mask ? 1 : 0) != 0;

    auto p = fs["pose"];
    pose.method = readString(p, "method", pose.method);
    pose.target_width_m = readFloat(p, "target_width_m", pose.target_width_m);
    pose.target_height_m = readFloat(p, "target_height_m", pose.target_height_m);
    pose.k_distance = readFloat(p, "k_distance", pose.k_distance);
    pose.min_bbox_size_px = readFloat(p, "min_bbox_size_px", pose.min_bbox_size_px);
    pose.max_distance_m = readFloat(p, "max_distance_m", pose.max_distance_m);
    pose.min_z = readFloat(p, "min_z", pose.min_z);
    pose.max_z = readFloat(p, "max_z", pose.max_z);

    auto dir = fs["direction"];
    direction.method = readString(dir, "method", direction.method);
    direction.deadzone_x_px = readFloat(dir, "deadzone_x_px", direction.deadzone_x_px);
    direction.deadzone_y_px = readFloat(dir, "deadzone_y_px", direction.deadzone_y_px);
    direction.deadzone_x_m = readFloat(dir, "deadzone_x_m", direction.deadzone_x_m);
    direction.deadzone_y_m = readFloat(dir, "deadzone_y_m", direction.deadzone_y_m);

    auto dbg = fs["debug"];
    debug.show_image = readInt(dbg, "show_image", debug.show_image ? 1 : 0) != 0;
    debug.draw_result = readInt(dbg, "draw_result", debug.draw_result ? 1 : 0) != 0;
    debug.print_log = readInt(dbg, "print_log", debug.print_log ? 1 : 0) != 0;

    std::cout << "[Config] Loaded: " << path << std::endl;

    std::cout << "[Config] detector.backend=" << detector.backend
              << ", detector.output_layout=" << detector.output_layout
              << ", pose.method=" << pose.method
              << ", direction.method=" << direction.method
              << ", z_filter=(" << pose.min_z << ", " << pose.max_z << ")"
              << std::endl;

    std::cout << "[Config] traditional_cv: d_threshold=" << traditional_cv.d_threshold
              << ", one_one_diff=" << traditional_cv.one_one_diff
              << ", min_area=" << traditional_cv.min_area
              << ", blur_size=" << traditional_cv.blur_size
              << ", morph_size=" << traditional_cv.morph_size
              << ", max_detections=" << traditional_cv.max_detections
              << ", show_mask=" << traditional_cv.show_mask
              << std::endl;

    return true;
}

}  // namespace nn_bbox_trt8_cuda