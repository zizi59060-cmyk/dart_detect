#include "nn_bbox_trt8_cuda/app_config.hpp"
#include "nn_bbox_trt8_cuda/camera.hpp"
#include "nn_bbox_trt8_cuda/trt8_yolo_detector.hpp"
#include "nn_bbox_trt8_cuda/traditional_cv_detector.hpp"
#include "nn_bbox_trt8_cuda/pose_estimator.hpp"
#include "nn_bbox_trt8_cuda/serial_bridge.hpp"

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <thread>
#include <vector>

using namespace nn_bbox_trt8_cuda;

static float calcErrorX(const Detection& det, int image_w) {
    return det.center_x - image_w * 0.5f;
}

static float calcErrorY(const Detection& det, int image_h) {
    return det.center_y - image_h * 0.5f;
}

static bool isTraditionalCvBackend(const std::string& backend) {
    return backend == "traditional_cv" ||
           backend == "cv" ||
           backend == "traditional";
}

static bool isNeuralBackend(const std::string& backend) {
    return backend == "tensorrt" ||
           backend == "nn" ||
           backend == "neural_network";
}

static std::vector<TargetForSend> buildSendTargets(
    const std::vector<Detection>& detections,
    PoseEstimator& pose_estimator,
    const PoseConfig& pose_cfg,
    int image_w,
    int image_h
) {
    std::vector<TargetForSend> targets;

    for (const auto& det : detections) {
        if (!det.valid) {
            continue;
        }

        PoseEstimate pose = pose_estimator.estimate(det);

        if (!pose.valid) {
            continue;
        }

        if (!(pose.z > pose_cfg.min_z && pose.z < pose_cfg.max_z)) {
            continue;
        }

        TargetForSend item;
        item.valid = true;
        item.det = det;
        item.pose = pose;
        item.error_x = calcErrorX(det, image_w);
        item.error_y = calcErrorY(det, image_h);

        targets.push_back(item);
    }

    std::sort(
        targets.begin(),
        targets.end(),
        [](const TargetForSend& a, const TargetForSend& b) {
            return a.pose.z > b.pose.z;
        }
    );

    if (targets.size() > 2) {
        targets.resize(2);
    }

    return targets;
}

static void drawSendTargets(cv::Mat& frame, const std::vector<TargetForSend>& targets) {
    for (size_t i = 0; i < targets.size(); ++i) {
        const auto& t = targets[i];

        cv::Scalar color = (i == 0)
            ? cv::Scalar(0, 255, 255)
            : cv::Scalar(255, 0, 255);

        cv::rectangle(frame, t.det.bbox, color, 2);

        cv::circle(
            frame,
            cv::Point(static_cast<int>(t.det.center_x), static_cast<int>(t.det.center_y)),
            5,
            color,
            -1
        );

        char text[256];
        std::snprintf(
            text,
            sizeof(text),
            "T%zu z=%.2f ex=%.1f ey=%.1f score=%.2f",
            i + 1,
            t.pose.z,
            t.error_x,
            t.error_y,
            t.det.score
        );

        cv::putText(
            frame,
            text,
            cv::Point(
                static_cast<int>(t.det.bbox.x),
                std::max(20, static_cast<int>(t.det.bbox.y) - 8)
            ),
            cv::FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        );
    }

    cv::line(
        frame,
        cv::Point(frame.cols / 2, 0),
        cv::Point(frame.cols / 2, frame.rows),
        cv::Scalar(0, 0, 255),
        1
    );

    cv::line(
        frame,
        cv::Point(0, frame.rows / 2),
        cv::Point(frame.cols, frame.rows / 2),
        cv::Scalar(0, 0, 255),
        1
    );
}

int main(int argc, char** argv) {
    std::string config_path = "config/vision.yaml";

    if (argc >= 2) {
        config_path = argv[1];
    }

    AppConfig cfg;

    if (!cfg.load(config_path)) {
        std::cerr << "[Main] Failed to load config: " << config_path << std::endl;
        return 1;
    }

    Camera camera(cfg.camera);

    while (!camera.open()) {
        std::cerr << "[Main] Camera open failed, retrying..." << std::endl;
        std::this_thread::sleep_for(std::chrono::milliseconds(1000));
    }

    std::unique_ptr<Trt8YoloDetector> nn_detector;
    std::unique_ptr<TraditionalCvDetector> cv_detector;

    if (isTraditionalCvBackend(cfg.detector.backend)) {
        cv_detector = std::make_unique<TraditionalCvDetector>(cfg.traditional_cv);

        if (!cv_detector->init()) {
            std::cerr << "[Main] Traditional CV detector init failed." << std::endl;
            return 2;
        }

        std::cout << "[Main] Detector backend: traditional_cv" << std::endl;
    } else if (isNeuralBackend(cfg.detector.backend)) {
        nn_detector = std::make_unique<Trt8YoloDetector>(cfg.detector);

        if (!nn_detector->init()) {
            std::cerr << "[Main] TensorRT detector init failed." << std::endl;
            return 2;
        }

        std::cout << "[Main] Detector backend: tensorrt" << std::endl;
    } else {
        std::cerr << "[Main] Unknown detector.backend: "
                  << cfg.detector.backend
                  << ". Use \"tensorrt\" or \"traditional_cv\"."
                  << std::endl;
        return 2;
    }

    PoseEstimator pose_estimator(cfg.pose, cfg.camera_intrinsic);

    SerialBridge serial;
    serial.openPort(cfg.serial.device, cfg.serial.baudrate);

    int frame_count = 0;
    int frame_id = 0;

    auto last_serial_reconnect_time =
        std::chrono::steady_clock::now() -
        std::chrono::milliseconds(cfg.serial.reconnect_interval_ms);

    if (cfg.debug.show_image) {
        cv::namedWindow("nn_bbox_trt8_cuda", cv::WINDOW_NORMAL);
    }

    std::cout << "[Main] Started." << std::endl;

    while (true) {
        cv::Mat frame;

        if (!camera.read(frame)) {
            std::cerr << "[Main] Read frame failed. Reopening camera..." << std::endl;
            camera.release();
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            camera.open();
            continue;
        }

        std::vector<Detection> detections;

        if (cv_detector) {
            detections = cv_detector->detectAll(frame);
        } else if (nn_detector) {
            detections = nn_detector->detectAll(frame);
        }

        std::vector<TargetForSend> send_targets = buildSendTargets(
            detections,
            pose_estimator,
            cfg.pose,
            frame.cols,
            frame.rows
        );

        uint8_t target_count = static_cast<uint8_t>(send_targets.size());

        float z1 = 0.0f;
        float error_x1 = 0.0f;
        float error_y1 = 0.0f;

        float z2 = 0.0f;
        float error_x2 = 0.0f;
        float error_y2 = 0.0f;

        if (send_targets.size() >= 1) {
            z1 = send_targets[0].pose.z;
            error_x1 = send_targets[0].error_x;
            error_y1 = send_targets[0].error_y;
        }

        if (send_targets.size() >= 2) {
            z2 = send_targets[1].pose.z;
            error_x2 = send_targets[1].error_x;
            error_y2 = send_targets[1].error_y;
        }

        frame_count++;

        if (frame_count >= cfg.serial.send_every_n_frames) {
            if (!serial.isOpened()) {
                auto now = std::chrono::steady_clock::now();

                auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    now - last_serial_reconnect_time
                ).count();

                if (elapsed_ms >= cfg.serial.reconnect_interval_ms) {
                    std::cout << "[Serial] Trying reconnect: "
                              << cfg.serial.device
                              << " @" << cfg.serial.baudrate
                              << std::endl;

                    serial.openPort(cfg.serial.device, cfg.serial.baudrate);
                    last_serial_reconnect_time = now;
                }
            }

            if (serial.isOpened()) {
                bool ok = serial.sendTargets(
                    target_count,
                    z1,
                    error_x1,
                    error_y1,
                    z2,
                    error_x2,
                    error_y2
                );

                if (!ok) {
                    std::cerr << "[Serial] Send failed, close and wait reconnect." << std::endl;
                    serial.closePort();
                    last_serial_reconnect_time = std::chrono::steady_clock::now();
                }
            }

            frame_count = 0;
        }

        if (cfg.debug.print_log && frame_id % 10 == 0) {
            std::cout << "[TargetSend] backend=" << cfg.detector.backend
                      << " count=" << static_cast<int>(target_count)
                      << " z1=" << z1
                      << " ex1=" << error_x1
                      << " ey1=" << error_y1
                      << " z2=" << z2
                      << " ex2=" << error_x2
                      << " ey2=" << error_y2
                      << " raw_det=" << detections.size()
                      << std::endl;
        }

        if (cfg.debug.draw_result || cfg.debug.show_image) {
            drawSendTargets(frame, send_targets);

            char text[512];
            std::snprintf(
                text,
                sizeof(text),
                "backend=%s | count=%d | z1=%.2f ex1=%.1f ey1=%.1f | z2=%.2f ex2=%.1f ey2=%.1f",
                cfg.detector.backend.c_str(),
                static_cast<int>(target_count),
                z1,
                error_x1,
                error_y1,
                z2,
                error_x2,
                error_y2
            );

            cv::putText(
                frame,
                text,
                cv::Point(20, 35),
                cv::FONT_HERSHEY_SIMPLEX,
                0.65,
                cv::Scalar(0, 255, 0),
                2
            );
        }

        if (cfg.debug.show_image) {
            cv::imshow("nn_bbox_trt8_cuda", frame);

            int key = cv::waitKey(1);

            if (key == 'q' || key == 27) {
                break;
            }
        }

        frame_id++;
    }

    if (serial.isOpened()) {
        serial.sendTargets(0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    }

    camera.release();
    serial.closePort();
    cv::destroyAllWindows();

    std::cout << "[Main] Exit." << std::endl;

    return 0;
}