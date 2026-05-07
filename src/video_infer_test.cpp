#include "nn_bbox_trt8_cuda/app_config.hpp"
#include "nn_bbox_trt8_cuda/trt8_yolo_detector.hpp"
#include "nn_bbox_trt8_cuda/pose_estimator.hpp"
#include "nn_bbox_trt8_cuda/protocol.hpp"
#include "nn_bbox_trt8_cuda/crc16.hpp"

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace nn_bbox_trt8_cuda;

static void printUsage(const char* prog) {
    std::cout << "\nUsage:\n"
              << "  " << prog << " <config.yaml> <video_path>\n\n"
              << "Example:\n"
              << "  " << prog << " config/vision.yaml /home/h/test_target.mp4\n"
              << std::endl;
}

static float calcErrorX(
    const Detection& det,
    int image_w
) {
    return det.center_x - image_w * 0.5f;
}

static float calcErrorY(
    const Detection& det,
    int image_h
) {
    return det.center_y - image_h * 0.5f;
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

static VisionToMcuPacket makePacket(
    uint8_t target_count,
    float z1,
    float error_x1,
    float error_y1,
    float z2,
    float error_x2,
    float error_y2
) {
    if (target_count > 2) {
        target_count = 2;
    }

    VisionToMcuPacket packet{};
    packet.head[0] = 'S';
    packet.head[1] = 'P';

    packet.target_count = target_count;

    packet.z1 = z1;
    packet.error_x1 = error_x1;
    packet.error_y1 = error_y1;

    packet.z2 = z2;
    packet.error_x2 = error_x2;
    packet.error_y2 = error_y2;

    packet.crc16 = crc16_ccitt_false(
        reinterpret_cast<const uint8_t*>(&packet),
        sizeof(VisionToMcuPacket) - sizeof(packet.crc16)
    );

    return packet;
}

static std::string packetToHexString(const VisionToMcuPacket& packet) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&packet);

    std::ostringstream oss;
    oss << std::hex << std::uppercase << std::setfill('0');

    for (size_t i = 0; i < sizeof(VisionToMcuPacket); ++i) {
        oss << std::setw(2) << static_cast<int>(p[i]);

        if (i + 1 < sizeof(VisionToMcuPacket)) {
            oss << " ";
        }
    }

    return oss.str();
}

static void drawRawDetections(
    cv::Mat& frame,
    const std::vector<Detection>& detections
) {
    for (const auto& det : detections) {
        if (!det.valid) {
            continue;
        }

        cv::rectangle(
            frame,
            det.bbox,
            cv::Scalar(0, 180, 255),
            1
        );

        cv::circle(
            frame,
            cv::Point(
                static_cast<int>(det.center_x),
                static_cast<int>(det.center_y)
            ),
            3,
            cv::Scalar(0, 180, 255),
            -1
        );

        char text[128];
        std::snprintf(
            text,
            sizeof(text),
            "raw score=%.2f cls=%d",
            det.score,
            det.class_id
        );

        cv::putText(
            frame,
            text,
            cv::Point(
                static_cast<int>(det.bbox.x),
                std::max(15, static_cast<int>(det.bbox.y) - 5)
            ),
            cv::FONT_HERSHEY_SIMPLEX,
            0.45,
            cv::Scalar(0, 180, 255),
            1
        );
    }
}

static void drawSendTargets(
    cv::Mat& frame,
    const std::vector<TargetForSend>& targets
) {
    for (size_t i = 0; i < targets.size(); ++i) {
        const auto& t = targets[i];

        cv::Scalar color = (i == 0)
            ? cv::Scalar(0, 255, 255)
            : cv::Scalar(255, 0, 255);

        cv::rectangle(frame, t.det.bbox, color, 2);

        cv::circle(
            frame,
            cv::Point(
                static_cast<int>(t.det.center_x),
                static_cast<int>(t.det.center_y)
            ),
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
    if (argc < 3) {
        printUsage(argv[0]);
        return 1;
    }

    const std::string config_path = argv[1];
    const std::string video_path = argv[2];

    AppConfig cfg;

    if (!cfg.load(config_path)) {
        std::cerr << "[VideoInferTest] Failed to load config: "
                  << config_path << std::endl;
        return 1;
    }

    std::cout << "[VideoInferTest] Config: " << config_path << std::endl;
    std::cout << "[VideoInferTest] Video : " << video_path << std::endl;
    std::cout << "[VideoInferTest] Backend: tensorrt" << std::endl;
    std::cout << "[VideoInferTest] Engine : " << cfg.detector.engine_path << std::endl;
    std::cout << "[VideoInferTest] input_width=" << cfg.detector.input_width
              << " input_height=" << cfg.detector.input_height
              << " output_layout=" << cfg.detector.output_layout
              << " bbox_format=" << cfg.detector.bbox_format
              << " coords_normalized=" << cfg.detector.coords_normalized
              << " conf_threshold=" << cfg.detector.conf_threshold
              << " nms_threshold=" << cfg.detector.nms_threshold
              << " max_detections=" << cfg.detector.max_detections
              << " target_class_id=" << cfg.detector.target_class_id
              << std::endl;

    std::cout << "[VideoInferTest] Packet size: "
              << sizeof(VisionToMcuPacket)
              << " bytes"
              << std::endl;

    cv::VideoCapture cap(video_path);

    if (!cap.isOpened()) {
        std::cerr << "[VideoInferTest] Failed to open video: "
                  << video_path << std::endl;
        return 2;
    }

    const int video_w = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int video_h = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    const double video_fps = cap.get(cv::CAP_PROP_FPS);
    const int total_frames = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));

    std::cout << "[VideoInferTest] Video opened OK." << std::endl;
    std::cout << "[VideoInferTest] size=" << video_w << "x" << video_h
              << " fps=" << video_fps
              << " total_frames=" << total_frames
              << std::endl;

    Trt8YoloDetector detector(cfg.detector);

    if (!detector.init()) {
        std::cerr << "[VideoInferTest] TensorRT detector init failed." << std::endl;
        return 3;
    }

    PoseEstimator pose_estimator(
        cfg.pose,
        cfg.camera_intrinsic
    );

    if (cfg.debug.show_image) {
        cv::namedWindow("video_infer_test", cv::WINDOW_NORMAL);
    }

    int frame_id = 0;
    int frame_has_target_count = 0;

    double total_infer_ms = 0.0;
    double max_infer_ms = 0.0;
    double min_infer_ms = 1e9;

    auto t_start = std::chrono::steady_clock::now();

    while (true) {
        cv::Mat frame;

        if (!cap.read(frame) || frame.empty()) {
            std::cout << "[VideoInferTest] End of video." << std::endl;
            break;
        }

        auto t0 = std::chrono::steady_clock::now();

        std::vector<Detection> detections = detector.detectAll(frame);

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

        if (target_count > 0) {
            frame_has_target_count++;
        }

        VisionToMcuPacket packet = makePacket(
            target_count,
            z1,
            error_x1,
            error_y1,
            z2,
            error_x2,
            error_y2
        );

        auto t1 = std::chrono::steady_clock::now();
        double infer_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        total_infer_ms += infer_ms;
        max_infer_ms = std::max(max_infer_ms, infer_ms);
        min_infer_ms = std::min(min_infer_ms, infer_ms);

        if (frame_id % 10 == 0) {
            std::cout << "[Frame " << frame_id << "] "
                      << "backend=tensorrt"
                      << " raw_det=" << detections.size()
                      << " send_count=" << static_cast<int>(target_count)
                      << " z1=" << z1
                      << " ex1=" << error_x1
                      << " ey1=" << error_y1
                      << " z2=" << z2
                      << " ex2=" << error_x2
                      << " ey2=" << error_y2
                      << " crc16=0x"
                      << std::hex << std::uppercase << std::setw(4) << std::setfill('0')
                      << packet.crc16
                      << std::dec << std::setfill(' ')
                      << " infer_ms=" << infer_ms
                      << std::endl;

            std::cout << "[PacketHex] "
                      << packetToHexString(packet)
                      << std::endl;
        }

        if (cfg.debug.draw_result || cfg.debug.show_image) {
            drawRawDetections(frame, detections);
            drawSendTargets(frame, send_targets);

            char packet_text[512];
            std::snprintf(
                packet_text,
                sizeof(packet_text),
                "backend=tensorrt | count=%d | z1=%.2f ex1=%.1f ey1=%.1f | z2=%.2f ex2=%.1f ey2=%.1f | crc=0x%04X",
                static_cast<int>(target_count),
                z1,
                error_x1,
                error_y1,
                z2,
                error_x2,
                error_y2,
                packet.crc16
            );

            cv::putText(
                frame,
                packet_text,
                cv::Point(20, frame.rows - 55),
                cv::FONT_HERSHEY_SIMPLEX,
                0.6,
                cv::Scalar(255, 255, 0),
                2
            );

            char info[256];
            std::snprintf(
                info,
                sizeof(info),
                "frame=%d/%d infer=%.2fms raw_det=%zu",
                frame_id,
                total_frames,
                infer_ms,
                detections.size()
            );

            cv::putText(
                frame,
                info,
                cv::Point(20, frame.rows - 25),
                cv::FONT_HERSHEY_SIMPLEX,
                0.7,
                cv::Scalar(255, 255, 0),
                2
            );
        }

        if (cfg.debug.show_image) {
            cv::imshow("video_infer_test", frame);

            int key = cv::waitKey(1);

            if (key == 'q' || key == 27) {
                std::cout << "[VideoInferTest] User exit." << std::endl;
                break;
            }
        }

        frame_id++;
    }

    auto t_end = std::chrono::steady_clock::now();
    double total_sec = std::chrono::duration<double>(t_end - t_start).count();

    double avg_infer_ms = frame_id > 0
        ? total_infer_ms / static_cast<double>(frame_id)
        : 0.0;

    if (frame_id == 0) {
        min_infer_ms = 0.0;
    }

    std::cout << "\n========== Video Infer TensorRT Summary ==========" << std::endl;
    std::cout << "Backend                : tensorrt" << std::endl;
    std::cout << "Engine                 : " << cfg.detector.engine_path << std::endl;
    std::cout << "Processed frames       : " << frame_id << std::endl;
    std::cout << "Frames with send target: " << frame_has_target_count << std::endl;
    std::cout << "Target frame ratio     : "
              << (frame_id > 0 ? static_cast<double>(frame_has_target_count) / frame_id : 0.0)
              << std::endl;
    std::cout << "Total time             : " << total_sec << " s" << std::endl;
    std::cout << "Average FPS            : "
              << (total_sec > 0.0 ? frame_id / total_sec : 0.0)
              << std::endl;
    std::cout << "Infer ms avg/min/max   : "
              << avg_infer_ms << " / "
              << min_infer_ms << " / "
              << max_infer_ms
              << std::endl;
    std::cout << "Packet format          : SP + target_count + z1 + error_x1 + error_y1 + z2 + error_x2 + error_y2 + crc16" << std::endl;
    std::cout << "Packet bytes           : " << sizeof(VisionToMcuPacket) << std::endl;
    std::cout << "==================================================" << std::endl;

    cap.release();
    cv::destroyAllWindows();

    return 0;
}