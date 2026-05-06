#include "nn_bbox_trt8_cuda/trt8_yolo_detector.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>

namespace nn_bbox_trt8_cuda {

static std::size_t volume(const nvinfer1::Dims& d) {
    std::size_t v = 1;

    for (int i = 0; i < d.nbDims; ++i) {
        int x = d.d[i];

        if (x < 0) {
            x = 1;
        }

        v *= static_cast<std::size_t>(x);
    }

    return v;
}

static std::string dimsToString(const nvinfer1::Dims& d) {
    std::string s = "[";

    for (int i = 0; i < d.nbDims; ++i) {
        s += std::to_string(d.d[i]);

        if (i + 1 < d.nbDims) {
            s += "x";
        }
    }

    s += "]";
    return s;
}

void TrtLogger::log(Severity severity, const char* msg) noexcept {
    if (severity <= Severity::kWARNING) {
        std::cerr << "[TensorRT] " << msg << std::endl;
    }
}

Trt8YoloDetector::Trt8YoloDetector(const DetectorConfig& cfg)
    : cfg_(cfg) {}

Trt8YoloDetector::~Trt8YoloDetector() {
    input_buffer_.release();
    output_buffer_.release();

    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }

    if (context_) {
        context_->destroy();
        context_ = nullptr;
    }

    if (engine_) {
        engine_->destroy();
        engine_ = nullptr;
    }

    if (runtime_) {
        runtime_->destroy();
        runtime_ = nullptr;
    }
}

bool Trt8YoloDetector::init() {
    if (!loadEngine()) {
        return false;
    }

    if (!allocateBuffers()) {
        return false;
    }

    if (cudaStreamCreate(&stream_) != cudaSuccess) {
        std::cerr << "[TRT] Failed to create CUDA stream." << std::endl;
        return false;
    }

    std::cout << "[TRT] Detector initialized." << std::endl;
    return true;
}

bool Trt8YoloDetector::loadEngine() {
    std::ifstream file(cfg_.engine_path, std::ios::binary);

    if (!file.good()) {
        std::cerr << "[TRT] Cannot open engine: " << cfg_.engine_path << std::endl;
        return false;
    }

    file.seekg(0, std::ifstream::end);
    std::size_t size = static_cast<std::size_t>(file.tellg());
    file.seekg(0, std::ifstream::beg);

    if (size == 0) {
        std::cerr << "[TRT] Engine file is empty: " << cfg_.engine_path << std::endl;
        return false;
    }

    std::vector<char> engine_data(size);
    file.read(engine_data.data(), size);

    if (!file) {
        std::cerr << "[TRT] Failed to read engine file: " << cfg_.engine_path << std::endl;
        return false;
    }

    runtime_ = nvinfer1::createInferRuntime(logger_);

    if (!runtime_) {
        std::cerr << "[TRT] createInferRuntime failed." << std::endl;
        return false;
    }

    engine_ = runtime_->deserializeCudaEngine(engine_data.data(), size, nullptr);

    if (!engine_) {
        std::cerr << "[TRT] deserializeCudaEngine failed." << std::endl;
        return false;
    }

    context_ = engine_->createExecutionContext();

    if (!context_) {
        std::cerr << "[TRT] createExecutionContext failed." << std::endl;
        return false;
    }

    const int nb = engine_->getNbBindings();
    bindings_.assign(nb, nullptr);

    for (int i = 0; i < nb; ++i) {
        const char* name = engine_->getBindingName(i);
        const bool is_input = engine_->bindingIsInput(i);
        auto dims = engine_->getBindingDimensions(i);

        std::cout << "[TRT] Binding " << i
                  << " name=" << (name ? name : "?")
                  << " is_input=" << is_input
                  << " dims=" << dimsToString(dims)
                  << std::endl;

        if (is_input) {
            input_index_ = i;
        } else {
            output_index_ = i;
        }
    }

    if (input_index_ < 0 || output_index_ < 0) {
        std::cerr << "[TRT] Need at least one input and one output binding." << std::endl;
        return false;
    }

    input_dims_ = engine_->getBindingDimensions(input_index_);

    if (input_dims_.nbDims == 4 && input_dims_.d[0] == -1) {
        nvinfer1::Dims4 dyn_dims(1, 3, cfg_.input_height, cfg_.input_width);

        if (!context_->setBindingDimensions(input_index_, dyn_dims)) {
            std::cerr << "[TRT] setBindingDimensions failed." << std::endl;
            return false;
        }

        input_dims_ = dyn_dims;
    } else if (input_dims_.nbDims == 4) {
        if (input_dims_.d[2] != cfg_.input_height || input_dims_.d[3] != cfg_.input_width) {
            std::cerr << "[TRT] Warning: config input "
                      << cfg_.input_width << "x" << cfg_.input_height
                      << " differs from engine dims "
                      << dimsToString(input_dims_) << std::endl;
        }
    } else {
        std::cerr << "[TRT] Unsupported input dims: " << dimsToString(input_dims_) << std::endl;
        return false;
    }

    output_dims_ = context_->getBindingDimensions(output_index_);

    if (output_dims_.nbDims <= 0) {
        output_dims_ = engine_->getBindingDimensions(output_index_);
    }

    std::cout << "[TRT] Final input dims: " << dimsToString(input_dims_) << std::endl;
    std::cout << "[TRT] Final output dims: " << dimsToString(output_dims_) << std::endl;

    return true;
}

bool Trt8YoloDetector::allocateBuffers() {
    const std::size_t input_count =
        1ull * 3ull * static_cast<std::size_t>(cfg_.input_height) *
        static_cast<std::size_t>(cfg_.input_width);

    input_buffer_.bytes = input_count * sizeof(float);

    if (cudaMalloc(&input_buffer_.ptr, input_buffer_.bytes) != cudaSuccess) {
        std::cerr << "[TRT] cudaMalloc input failed." << std::endl;
        return false;
    }

    output_count_ = volume(output_dims_);

    /*
     * 对动态输出做兜底。
     * yolo_5_ch 一般是 [1,5,8400]。
     * decoded6 一般是 [N,6]。
     */
    if (cfg_.output_layout == "yolo_5_ch") {
        const std::size_t expect = static_cast<std::size_t>(cfg_.max_detections) * 5ull;

        if (output_count_ < expect) {
            output_count_ = expect;
        }
    } else if (cfg_.output_layout == "decoded6") {
        const std::size_t expect = static_cast<std::size_t>(cfg_.max_detections) * 6ull;

        if (output_count_ < expect) {
            output_count_ = expect;
        }
    }

    if (output_count_ < 5) {
        std::cerr << "[TRT] Invalid output_count=" << output_count_ << std::endl;
        return false;
    }

    output_buffer_.bytes = output_count_ * sizeof(float);

    if (cudaMalloc(&output_buffer_.ptr, output_buffer_.bytes) != cudaSuccess) {
        std::cerr << "[TRT] cudaMalloc output failed." << std::endl;
        return false;
    }

    bindings_[input_index_] = input_buffer_.ptr;
    bindings_[output_index_] = output_buffer_.ptr;

    std::cout << "[TRT] input bytes=" << input_buffer_.bytes
              << ", output bytes=" << output_buffer_.bytes
              << ", output_count=" << output_count_
              << std::endl;

    return true;
}

bool Trt8YoloDetector::inferRaw(
    const cv::Mat& frame,
    std::vector<float>& output,
    LetterboxInfo& lb
) {
    if (frame.empty()) {
        return false;
    }

    bool ok = preprocessBgrLetterboxCuda(
        frame,
        static_cast<float*>(input_buffer_.ptr),
        cfg_.input_width,
        cfg_.input_height,
        lb,
        stream_
    );

    if (!ok) {
        return false;
    }

    bool enq_ok = context_->enqueueV2(
        bindings_.data(),
        stream_,
        nullptr
    );

    if (!enq_ok) {
        std::cerr << "[TRT] enqueueV2 failed." << std::endl;
        return false;
    }

    output.resize(output_count_);

    cudaError_t err = cudaMemcpyAsync(
        output.data(),
        output_buffer_.ptr,
        output_buffer_.bytes,
        cudaMemcpyDeviceToHost,
        stream_
    );

    if (err != cudaSuccess) {
        std::cerr << "[TRT] cudaMemcpyAsync output failed: "
                  << cudaGetErrorString(err) << std::endl;
        return false;
    }

    err = cudaStreamSynchronize(stream_);

    if (err != cudaSuccess) {
        std::cerr << "[TRT] cudaStreamSynchronize failed: "
                  << cudaGetErrorString(err) << std::endl;
        return false;
    }

    return true;
}

float Trt8YoloDetector::restoreX(float x, const LetterboxInfo& lb) const {
    return (x - lb.pad_x) / lb.scale;
}

float Trt8YoloDetector::restoreY(float y, const LetterboxInfo& lb) const {
    return (y - lb.pad_y) / lb.scale;
}

std::vector<Detection> Trt8YoloDetector::parseOutputAll(
    const std::vector<float>& output,
    const LetterboxInfo& lb,
    int image_w,
    int image_h
) const {
    if (cfg_.output_layout == "yolo_5_ch") {
        return parseYolo5ChAll(output, lb, image_w, image_h);
    }

    if (cfg_.output_layout == "decoded6") {
        return parseDecoded6All(output, lb, image_w, image_h);
    }

    std::cerr << "[TRT] Unsupported output_layout: " << cfg_.output_layout << std::endl;
    return {};
}

std::vector<Detection> Trt8YoloDetector::parseYolo5ChAll(
    const std::vector<float>& output,
    const LetterboxInfo& lb,
    int image_w,
    int image_h
) const {
    const int channels = 5;

    int n = static_cast<int>(output.size() / channels);
    n = std::min(n, cfg_.max_detections);

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;

    boxes.reserve(n);
    scores.reserve(n);

    /*
     * yolo_5_ch 默认认为输出为 [1,5,N]，即 channel-major：
     * output[0*N + i] = cx / x1
     * output[1*N + i] = cy / y1
     * output[2*N + i] = w  / x2
     * output[3*N + i] = h  / y2
     * output[4*N + i] = conf
     */
    for (int i = 0; i < n; ++i) {
        float a = output[0 * n + i];
        float b = output[1 * n + i];
        float c = output[2 * n + i];
        float d = output[3 * n + i];
        float score = output[4 * n + i];

        if (!std::isfinite(score) || score < cfg_.conf_threshold) {
            continue;
        }

        if (cfg_.coords_normalized) {
            a *= cfg_.input_width;
            c *= cfg_.input_width;
            b *= cfg_.input_height;
            d *= cfg_.input_height;
        }

        float x1 = 0.0f;
        float y1 = 0.0f;
        float x2 = 0.0f;
        float y2 = 0.0f;

        if (cfg_.bbox_format == "cxcywh") {
            const float cx = a;
            const float cy = b;
            const float w = c;
            const float h = d;

            x1 = cx - w * 0.5f;
            y1 = cy - h * 0.5f;
            x2 = cx + w * 0.5f;
            y2 = cy + h * 0.5f;
        } else if (cfg_.bbox_format == "xyxy") {
            x1 = a;
            y1 = b;
            x2 = c;
            y2 = d;
        } else {
            std::cerr << "[TRT] Unsupported bbox_format: " << cfg_.bbox_format << std::endl;
            return {};
        }

        x1 = restoreX(x1, lb);
        x2 = restoreX(x2, lb);
        y1 = restoreY(y1, lb);
        y2 = restoreY(y2, lb);

        x1 = std::clamp(x1, 0.0f, static_cast<float>(image_w - 1));
        y1 = std::clamp(y1, 0.0f, static_cast<float>(image_h - 1));
        x2 = std::clamp(x2, 0.0f, static_cast<float>(image_w - 1));
        y2 = std::clamp(y2, 0.0f, static_cast<float>(image_h - 1));

        const float bw = x2 - x1;
        const float bh = y2 - y1;

        if (bw <= 1.0f || bh <= 1.0f) {
            continue;
        }

        boxes.emplace_back(
            static_cast<int>(std::round(x1)),
            static_cast<int>(std::round(y1)),
            static_cast<int>(std::round(bw)),
            static_cast<int>(std::round(bh))
        );

        scores.emplace_back(score);
    }

    std::vector<Detection> detections;

    if (boxes.empty()) {
        return detections;
    }

    std::vector<int> keep;
    cv::dnn::NMSBoxes(
        boxes,
        scores,
        cfg_.conf_threshold,
        cfg_.nms_threshold,
        keep
    );

    detections.reserve(keep.size());

    for (int idx : keep) {
        const auto& r = boxes[idx];

        Detection det;
        det.valid = true;
        det.class_id = 0;
        det.score = scores[idx];
        det.bbox = cv::Rect2f(
            static_cast<float>(r.x),
            static_cast<float>(r.y),
            static_cast<float>(r.width),
            static_cast<float>(r.height)
        );
        det.center_x = det.bbox.x + det.bbox.width * 0.5f;
        det.center_y = det.bbox.y + det.bbox.height * 0.5f;

        detections.push_back(det);
    }

    std::sort(
        detections.begin(),
        detections.end(),
        [](const Detection& a, const Detection& b) {
            return a.score > b.score;
        }
    );

    return detections;
}

std::vector<Detection> Trt8YoloDetector::parseDecoded6All(
    const std::vector<float>& output,
    const LetterboxInfo& lb,
    int image_w,
    int image_h
) const {
    const int stride = 6;

    int rows = static_cast<int>(output.size() / stride);
    rows = std::min(rows, cfg_.max_detections);

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> class_ids;

    boxes.reserve(rows);
    scores.reserve(rows);
    class_ids.reserve(rows);

    for (int i = 0; i < rows; ++i) {
        const float* p = output.data() + i * stride;

        float a = p[0];
        float b = p[1];
        float c = p[2];
        float d = p[3];
        float score = p[4];
        int cls = static_cast<int>(std::round(p[5]));

        if (!std::isfinite(score) || score < cfg_.conf_threshold) {
            continue;
        }

        if (cfg_.target_class_id >= 0 && cls != cfg_.target_class_id) {
            continue;
        }

        if (cfg_.coords_normalized) {
            a *= cfg_.input_width;
            c *= cfg_.input_width;
            b *= cfg_.input_height;
            d *= cfg_.input_height;
        }

        float x1 = 0.0f;
        float y1 = 0.0f;
        float x2 = 0.0f;
        float y2 = 0.0f;

        if (cfg_.bbox_format == "cxcywh") {
            const float cx = a;
            const float cy = b;
            const float w = c;
            const float h = d;

            x1 = cx - w * 0.5f;
            y1 = cy - h * 0.5f;
            x2 = cx + w * 0.5f;
            y2 = cy + h * 0.5f;
        } else if (cfg_.bbox_format == "xyxy") {
            x1 = a;
            y1 = b;
            x2 = c;
            y2 = d;
        } else {
            std::cerr << "[TRT] Unsupported bbox_format: " << cfg_.bbox_format << std::endl;
            return {};
        }

        x1 = restoreX(x1, lb);
        x2 = restoreX(x2, lb);
        y1 = restoreY(y1, lb);
        y2 = restoreY(y2, lb);

        x1 = std::clamp(x1, 0.0f, static_cast<float>(image_w - 1));
        y1 = std::clamp(y1, 0.0f, static_cast<float>(image_h - 1));
        x2 = std::clamp(x2, 0.0f, static_cast<float>(image_w - 1));
        y2 = std::clamp(y2, 0.0f, static_cast<float>(image_h - 1));

        const float bw = x2 - x1;
        const float bh = y2 - y1;

        if (bw <= 1.0f || bh <= 1.0f) {
            continue;
        }

        boxes.emplace_back(
            static_cast<int>(std::round(x1)),
            static_cast<int>(std::round(y1)),
            static_cast<int>(std::round(bw)),
            static_cast<int>(std::round(bh))
        );

        scores.emplace_back(score);
        class_ids.emplace_back(cls);
    }

    std::vector<Detection> detections;

    if (boxes.empty()) {
        return detections;
    }

    std::vector<int> keep;
    cv::dnn::NMSBoxes(
        boxes,
        scores,
        cfg_.conf_threshold,
        cfg_.nms_threshold,
        keep
    );

    detections.reserve(keep.size());

    for (int idx : keep) {
        const auto& r = boxes[idx];

        Detection det;
        det.valid = true;
        det.class_id = class_ids[idx];
        det.score = scores[idx];
        det.bbox = cv::Rect2f(
            static_cast<float>(r.x),
            static_cast<float>(r.y),
            static_cast<float>(r.width),
            static_cast<float>(r.height)
        );
        det.center_x = det.bbox.x + det.bbox.width * 0.5f;
        det.center_y = det.bbox.y + det.bbox.height * 0.5f;

        detections.push_back(det);
    }

    std::sort(
        detections.begin(),
        detections.end(),
        [](const Detection& a, const Detection& b) {
            return a.score > b.score;
        }
    );

    return detections;
}

std::vector<Detection> Trt8YoloDetector::detectAll(const cv::Mat& frame) {
    std::vector<float> output;
    LetterboxInfo lb;

    if (!inferRaw(frame, output, lb)) {
        return {};
    }

    return parseOutputAll(output, lb, frame.cols, frame.rows);
}

Detection Trt8YoloDetector::detect(const cv::Mat& frame) {
    std::vector<Detection> detections = detectAll(frame);

    if (detections.empty()) {
        return Detection{};
    }

    return detections.front();
}

}  // namespace nn_bbox_trt8_cuda