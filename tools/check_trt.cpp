#include <NvInfer.h>
#include <cuda_runtime.h>
#include <iostream>

class Logger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << msg << std::endl;
        }
    }
};

int main() {
    std::cout << "TensorRT compile version: "
              << NV_TENSORRT_MAJOR << "."
              << NV_TENSORRT_MINOR << "."
              << NV_TENSORRT_PATCH << std::endl;

    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        std::cerr << "cudaGetDeviceCount failed: " << cudaGetErrorString(err) << std::endl;
        return 2;
    }

    std::cout << "CUDA runtime device count: " << count << std::endl;

    Logger logger;
    nvinfer1::IRuntime* runtime = nvinfer1::createInferRuntime(logger);
    if (!runtime) {
        std::cerr << "createInferRuntime failed." << std::endl;
        return 3;
    }
    runtime->destroy();

    std::cout << "TensorRT runtime create/destroy: OK" << std::endl;
    return 0;
}
