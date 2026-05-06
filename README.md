# nn_bbox_trt8_cuda

普通 C++ 项目，不使用 ROS2。

本项目实现：

- 图像读取：OpenCV `VideoCapture` / V4L2
- 神经网络推理：TensorRT 8 engine
- 预处理：OpenCV CUDA + CUDA kernel，BGR → RGB → letterbox → NCHW float32
- 模型输出：bbox-only
- 距离估计：沿用 Python 脚本逻辑 `distance = K_DISTANCE / bbox_size`
- 方向计算：沿用 Python 脚本逻辑 `l/r/c + u/d/c`
- 串口发送方式：Git 仓库式二进制结构体 + 包头 + CRC16 + `write(fd)`
- 串口发送内容：语义上等价于 Python 脚本的 `distance + dir`

## 1. 协议

```cpp
#pragma pack(push, 1)
struct VisionToMcuPacket {
    uint8_t head[2];       // 'S', 'P'
    uint8_t tracking;      // 0/1
    float distance_m;      // distance
    char dir_h;            // 'l' / 'r' / 'c'
    char dir_v;            // 'u' / 'd' / 'c'
    uint16_t crc16;
};
#pragma pack(pop)
```

总长度：11 字节。

等价信息：

```text
distance=1.23m, dir=lc
```

但不是字符串发送，而是二进制包发送。

## 2. 环境检查

```bash
cd nn_bbox_trt8_cuda
./scripts/check_env.sh
```

重点看：

```text
OpenCV CUDA device count
TensorRT compile version
TensorRT runtime create/destroy
nvidia-smi
trtexec --version
```

如果 `OpenCV CUDA device count <= 0`，说明你当前 OpenCV 没有 CUDA，必须重新编译 OpenCV CUDA 版本。

## 3. 依赖

Ubuntu 20.04 常见依赖：

```bash
sudo apt update
sudo apt install -y build-essential cmake pkg-config libopencv-dev
```

但注意：Ubuntu apt 的 `libopencv-dev` 通常是 CPU-only。  
你要使用 OpenCV CUDA，需要自己编译 OpenCV，或者确认你已有 CUDA 版 OpenCV。

TensorRT 8 需要包含：

```text
NvInfer.h
libnvinfer.so
libnvinfer_plugin.so
trtexec
```

## 4. 编译

```bash
./scripts/build.sh
```

如果 TensorRT 不在系统默认路径：

```bash
mkdir -p build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DTENSORRT_ROOT=/path/to/TensorRT-8.x.x.x
make -j$(nproc)
```

## 5. 配置

修改：

```bash
config/vision.yaml
```

最重要：

```yaml
detector:
  engine_path: "/home/user/model/best.engine"
  input_width: 640
  input_height: 640
  output_layout: "decoded6"
  bbox_format: "cxcywh"
  coords_normalized: 0
```

当前 detector 假设 TensorRT 输出为 decoded bbox：

```text
[cx, cy, w, h, score, class_id]
```

或者：

```text
[x1, y1, x2, y2, score, class_id]
```

如果你的 engine 输出是 `xyxy`：

```yaml
bbox_format: "xyxy"
```

如果坐标是 0~1 归一化：

```yaml
coords_normalized: 1
```

## 6. 运行

```bash
./scripts/run.sh
```

或者：

```bash
./build/nn_bbox_trt8_cuda config/vision.yaml
```

## 7. 串口权限

```bash
sudo usermod -aG dialout $USER
```

重新登录后生效。

临时调试：

```bash
sudo chmod 666 /dev/ttyUSB0
```

## 8. 下位机解析参考

```c
#pragma pack(push, 1)
typedef struct {
    uint8_t head[2];
    uint8_t tracking;
    float distance_m;
    char dir_h;
    char dir_v;
    uint16_t crc16;
} VisionToMcuPacket;
#pragma pack(pop)
```

收到后：

```c
if (pkt.head[0] == 'S' && pkt.head[1] == 'P' && crc_ok) {
    if (pkt.tracking) {
        // pkt.distance_m
        // pkt.dir_h + pkt.dir_v
    } else {
        // target lost
    }
}
```

## 9. 注意事项

### 9.1 bbox-only 不是真 PnP

你的模型只有 bbox，因此当前不是严格 PnP。  
这里实现的是和 Python 脚本一致的距离估计：

```cpp
distance = k_distance / bbox_size;
```

如果后续你训练关键点模型，才可以替换为真正 `solvePnP`。

### 9.2 engine 输出格式必须确认

本项目默认 engine 已经把 YOLO head decode 成 N 行 6 列。  
如果你的 engine 输出是 YOLO raw head，例如 `[1, 84, 8400]`，则需要额外写 YOLO raw decode。当前项目没有内置 raw head decode。

### 9.3 OpenCV CUDA 必须真的可用

只安装 `libopencv-dev` 不一定有 CUDA。  
以 `./scripts/check_env.sh` 的结果为准。

## 10. 推荐调试顺序

1. `./scripts/check_env.sh`
2. `trtexec --loadEngine=xxx.engine`
3. 修改 `config/vision.yaml`
4. `./scripts/build.sh`
5. `./scripts/run.sh`
6. 用串口助手或下位机确认收到 11 字节包
7. 调整 `k_distance` 和方向死区
