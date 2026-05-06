#include "nn_bbox_trt8_cuda/serial_bridge.hpp"
#include "nn_bbox_trt8_cuda/crc16.hpp"

#include <termios.h>
#include <unistd.h>
#include <fcntl.h>
#include <cstring>
#include <iostream>

namespace nn_bbox_trt8_cuda {

static speed_t toSpeed(int baudrate) {
    switch (baudrate) {
        case 9600: return B9600;
        case 19200: return B19200;
        case 38400: return B38400;
        case 57600: return B57600;
        case 115200: return B115200;
        case 230400: return B230400;
#ifdef B460800
        case 460800: return B460800;
#endif
#ifdef B921600
        case 921600: return B921600;
#endif
        default: return B115200;
    }
}

SerialBridge::~SerialBridge() {
    closePort();
}

bool SerialBridge::openPort(const std::string& device, int baudrate) {
    closePort();

    fd_ = ::open(device.c_str(), O_RDWR | O_NOCTTY | O_SYNC);

    if (fd_ < 0) {
        std::cerr << "[Serial] Failed to open " << device << std::endl;
        return false;
    }

    termios tty{};

    if (tcgetattr(fd_, &tty) != 0) {
        std::cerr << "[Serial] tcgetattr failed." << std::endl;
        closePort();
        return false;
    }

    cfsetospeed(&tty, toSpeed(baudrate));
    cfsetispeed(&tty, toSpeed(baudrate));

    tty.c_cflag = (tty.c_cflag & ~CSIZE) | CS8;
    tty.c_iflag &= ~IGNBRK;
    tty.c_lflag = 0;
    tty.c_oflag = 0;

    tty.c_cc[VMIN] = 0;
    tty.c_cc[VTIME] = 1;

    tty.c_iflag &= ~(IXON | IXOFF | IXANY);

    tty.c_cflag |= (CLOCAL | CREAD);
    tty.c_cflag &= ~(PARENB | PARODD);
    tty.c_cflag &= ~CSTOPB;
    tty.c_cflag &= ~CRTSCTS;

    if (tcsetattr(fd_, TCSANOW, &tty) != 0) {
        std::cerr << "[Serial] tcsetattr failed." << std::endl;
        closePort();
        return false;
    }

    std::cout << "[Serial] Opened " << device << " @" << baudrate << std::endl;

    return true;
}

void SerialBridge::closePort() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

bool SerialBridge::isOpened() const {
    return fd_ >= 0;
}

bool SerialBridge::sendTargets(
    uint8_t target_count,
    float z1,
    float error_x1,
    float error_y1,
    float z2,
    float error_x2,
    float error_y2
) {
    if (!isOpened()) {
        return false;
    }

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

    ssize_t n = ::write(fd_, &packet, sizeof(packet));

    if (n != static_cast<ssize_t>(sizeof(packet))) {
        std::cerr << "[Serial] write failed, n=" << n << std::endl;
        return false;
    }

    return true;
}

}  // namespace nn_bbox_trt8_cuda