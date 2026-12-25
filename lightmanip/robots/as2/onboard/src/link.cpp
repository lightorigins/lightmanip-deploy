#include "link.h"

#include <arpa/inet.h>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>

namespace as2 {
namespace {
using Rows = Eigen::Matrix<double, 3, 4, Eigen::RowMajor>;
constexpr int kMaxPoses = 256;

#pragma pack(push, 1)
struct Status {
    char magic[4];
    int32_t mode;
    uint32_t entry;
    int32_t problem; // 1 while the hands mode starts, else 0
    float grip;
    double time, base[4], hand[12], aim[12]; // x, y, floor and yaw. Poses are the rows of [R | p].
};
struct Header {
    char magic[4];
    uint32_t entry;
    int32_t hand, active, count, padding;
    float grip;
};
struct Point {
    double time, hand[12];
};
#pragma pack(pop)

int listen() {
    const int fd = socket(AF_INET, SOCK_DGRAM, 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(uint16_t(kPort));
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    const timeval timeout{0, 100000};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout);
    if (bind(fd, reinterpret_cast<sockaddr *>(&address), sizeof address) != 0)
        throw std::runtime_error("UDP port " + std::to_string(kPort) + " is in use");
    return fd;
}
} // namespace

Link::Link() : socket_(listen()), thread_([this] { receive(); }) {}

Link::~Link() {
    stop_ = true;
    thread_.join();
    close(socket_);
}

Request Link::request() {
    std::lock_guard<std::mutex> lock(mutex_);
    return request_;
}

void Link::send(const Machine &machine, double time, double closedness) {
    Status status{};
    std::memcpy(status.magic, "A2S1", 4);
    status.mode = int32_t(machine.mode());
    status.entry = machine.entry();
    status.problem = machine.starting();
    status.grip = float(closedness);
    status.time = time;
    const Eigen::Vector3d body = machine.body().translation();
    const double base[]{body.x(), body.y(), 0, heading(machine.body().linear())};
    std::copy(std::begin(base), std::end(base), status.base);
    Eigen::Map<Rows>(status.hand) = machine.hand().affine();
    Eigen::Map<Rows>(status.aim) = machine.aim().affine();
    std::lock_guard<std::mutex> lock(mutex_);
    if (address_.sin_port)
        sendto(socket_, &status, sizeof status, 0, reinterpret_cast<sockaddr *>(&address_), sizeof address_);
}

void Link::receive() {
    std::vector<char> data(sizeof(Header) + kMaxPoses * sizeof(Point));
    while (!stop_) {
        sockaddr_in from{};
        socklen_t length = sizeof from;
        const ssize_t size = recvfrom(socket_, data.data(), data.size(), 0, reinterpret_cast<sockaddr *>(&from), &length);
        Header header;
        if (size < ssize_t(sizeof header))
            continue;
        std::memcpy(&header, data.data(), sizeof header);
        if (std::memcmp(header.magic, "A2C1", 4) != 0 || header.count < 0 || header.count > kMaxPoses ||
            size != ssize_t(sizeof header + size_t(header.count) * sizeof(Point)))
            continue;
        Request request{header.entry, bool(header.active), {}, header.grip, now()};
        bool valid = header.count > 0;
        for (int i = 0; i < header.count; ++i) {
            Point point;
            std::memcpy(&point, data.data() + sizeof header + size_t(i) * sizeof point, sizeof point);
            valid &= std::isfinite(point.time) && (!i || point.time > request.path.times.back());
            Pose pose = Pose::Identity();
            pose.affine() = Eigen::Map<Rows>(point.hand);
            const Eigen::Matrix3d r = pose.linear();
            valid &= pose.matrix().allFinite() && (r.transpose() * r).isIdentity(1e-3) && r.determinant() > 0;
            request.path.times.push_back(point.time);
            request.path.poses.push_back(pose);
        }
        if (!valid)
            request.path = {};
        std::lock_guard<std::mutex> lock(mutex_);
        address_ = from;
        request_ = std::move(request);
    }
}
} // namespace as2
