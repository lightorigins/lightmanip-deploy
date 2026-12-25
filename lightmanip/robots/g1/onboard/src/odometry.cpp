#include "odometry.h"

#include <arpa/inet.h>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>

namespace g1 {
namespace {
constexpr double kMaxAge = 0.15;             // seconds without a new pose
constexpr double kMaxMove = 0.1, kMaxTurn = 0.1; // meters and rad between two poses, more is a new world frame

#pragma pack(push, 1)
struct Packet {
    char magic[4];
    uint32_t padding;
    double received; // on this computer's CLOCK_MONOTONIC
    int64_t stamp;   // of the sensor, in ns
    double position[3], rotation[4]; // x, y, z, w
};
#pragma pack(pop)
} // namespace

double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int listen_udp(int port) {
    const int fd = socket(AF_INET, SOCK_DGRAM, 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(uint16_t(port));
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    const timeval timeout{0, 100000};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout);
    if (bind(fd, reinterpret_cast<sockaddr *>(&address), sizeof address) != 0)
        throw std::runtime_error("UDP port " + std::to_string(port) + " is in use");
    return fd;
}

Odometry::Odometry(const Robot &robot, const std::string &config, int port) : robot_(robot) {
    std::ifstream file(config);
    if (!file)
        throw std::runtime_error("Cannot open " + config);
    std::string found;
    for (std::string line, key; std::getline(file, line);) {
        std::istringstream words(line.substr(0, line.find('#')));
        if (!(words >> key))
            continue;
        found += key + " ";
        Eigen::Vector3d v;
        if (key == "link") {
            words >> line;
            link_ = robot.link(line);
        } else if (key == "xyz") {
            words >> v[0] >> v[1] >> v[2];
            mount_.translation() = v;
        } else if (key == "rpy_deg") {
            words >> v[0] >> v[1] >> v[2];
            v *= M_PI / 180;
            mount_.linear() = (Eigen::AngleAxisd(v[2], Eigen::Vector3d::UnitZ()) *
                               Eigen::AngleAxisd(v[1], Eigen::Vector3d::UnitY()) *
                               Eigen::AngleAxisd(v[0], Eigen::Vector3d::UnitX()))
                                  .toRotationMatrix();
        } else if (key == "steps") {
            words >> max_speed_ >> bleed_;
        } else
            throw std::runtime_error(config + ": unknown setting " + key);
        if (std::string more; !words || words >> more)
            throw std::runtime_error(config + ": cannot read " + key);
    }
    for (const char *key : {"link ", "xyz ", "rpy_deg ", "steps "})
        if (found.find(key) == std::string::npos)
            throw std::runtime_error(config + ": no " + key);
    socket_ = listen_udp(port);
    thread_ = std::thread([this] { receive(); });
}

Odometry::~Odometry() {
    stop_ = true;
    thread_.join();
    close(socket_);
}

void Odometry::receive() {
    while (!stop_) {
        Packet p;
        if (recv(socket_, &p, sizeof p, 0) != sizeof p || std::memcmp(p.magic, "ODM1", 4) != 0)
            continue;
        const Eigen::Vector3d position(p.position);
        const Eigen::Quaterniond rotation(p.rotation); // Eigen stores x, y, z, w
        const double time = now();
        if (!position.allFinite() || !(std::abs(rotation.norm() - 1) < 0.01) || !(p.received <= time) ||
            time - p.received > kMaxAge)
            continue;
        std::lock_guard<std::mutex> lock(mutex_);
        if (p.received <= received_ || p.stamp == stamp_)
            continue;
        const Eigen::Quaterniond current = rotation.normalized();
        // Compare successive sensor frames, even when the sensor's forward axis is vertical.
        if (p.stamp < stamp_ || p.received - received_ > kMaxAge || (position - raw_position_).norm() > kMaxMove ||
            current.angularDistance(rotation_) > kMaxTurn) {
            rejoin_ = time + kMaxAge; // so that the robot notices, it then keeps its own world frame
            step_.setZero(), step_yaw_ = 0;
        } else {
            // Vertical twist of the small world-frame increment. q and -q give the same wrapped turn.
            const Eigen::Quaterniond delta = current * rotation_.conjugate();
            absorb_steps(p.stamp, position, std::remainder(2 * std::atan2(delta.z(), delta.w()), 2 * M_PI));
        }
        stamp_ = p.stamp, raw_position_ = position;
        rotation_ = current;
        received_ = p.received;
    }
}

// A pose that jumps between two samples would jerk the hands. A step faster than the pelvis can move is
// taken out of the output and let back in slowly.
void Odometry::absorb_steps(int64_t stamp, const Eigen::Vector3d &position, double delta_yaw) {
    const double dt = double(stamp - stamp_) * 1e-9;
    if (dt > 0 && dt < 0.015) {
        const Eigen::Vector3d moved = position - raw_position_;
        if (moved.norm() / dt > max_speed_) {
            step_ += moved;
            step_yaw_ = std::remainder(step_yaw_ + delta_yaw, 2 * M_PI);
        } else {
            step_ *= std::max(0., 1 - bleed_ * dt / std::max(step_.norm(), 1e-9));
            step_yaw_ *= std::max(0., 1 - 0.0175 * dt / std::max(std::abs(step_yaw_), 1e-9));
        }
    }
}

std::string Odometry::read(const Sensors &s, Pelvis &pelvis) const {
    Eigen::Vector3d position;
    Eigen::Matrix3d rotation;
    double age;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (now() < rejoin_)
            return "the pose jumped";
        age = now() - received_;
        position = raw_position_ - step_;
        rotation = turn(-step_yaw_) * rotation_.toRotationMatrix();
    }
    if (age > kMaxAge)
        return "no pose for " + (age < 1e6 ? std::to_string(int(age * 1000)) + " ms" : std::string("any time yet"));
    const Pose mounted = robot_.links(Pose::Identity(), s.q)[link_]; // the link in the pelvis frame
    const Eigen::Matrix3d by_odometry = rotation * mount_.linear().transpose();
    const Eigen::Matrix3d by_imu = s.imu.toRotationMatrix() * mounted.linear();
    // The turn about the vertical that brings the IMU closest to the odometry, also for a body bent by 90 degrees.
    const Eigen::Matrix3d between = by_odometry * by_imu.transpose();
    const double y = between(1, 0) - between(0, 1), x = between(0, 0) + between(1, 1);
    if (!(std::hypot(x, y) > 1e-8)) // Opposite verticals leave no numerically reliable yaw.
        return "no unique heading alignment";
    const double yaw = std::atan2(y, x);
    const Eigen::Matrix3d link = turn(yaw) * by_imu;
    const Eigen::Matrix3d base = link * mounted.linear().transpose();
    pelvis.position = position - link * mount_.translation() - base * mounted.translation();
    pelvis.yaw = heading(base);
    return "";
}
} // namespace g1
