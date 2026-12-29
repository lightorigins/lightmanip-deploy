// Where the pelvis is, from DLIO. odometry_bridge.py sends its ROS 2 topic here over UDP.
#pragma once

#include "controller.h"

#include <atomic>
#include <mutex>
#include <string>
#include <thread>

namespace g1 {
double now(); // seconds on CLOCK_MONOTONIC, the clock of time.monotonic() in Python

int listen_udp(int port); // on 127.0.0.1

class Odometry {
  public:
    // config says where the sensor sits on the robot, see config/dlio.conf.
    Odometry(const Robot &robot, const std::string &config, int port = 19870);
    ~Odometry();
    // Fills in the pelvis. Returns what is wrong, or nothing. The odometry gives position and heading.
    // The tilt comes from the robot's IMU.
    std::string read(const Sensors &s, Pelvis &pelvis) const;

  private:
    void receive();
    void absorb_steps(int64_t stamp, const Eigen::Vector3d &position, double delta_yaw);

    const Robot &robot_;
    size_t link_ = 0;
    Pose mount_ = Pose::Identity(); // the sensor in the link
    double max_speed_ = 2, bleed_ = 0.25;
    int socket_;
    std::atomic<bool> stop_{false};
    std::thread thread_;

    mutable std::mutex mutex_;
    double received_ = -1e9, rejoin_ = -1e9;
    int64_t stamp_ = 0;
    Eigen::Vector3d raw_position_{0, 0, 0}, step_{0, 0, 0};
    double step_yaw_ = 0;
    Eigen::Quaterniond rotation_{1, 0, 0, 0};
};
} // namespace g1
