// The joints of the AS2 with its PiPER arm, its kinematics, and where its body is according to its legs.
#pragma once

#include <Eigen/Geometry>
#include <array>
#include <string>
#include <vector>

namespace as2 {
constexpr size_t kLegs = 12, kJoints = 18;

// The legs front left, front right, rear left, rear right with hip, thigh and calf, then the arm from its base.
using Joints = std::array<double, kJoints>;
using Pose = Eigen::Isometry3d;

struct Sensors {
    double time = -1e9; // of this computer, in seconds
    Eigen::Quaterniond imu{1, 0, 0, 0};
    Eigen::Vector3d gyro{0, 0, 0}, accel{0, 0, 9.81}; // in the frame of the body
    Joints q{}, dq{};
    std::array<double, kLegs> torque{};
    Pose body = Pose::Identity(); // in the world, from the odometry
};

struct Command {
    Joints q{}, kp{}, kd{};
    bool arm = false; // whether the arm gets commands
};

double heading(const Eigen::Matrix3d &rotation);
Eigen::Matrix3d turn(double yaw);

class Robot {
  public:
    explicit Robot(const std::string &json);
    Pose hand(const Joints &q) const; // the link that the controller moves, in the frame of the body

    struct Foot {
        Eigen::Vector3d position;      // of the center of its ball, in the frame of the body
        Eigen::Matrix3d moves, turns;  // its speed and its turning rate for 1 rad/s in the hip, the thigh and the calf
    };
    std::array<Foot, 4> feet(const Joints &q) const;

    double foot_radius;

  private:
    struct Link {
        int parent, joint;
        Pose offset;
        Eigen::Vector3d axis;
    };
    std::vector<Pose> links(const Joints &q) const;
    std::vector<Link> links_;
    std::array<size_t, 4> feet_;
    size_t hand_;
};

// The body's place in the world, from the IMU, the leg joints and the feet that carry it. The floor is level. It loses
// about 4 cm for every meter that the robot walks.
class Odometry {
  public:
    explicit Odometry(const Robot &robot) : robot_(robot) {}
    // From now on the world stays where it is. Until then it moves along with the robot: its origin is on the floor
    // below the body and X points ahead. The robot has to stand on all four feet.
    void start() { running_ = true; }
    void stop() { running_ = false; }
    // Call this for every state of the robot. Fills in the body and takes the offset out of the gyro.
    void update(Sensors &s);

  private:
    using State = Eigen::Matrix<double, 18, 1>; // the body's position and speed, then the four feet
    void reset(const std::array<Robot::Foot, 4> &feet, const Eigen::Matrix3d &rotation);
    void filter(const Sensors &s, const std::array<Robot::Foot, 4> &feet, const Eigen::Matrix3d &rotation, double dt);
    void find_gyro_offset(const Sensors &s, double dt);

    const Robot &robot_;
    bool running_ = false;
    double time_ = -1e9, yaw_ = 0; // yaw_: of the world, as the IMU sees it
    Eigen::Quaterniond imu_{1, 0, 0, 0};
    Eigen::Vector3d offset_{0, 0, 0};
    int samples_ = 0;
    State x_ = State::Zero();
    Eigen::Matrix<double, 18, 18> p_ = Eigen::Matrix<double, 18, 18>::Zero();
    std::array<bool, 4> carries_{};
};
} // namespace as2
