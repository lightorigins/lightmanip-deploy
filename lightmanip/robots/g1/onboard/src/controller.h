// The two learned controllers of the G1 and its kinematics. The same whole-body controller in Python is in
// ../../whole_body.py.
#pragma once

#include <Eigen/Geometry>
#include <array>
#include <deque>
#include <functional>
#include <memory>
#include <onnxruntime_cxx_api.h>
#include <optional>
#include <string>
#include <vector>

namespace g1 {
constexpr double kTick = 0.02; // seconds between two control steps
enum Hand { kLeft, kRight, kBoth };

using Joints = std::array<double, 29>; // in Unitree motor order
using Pose = Eigen::Isometry3d;
using Palms = std::array<Pose, 2>; // left, right

struct Sensors {
    Joints q{}, dq{};
    Eigen::Quaterniond imu{1, 0, 0, 0}; // of the pelvis
    Eigen::Vector3d gyro{0, 0, 0};      // body rates
};

// The pelvis in the world frame of the odometry. Its tilt comes from the IMU.
struct Pelvis {
    Eigen::Vector3d position{0, 0, 0};
    double yaw = 0;
};

struct Command {
    Joints q{}, kp{}, kd{};
};

double heading(const Eigen::Matrix3d &rotation);
Eigen::Matrix3d turn(double yaw);
Eigen::Matrix3d without_heading(const Eigen::Matrix3d &rotation);

// Links and gains from g1.json.
class Robot {
  public:
    explicit Robot(const std::string &json);
    std::vector<Pose> links(const Pose &pelvis, const Joints &q) const;
    Palms palms(const Sensors &s, const Pelvis &pelvis) const;
    // The ankles relative to the pelvis, in a frame with the heading of the pelvis.
    std::array<Eigen::Vector3d, 2> ankles(const Sensors &s) const;
    size_t link(const std::string &name) const;

    Joints kp, kd, scale;
    double ankle_height;

  private:
    struct Link {
        std::string name;
        int parent, joint;
        Pose offset;
        Eigen::Vector3d axis;
    };
    std::vector<Link> links_;
    std::array<size_t, 2> wrists_, ankles_;
    std::array<Eigen::Vector3d, 2> palm_;
};

// Palm poses over time. The last pose holds.
struct Path {
    std::vector<double> times;
    std::vector<Palms> poses;
    Palms at(double time) const;
};

class Model {
  public:
    explicit Model(const std::string &path);
    std::vector<Ort::Value> run(const std::vector<const char *> &inputs, const std::vector<Ort::Value> &values,
                                const std::vector<const char *> &outputs);
    Joints numbers(const char *key) const; // from the model's metadata

  private:
    Ort::Session session_;
};

// Hand targets in, joint targets out.
class WholeBody {
  public:
    WholeBody(const Robot &robot, const std::string &model);
    // Before the first step, with the measured palms. The only way out of a trip.
    void reset(const Palms &palms);
    // target gives the palms that many seconds from now. active lets the pelvis move to reach them.
    // With one hand in use the other keeps its place relative to the pelvis.
    Command step(const Sensors &s, const Pelvis &pelvis, const std::function<Palms(double)> &target, bool active,
                 Hand hand);
    void trip() { tripped_ = true; }          // stops following the hands until the next reset
    const Palms &aim() const { return aim_; } // the present targets
    bool tripped() const { return tripped_; } // it stopped following the hands, the robot stands still

  private:
    std::vector<float> target_input(const Sensors &s, const Pelvis &pelvis, const std::vector<Palms> &plan,
                                    Hand hand);
    const Robot &robot_;
    Model model_;
    std::array<double, 89> state_{};
    std::array<float, 29> action_{};
    std::deque<std::array<float, 93>> frames_;
    std::deque<Palms> past_;
    std::optional<std::array<Eigen::Vector3d, 2>> last_ankles_;
    std::optional<Pose> carried_;
    Palms aim_;
    Hand hand_ = kBoth;
    bool active_ = false, tripped_ = false;
};

// Walks with the sticks and needs no odometry. Unitree's model, see ../../model/SOURCE.md.
class Walking {
  public:
    explicit Walking(const std::string &model);
    void reset();
    Command step(const Sensors &s, const std::array<double, 3> &sticks); // forward, left, turn, -1 to 1
    const Joints &stand() const { return stand_; }

  private:
    Model model_;
    Joints kp_, kd_, scale_, stand_;
    std::array<float, 29> action_{};
    long tick_ = 0;
};
} // namespace g1
