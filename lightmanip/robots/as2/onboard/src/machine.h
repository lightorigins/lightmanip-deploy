// The modes of the robot and the way from one to the next. No I/O, see main.cpp for that.
//
//   damping --L2+Up--> stand --R1+X--> reach --> hands
//      ^                 |  ^-------- L2+Down -----|
//      |<---- lie <------'  L2+Down
//      '--- L2+B, from every mode
#pragma once

#include "policy.h"

#include <cstdint>
#include <string>

namespace as2 {
enum class Mode : int32_t { kDamping, kLie, kStand, kReach, kHands };

// Unitree's remote. Call update for every state of the robot, consume once in a control step.
class Remote {
  public:
    struct Input {
        bool damp = false, up = false, reach = false, down = false, pause = false;
        std::array<double, 3> sticks{}; // forward, left, turn
    };
    bool update(const std::array<uint8_t, 40> &packet); // false for sticks out of range
    Input consume();
    static bool stop(const std::array<uint8_t, 40> &packet) { return (keys(packet) & (kL2 | kB)) == (kL2 | kB); }

  private:
    enum Key : uint16_t { kR1 = 1, kL1 = 2, kR2 = 16, kL2 = 32, kB = 512, kX = 1024, kUp = 4096, kDown = 16384 };
    static uint16_t keys(const std::array<uint8_t, 40> &packet) { return uint16_t(packet[2] | packet[3] << 8); }
    uint16_t keys_ = 0;
    Input input_;
};

// Hand poses over time. The last one holds.
struct Path {
    std::vector<double> times;
    std::vector<Pose> poses;
    Pose at(double time) const;
};

// What the client asks for. The client repeats its latest request.
struct Request {
    uint32_t entry = 0; // of the hands mode it is meant for
    bool active = false;
    Path path;           // empty if it was invalid
    double grip = NAN;   // closedness, NaN to leave the gripper alone
    double received = -1e9;
};

class Machine {
  public:
    Machine(const Robot &robot, Policy policy) : robot_(robot), policy_(std::move(policy)) {}
    // One control step.
    Command step(const Sensors &s, const Remote::Input &remote, const Request &request, double time);
    void stop(const std::string &reason, const Joints &arm); // the legs go limp, the arm holds this pose
    void lie_down(double time); // and then damping

    Mode mode() const { return mode_; }
    // The requests of the client count while this number stays the same.
    uint32_t entry() const { return entry_; }
    bool accepted() const { return accepted_; } // whether the last step used the request
    bool starting() const { return starting_; } // the hands mode does not take requests yet
    const Pose &hand() const { return hand_; }  // measured
    const Pose &aim() const { return aim_; }
    const Pose &body() const { return body_; }

  private:
    void go(Mode mode, const Joints &goal, double legs, double arm, double time);
    Command glide(double time) const;
    Command follow(const Sensors &s, const Remote::Input &remote, const Request &request, double time);
    void pause(double time, const Pose &pose, const std::string &reason);
    void drive(const std::array<double, 3> &sticks, double time);
    bool arrived(double time) const { return time >= begun_ + std::max(legs_, arm_); }

    const Robot &robot_;
    Policy policy_;

    Mode mode_ = Mode::kDamping;
    Command last_;
    Joints from_{}, goal_{}; // of a move of the joints
    double begun_ = 0, legs_ = 0, arm_ = 0;
    int tilted_ = 0, astray_ = 0; // ticks

    uint32_t entry_ = 0;
    Path path_;
    bool active_ = false, accepted_ = false, starting_ = false, driven_ = false;
    double heard_ = -1e9; // the last request that counted
    Pose hand_ = Pose::Identity(), aim_ = Pose::Identity(), body_ = Pose::Identity();
};

double now(); // seconds, on the clock of Python's time.monotonic
} // namespace as2
