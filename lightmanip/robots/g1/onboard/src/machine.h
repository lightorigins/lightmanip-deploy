// The modes of the robot and the way from one to the next. No I/O, see main.cpp for that.
//
//   damping --L2+Up--> stand --R1+X--> walk --L2 (2 s) + Down--> hands
//      ^                                ^-------- R1+X -----------|
//      '--- L2+B, from every mode
#pragma once

#include "controller.h"
#include "odometry.h"

#include <cstdint>
#include <string>

namespace g1 {
enum class Mode : int32_t { kDamping, kStand, kWalk, kHands };

// Unitree's remote. Call update for every state of the robot, consume once in a control step.
class Remote {
  public:
    struct Input {
        bool damp = false, stand = false, walk = false, hands = false, pause = false;
        std::array<double, 3> sticks{}; // forward, left, turn
    };
    bool update(const std::array<uint8_t, 40> &packet, double time); // false for sticks out of range
    Input consume();
    static bool stop(const std::array<uint8_t, 40> &packet) { return (keys(packet) & (kL2 | kB)) == (kL2 | kB); }
    static bool quit(const std::array<uint8_t, 40> &packet) { return keys(packet) & kA; }

  private:
    enum Key : uint16_t { kR1 = 1, kL1 = 2, kR2 = 16, kL2 = 32, kA = 256, kB = 512, kX = 1024, kUp = 4096, kDown = 16384 };
    static uint16_t keys(const std::array<uint8_t, 40> &packet) { return uint16_t(packet[2] | packet[3] << 8); }
    uint16_t keys_ = 0;
    double held_l2_ = 0;
    Input input_;
};

// What the client asks for. The client repeats its latest request.
struct Request {
    uint32_t entry = 0; // of the hands mode it is meant for
    Hand hand = kBoth;
    bool active = false;
    Path path; // empty if it was invalid
    std::array<float, 2> grip{NAN, NAN}; // closedness, NaN to leave a gripper alone
    double received = -1e9;
};

class Machine {
  public:
    Machine(const Robot &robot, const Odometry &odometry, const std::string &walking, const std::string &whole_body);
    // One control step. Throws when the robot must stop.
    Command step(const Sensors &s, const Remote::Input &remote, const Request &request, double time);

    Mode mode() const { return mode_; }
    // The requests of the client count while this number stays the same.
    uint32_t entry() const { return entry_; }
    bool accepted() const { return accepted_; } // whether the last step used the request
    // Why the hands mode takes no requests: 1 without odometry, 2 after it stopped itself, 3 while it starts, else 0.
    int problem() const {
        return mode_ != Mode::kHands ? 0 : lost_ ? 1 : whole_body_.tripped() ? 2 : phase_ < blend_ ? 3 : 0;
    }
    const Pelvis &pelvis() const { return pelvis_; }
    const Palms &palms() const { return palms_; } // measured
    const Palms &aim() const { return whole_body_.aim(); }
    double floor() const { return floor_; } // its height in the world frame

  private:
    void enter(Mode mode, double blend, const Sensors &s);
    void enter_hands(const Sensors &s, double time);
    void pause(double time);
    void locate(const Sensors &s, double time);
    void place_feet(const Sensors &s);

    const Robot &robot_;
    const Odometry &odometry_;
    Walking walking_;
    WholeBody whole_body_;

    Mode mode_ = Mode::kDamping;
    Command last_, from_;
    int phase_ = 0, blend_ = 1; // ticks

    uint32_t entry_ = 0;
    Path path_;
    Hand hand_ = kBoth;
    bool active_ = false, accepted_ = false;
    double heard_ = -1e9; // the last request that counted

    Pelvis pelvis_, offset_;                // offset_ moves the odometry's frame after a loss
    std::array<Eigen::Vector3d, 2> feet_{}; // in the world, to stand on while the odometry is lost
    int support_ = 0, healthy_ = 0;
    double imu_heading_ = 0, floor_ = 0;
    bool lost_ = false;
    Palms palms_{Pose::Identity(), Pose::Identity()};
};
} // namespace g1
