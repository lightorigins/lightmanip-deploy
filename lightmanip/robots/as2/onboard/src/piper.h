// The PiPER arm and its gripper on the CAN bus, 1 Mbit/s: what the messages mean. No I/O, see main.cpp for that.
// For the firmware S-V1.8-8 and later. The messages are those of AgileX's pyAgxArm.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <string>

namespace as2 {
struct Message {
    uint32_t id = 0;
    std::array<uint8_t, 8> data{};
};

// What the motor drives make of the gains that they are sent, see ../config/piper.conf.example.
struct Drives {
    explicit Drives(const std::string &config);
    std::array<double, 6> stiffness{}, damping{};
};

class Piper {
  public:
    explicit Piper(const Drives &drives) : drives_(drives) {}

    // What to send
    static Message ask_firmware();
    static Message enable();
    static Message mode();                                                  // before the targets, every time
    Message target(size_t joint, double q, double kp, double kd) const; // in rad, N m/rad and N m s/rad
    static Message grip(double closedness);

    // What comes back
    void read(const Message &message, double time);
    bool fresh(double time) const; // whether all joints are up to date
    std::array<double, 6> q{}, dq{};
    double closedness(double time) const; // 0 is open, 1 is closed, NaN without a working gripper
    std::string firmware() const;         // empty until it has come

  private:
    Drives drives_;
    std::array<double, 6> q_time_{}, dq_time_{};
    double width_ = 0, width_time_ = -1e9;
    bool fault_ = false;
    std::string text_;
};
} // namespace as2
