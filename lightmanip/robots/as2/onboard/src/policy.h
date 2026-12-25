// The learned whole-body controller: the path of the hand in, targets for all joints out, 50 times a second. The same
// in Python, for the simulation, is in ../../controller.py.
#pragma once

#include "body.h"

#include <deque>
#include <functional>

namespace as2 {
constexpr double kTick = 0.02; // seconds between two control steps

class Policy {
  public:
    using Infer = std::function<std::vector<float>(const std::vector<float> &)>;
    // json is the path of as2.json, which has the gains. infer runs the model.
    Policy(const std::string &json, Infer infer);
    void reset();
    // target gives the hand's pose in the world that many seconds from now.
    Command step(const Sensors &s, const Pose &hand, const std::function<Pose(double)> &target);
    // Tells the policy what the joints got if that was not its own command.
    void followed(const Command &command);

    Joints stand, scale, kp, kd;

  private:
    Infer infer_;
    Joints action_{};
    std::deque<std::vector<double>> frames_;
    Pose anchor_ = Pose::Identity();
    double time_ = 0, anchored_ = 0;
};
} // namespace as2
