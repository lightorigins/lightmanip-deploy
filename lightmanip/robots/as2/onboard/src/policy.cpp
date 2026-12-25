#include "policy.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace as2 {
namespace {
constexpr int kAhead = 8;           // targets that the policy sees, every 0.05 s from 0.05 s on
constexpr double kAnchor = 0.5;     // seconds for which it gets them relative to the same measured hand
constexpr size_t kHistory = 50;     // ticks that it remembers
constexpr std::array<size_t, 6> kTerms{0, 18, 36, 54, 57, 60}; // joints, speeds, actions, gyro and gravity in a frame
} // namespace

Policy::Policy(const std::string &json, Infer infer) : infer_(std::move(infer)) {
    std::ifstream file(json);
    if (!file)
        throw std::runtime_error("Cannot open " + json);
    const auto data = nlohmann::json::parse(file);
    stand = data["stand"], scale = data["action_scale"];
    kp = data["kp"], kd = data["kd"];
}

void Policy::reset() {
    action_.fill(0);
    frames_.clear();
}

Command Policy::step(const Sensors &s, const Pose &hand, const std::function<Pose(double)> &target) {
    if (frames_.empty())
        time_ = anchored_ = 0, anchor_ = hand;
    else if ((time_ += kTick) - anchored_ > kAnchor - 1e-6)
        anchored_ = time_, anchor_ = hand;

    std::vector<double> places, axes;
    const Pose here = anchor_.inverse();
    for (int i = 1; i <= kAhead; ++i) {
        const Pose goal = here * target(0.05 * i);
        for (int k = 0; k < 3; ++k)
            places.push_back(10 * goal.translation()[k]);
        for (int k = 0; k < 6; ++k)
            axes.push_back(1.5 * goal.linear()(k / 3, k % 3)); // the first two rows of the rotation
    }

    std::vector<double> frame;
    for (size_t j = 0; j < kJoints; ++j)
        frame.push_back(s.q[j] - stand[j]);
    for (double speed : s.dq)
        frame.push_back(0.05 * speed);
    for (double action : action_)
        frame.push_back(std::clamp(action, -20., 20.));
    for (double rate : s.gyro)
        frame.push_back(0.25 * rate);
    for (int k = 0; k < 3; ++k)
        frame.push_back(-s.body.linear()(2, k)); // where down is, in the frame of the body
    if (frames_.empty())
        frames_.assign(kHistory - 1, frame);
    frames_.push_back(frame);
    if (frames_.size() > kHistory)
        frames_.pop_front();

    std::vector<float> input(places.begin(), places.end());
    input.insert(input.end(), axes.begin(), axes.end());
    input.insert(input.end(), kAhead, 1.f); // all targets are known
    input.push_back(float(time_ - anchored_));
    for (size_t k = 0; k + 1 < kTerms.size(); ++k)
        for (const auto &f : frames_)
            input.insert(input.end(), f.begin() + long(kTerms[k]), f.begin() + long(kTerms[k + 1]));

    const auto output = infer_(input);
    if (output.size() != kJoints)
        throw std::runtime_error("The model has the wrong number of outputs");
    Command command{{}, kp, kd, true};
    for (size_t j = 0; j < kJoints; ++j) {
        if (!std::isfinite(output[j]))
            throw std::runtime_error("The model returned a value that is not finite");
        action_[j] = std::clamp(double(output[j]), -100., 100.);
        command.q[j] = stand[j] + scale[j] * action_[j];
    }
    return command;
}

void Policy::followed(const Command &command) {
    for (size_t j = 0; j < kJoints; ++j)
        action_[j] = (command.q[j] - stand[j]) / scale[j];
}
} // namespace as2
