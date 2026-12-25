#include "machine.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

namespace as2 {
namespace {
constexpr std::array<double, 3> kLying{0, 1.25, -2.68}; // hip, thigh and calf
constexpr std::array<double, 6> kReady{0, 1.0472, -1.0472, 0, 0.7854, 0}; // the arm as the controller begins
constexpr double kStandTime = 2.5, kLieTime = 3, kArmTime = 3; // seconds
constexpr double kPlantTime = 1;                    // seconds in which the legs go from the policy's stance to ours
constexpr double kBlend = 0.4, kSettle = 1;         // seconds after the start of the policy
constexpr double kLegDamping = 2;                   // N m s/rad
constexpr double kMaxTilt = 60, kLevel = 20;        // degrees
constexpr double kMaxError = 0.3;                   // meters between the hand and its target
constexpr double kMaxJump = 0.15, kMaxTwist = 0.6;  // meters and rad, by which a new path may be off
constexpr double kClientTimeout = 1;                // seconds
constexpr double kDeadband = 0.05;                  // of a stick
constexpr std::array<double, 3> kDrive{0.25, 0.15, 0.4}; // m/s ahead and to the side, rad/s with a full stick
constexpr const char *kNames[]{"damping", "lie", "stand", "reach out", "hands"};

double ease(double t) {
    t = std::clamp(t, 0., 1.);
    return t * t * t * (10 - 15 * t + 6 * t * t);
}

Pose mix(const Pose &a, const Pose &b, double weight) {
    const Eigen::Matrix<double, 3, 4> m = (1 - weight) * a.affine() + weight * b.affine();
    const Eigen::Vector3d x = m.col(0).normalized(), y = (m.col(1) - x * x.dot(m.col(1))).normalized();
    Pose result = Pose::Identity();
    result.linear() << x, y, x.cross(y);
    result.translation() = m.col(3);
    return result;
}

double tilt(const Sensors &s) { // degrees
    return std::acos(std::clamp(s.imu.toRotationMatrix()(2, 2), -1., 1.)) * 180 / M_PI;
}
} // namespace

bool Remote::update(const std::array<uint8_t, 40> &packet) {
    std::array<float, 3> sticks; // left stick up, left stick right, right stick right
    std::memcpy(&sticks[0], &packet[20], 4);
    std::memcpy(&sticks[1], &packet[4], 4);
    std::memcpy(&sticks[2], &packet[8], 4);
    for (float value : sticks)
        if (!(std::abs(value) <= 1.01f))
            return false;

    const uint16_t keys = Remote::keys(packet), pressed = keys & ~keys_;
    const auto held = keys & (kL1 | kR1 | kL2 | kR2);
    keys_ = keys;
    input_.damp |= stop(packet);
    input_.up |= held == kL2 && (pressed & kUp);
    input_.reach |= held == kR1 && (pressed & kX);
    input_.down |= held == kL2 && (pressed & kDown);
    input_.pause |= !held && (pressed & kB);
    for (size_t i = 0; i < 3; ++i) {
        const double value = std::abs(sticks[i]) >= kDeadband ? sticks[i] : 0;
        input_.sticks[i] = std::clamp(i ? -value : value, -1., 1.);
    }
    return true;
}

Remote::Input Remote::consume() {
    const Input input = input_;
    input_ = {};
    input_.sticks = input.sticks;
    return input;
}

Pose Path::at(double time) const {
    const auto next = std::upper_bound(times.begin(), times.end(), time) - times.begin();
    const size_t i = size_t(std::max<long>(next - 1, 0)), j = std::min(i + 1, times.size() - 1);
    const double weight = j > i ? std::clamp((time - times[i]) / (times[j] - times[i]), 0., 1.) : 0;
    return mix(poses[i], poses[j], weight);
}

// Moves the joints to a pose, from where they were sent last. So the legs go on carrying the body, and the arm itself.
void Machine::go(Mode mode, const Joints &goal, double legs, double arm, double time) {
    std::cout << "Mode: " << kNames[int(mode)] << std::endl;
    mode_ = mode;
    from_ = last_.q, goal_ = goal;
    begun_ = time, legs_ = legs, arm_ = arm;
    last_.arm = true;
    ++entry_;
}

Command Machine::glide(double time) const {
    Command command{{}, policy_.kp, policy_.kd, true};
    for (size_t j = 0; j < kJoints; ++j)
        command.q[j] = from_[j] + ease((time - begun_) / (j < kLegs ? legs_ : arm_)) * (goal_[j] - from_[j]);
    return command;
}

void Machine::stop(const std::string &reason, const Joints &arm) {
    if (mode_ == Mode::kDamping) {
        from_ = goal_ = last_.q; // in case the arm is folding
        return;
    }
    std::cout << reason << ". Mode: damping" << std::endl;
    mode_ = Mode::kDamping;
    from_ = goal_ = arm;
    begun_ = legs_ = arm_ = 0;
    ++entry_;
}

void Machine::lie_down(double time) {
    Joints lying{};
    for (size_t j = 0; j < kLegs; ++j)
        lying[j] = kLying[j % 3];
    go(Mode::kLie, lying, kLieTime, kArmTime, time);
}

Command Machine::step(const Sensors &s, const Remote::Input &remote, const Request &request, double time) {
    body_ = s.body;
    hand_ = s.body * robot_.hand(s.q);
    accepted_ = false;
    tilted_ = tilt(s) > kMaxTilt ? tilted_ + 1 : 0;
    for (size_t j = 0; j < kJoints; ++j)
        if (j < kLegs ? mode_ == Mode::kDamping : !last_.arm)
            last_.q[j] = s.q[j]; // moves of limp joints begin where they are

    Joints standing = policy_.stand, ready = standing;
    for (size_t j = kLegs; j < kJoints; ++j)
        standing[j] = 0, ready[j] = kReady[j - kLegs];
    const bool settled = arrived(time);
    if (remote.damp)
        stop("Stopped with the remote", s.q);
    else if (tilted_ >= 3)
        stop("The robot tilts too far", s.q);
    else if ((remote.up && mode_ == Mode::kDamping) || (remote.reach && mode_ == Mode::kStand && settled)) {
        if (tilt(s) > kLevel)
            std::cout << "Refused, the robot is not level" << std::endl;
        else if (remote.up)
            go(Mode::kStand, standing, kStandTime, kStandTime, time);
        else
            go(Mode::kReach, ready, kPlantTime, kArmTime, time);
    } else if (remote.down) {
        if (mode_ == Mode::kHands || mode_ == Mode::kReach)
            go(Mode::kStand, standing, kPlantTime, kArmTime, time);
        else if (mode_ == Mode::kStand && settled)
            lie_down(time);
        else if (mode_ == Mode::kDamping && last_.arm && settled) { // folds the arm, the legs stay limp
            from_ = last_.q, goal_ = standing;
            begun_ = time, arm_ = kArmTime;
        }
    } else if (settled && mode_ == Mode::kLie)
        stop("The robot lies", last_.q);
    else if (settled && mode_ == Mode::kReach) {
        go(Mode::kHands, ready, 0, 0, time);
        policy_.reset();
        path_ = {{time}, {hand_}};
        active_ = driven_ = false;
        astray_ = 0;
    }

    if (mode_ == Mode::kHands)
        return last_ = follow(s, remote, request, time);
    aim_ = hand_;
    starting_ = false;
    if (mode_ != Mode::kDamping)
        return last_ = glide(time);
    Command command{s.q, {}, {}, last_.arm};
    if (last_.arm) {
        const Command held = glide(time);
        for (size_t j = kLegs; j < kJoints; ++j)
            command.q[j] = held.q[j], command.kp[j] = held.kp[j], command.kd[j] = held.kd[j];
    }
    std::fill_n(command.kd.begin(), kLegs, kLegDamping);
    return last_ = command;
}

Command Machine::follow(const Sensors &s, const Remote::Input &remote, const Request &request, double time) {
    starting_ = time - begun_ < kSettle;
    const bool driven = std::any_of(remote.sticks.begin(), remote.sticks.end(), [](double value) { return value != 0; });
    if (remote.pause)
        pause(time, path_.at(time), "Paused");
    if (driven && !driven_ && !starting_)
        pause(time, path_.at(time), "Driven with the sticks");
    if (driven_ && !driven)
        path_ = {{time}, {path_.at(time)}};
    driven_ = driven && !starting_;
    if (driven_)
        drive(remote.sticks, time);
    else if (!starting_ && request.entry == entry_ && time - request.received < kClientTimeout) {
        const auto apart = [&](const Pose &a, const Pose &b) {
            return std::max((a.translation() - b.translation()).norm() / kMaxJump,
                            Eigen::AngleAxisd(a.linear().transpose() * b.linear()).angle() / kMaxTwist);
        };
        if (request.path.times.empty())
            pause(time, path_.at(time), "The path of the client is invalid");
        else if (apart(request.path.at(time), path_.at(time)) > 1)
            pause(time, path_.at(time), "The path of the client does not begin at the hand");
        else {
            path_ = request.path;
            active_ = request.active;
            heard_ = request.received;
            accepted_ = true;
        }
    } else if (active_ && time - heard_ > kClientTimeout)
        pause(time, path_.at(time), "No request for a second");

    aim_ = path_.at(time);
    astray_ = (aim_.translation() - hand_.translation()).norm() > kMaxError ? astray_ + 1 : 0;
    if (astray_ >= 3) {
        pause(time, hand_, "The hand is too far from its target");
        aim_ = hand_;
        astray_ = 0;
    }

    const Command own = policy_.step(s, hand_, [&](double ahead) { return path_.at(time + ahead); });
    const double weight = ease((time - begun_) / kBlend);
    if (weight >= 1)
        return own;
    Command command = own;
    for (size_t j = 0; j < kJoints; ++j)
        command.q[j] = goal_[j] + weight * (own.q[j] - goal_[j]);
    policy_.followed(command);
    return command;
}

// Holds the hand. The client has to look at the robot again before its next request counts.
void Machine::pause(double time, const Pose &pose, const std::string &reason) {
    std::cout << reason << ". The hand holds" << std::endl;
    path_ = {{time}, {pose}};
    active_ = false;
    ++entry_;
}

// Moves the hand as if the robot carried it, and the body comes along.
void Machine::drive(const std::array<double, 3> &sticks, double time) {
    Pose body = Pose::Identity();
    body.linear() = turn(heading(body_.linear()));
    body.translation() = body_.translation();
    const Pose start = path_.at(time), carried = body.inverse() * start;
    path_ = {{time}, {start}};
    for (int i = 1; i <= 10; ++i) {
        const double t = 0.05 * i, yaw = sticks[2] * kDrive[2] * t;
        Pose moved = body;
        moved.translate(Eigen::Vector3d(sticks[0] * kDrive[0] * t, sticks[1] * kDrive[1] * t, 0));
        moved.rotate(Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()));
        path_.times.push_back(time + t);
        path_.poses.push_back(moved * carried);
    }
}
} // namespace as2
