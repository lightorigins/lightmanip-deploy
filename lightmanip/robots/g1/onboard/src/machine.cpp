#include "machine.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace g1 {
namespace {
constexpr double kMaxTilt = 1; // rad, while standing up and walking. With the hands the pelvis may bend to 90 degrees.
constexpr double kStill = 0.3, kCalm = 1;            // rad/s, all joints together
constexpr double kClientTimeout = 1;                 // seconds
constexpr int kHealthy = 25;                         // steps before a lost odometry counts again

// Unitree's gains for standing up.
constexpr Joints kStandKp{100, 100, 100, 150, 40, 40, 100, 100, 100, 150, 40, 40, 200, 200, 200,
                          40,  40,  40,  40,  40, 40, 40,  40,  40,  40,  40, 40, 40,  40};
constexpr Joints kStandKd{2,  2,  2,  4,  2,  2,  2,  2,  2,  4,  2,  2,  5,  5, 5,
                          10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10};

Command mix(const Command &a, const Command &b, double weight) {
    Command result;
    const auto blend = [&](const Joints &from, const Joints &to, Joints &out) {
        for (size_t j = 0; j < out.size(); ++j)
            out[j] = (1 - weight) * from[j] + weight * to[j];
    };
    blend(a.q, b.q, result.q), blend(a.kp, b.kp, result.kp), blend(a.kd, b.kd, result.kd);
    return result;
}

Command damping(const Sensors &s) {
    Command command{s.q, {}, {}};
    command.kd.fill(3);
    return command;
}

// Pelvis a, then b in the frame of a.
Pelvis compose(const Pelvis &a, const Pelvis &b) {
    return {a.position + turn(a.yaw) * b.position, std::remainder(a.yaw + b.yaw, 2 * M_PI)};
}
Pelvis inverse(const Pelvis &a) { return {-(turn(-a.yaw) * a.position), -a.yaw}; }

double speed(const Sensors &s) { return Eigen::Map<const Eigen::Matrix<double, 29, 1>>(s.dq.data()).norm(); }
} // namespace

bool Remote::update(const std::array<uint8_t, 40> &packet, double time) {
    std::array<float, 3> sticks; // left stick up, left stick right, right stick right
    std::memcpy(&sticks[0], &packet[20], 4);
    std::memcpy(&sticks[1], &packet[4], 4);
    std::memcpy(&sticks[2], &packet[8], 4);
    for (float value : sticks)
        if (!(std::abs(value) <= 1.01f))
            return false;

    const uint16_t keys = Remote::keys(packet), pressed = keys & ~keys_;
    if (pressed & kL2)
        held_l2_ = time;
    const auto held = keys & (kL1 | kR1 | kL2 | kR2);
    keys_ = keys;
    input_.damp |= stop(packet);
    input_.stand |= held == kL2 && (pressed & kUp);
    input_.walk |= held == kR1 && (pressed & kX);
    input_.hands |= held == kL2 && (pressed & kDown) && time - held_l2_ >= 2;
    input_.pause |= !held && (pressed & kB);
    for (size_t i = 0; i < 3; ++i) {
        const double value = std::abs(sticks[i]) >= 0.01 ? sticks[i] : 0;
        input_.sticks[i] += 0.03 * (std::clamp(i ? -value : value, -1., 1.) - input_.sticks[i]);
    }
    return true;
}

Remote::Input Remote::consume() {
    const Input input = input_;
    input_ = {};
    input_.sticks = input.sticks;
    return input;
}

Machine::Machine(const Robot &robot, const Odometry &odometry, const std::string &walking,
                 const std::string &whole_body)
    : robot_(robot), odometry_(odometry), walking_(walking), whole_body_(robot, whole_body),
      entry_(uint32_t(now() * 1000)) {} // differs from the last run of the program, whose client may still send

void Machine::enter(Mode mode, double blend, const Sensors &s) {
    const char *names[]{"damping", "standing up", "walking with the sticks", "hands"};
    std::cout << "Mode: " << names[int(mode)] << std::endl;
    from_ = mode_ == Mode::kDamping ? damping(s) : last_;
    mode_ = mode;
    phase_ = 0;
    blend_ = std::max(1, int(std::round(blend / kTick)));
    walking_.reset();
    ++entry_;
    lost_ = false;
}

void Machine::enter_hands(const Sensors &s, double time) {
    std::string problem = odometry_.read(s, pelvis_);
    if (!problem.empty())
        problem = "odometry: " + problem;
    else if (speed(s) > kStill)
        problem = "the robot moves, stand still first";
    if (!problem.empty()) {
        std::cout << "Hands refused. " << problem << std::endl;
        return;
    }
    enter(Mode::kHands, 1, s);
    palms_ = robot_.palms(s, pelvis_);
    whole_body_.reset(palms_);
    path_ = {{time}, {palms_}};
    hand_ = kBoth;
    active_ = false;
    offset_ = {};
    imu_heading_ = heading(s.imu.toRotationMatrix());
    place_feet(s);
}

// Holds the hands. The client has to look at the robot again before its next request counts.
void Machine::pause(double time) {
    path_ = {{time}, {whole_body_.aim()}};
    hand_ = kBoth;
    active_ = false;
    ++entry_;
}

// The pelvis in the world. While the odometry is lost the robot stands on the foot that carries it,
// and its heading follows the IMU. When the odometry is back, the world stays where it was.
void Machine::locate(const Sensors &s, double time) {
    Pelvis reading;
    const std::string problem = odometry_.read(s, reading);
    if (!problem.empty() && !lost_) {
        std::cout << "Odometry lost: " << problem << ". Standing still." << std::endl;
        lost_ = true;
        healthy_ = 0;
        pause(time);
    }
    const double imu_heading = heading(s.imu.toRotationMatrix());
    if (lost_) {
        pelvis_.yaw = std::remainder(pelvis_.yaw + imu_heading - imu_heading_, 2 * M_PI);
        pelvis_.position = feet_[size_t(support_)] - turn(pelvis_.yaw) * robot_.ankles(s)[size_t(support_)];
    } else
        pelvis_ = compose(offset_, reading);
    imu_heading_ = imu_heading;
    place_feet(s);

    healthy_ = problem.empty() && speed(s) < kCalm ? healthy_ + 1 : 0;
    if (lost_ && healthy_ >= kHealthy) {
        offset_ = compose(pelvis_, inverse(reading));
        lost_ = false;
        pause(time); // forget what the client asked for in the meantime
        std::cout << "Odometry is back" << std::endl;
    }
}

void Machine::place_feet(const Sensors &s) {
    const auto ankles = robot_.ankles(s);
    if (ankles[size_t(1 - support_)].z() < ankles[size_t(support_)].z() - (lost_ ? 0.01 : 0))
        support_ = 1 - support_;
    for (size_t f = 0; f < 2; ++f)
        feet_[f] = pelvis_.position + turn(pelvis_.yaw) * ankles[f];
    floor_ = feet_[size_t(support_)].z() - robot_.ankle_height;
}

Command Machine::step(const Sensors &s, const Remote::Input &remote, const Request &request, double time) {
    const bool settled = phase_ >= blend_;
    accepted_ = false;
    if (remote.damp) {
        if (mode_ != Mode::kDamping)
            enter(Mode::kDamping, 0, s);
    } else if (remote.stand && mode_ == Mode::kDamping)
        enter(Mode::kStand, 3, s);
    else if (remote.walk && ((mode_ == Mode::kStand && settled) || mode_ == Mode::kHands))
        enter(Mode::kWalk, mode_ == Mode::kStand ? 1 : 0.2, s); // from the hands it has to balance at once
    else if (remote.hands && mode_ == Mode::kWalk && settled)
        enter_hands(s, time);
    if (mode_ == Mode::kDamping)
        return last_ = damping(s);
    if (mode_ != Mode::kHands && s.imu.toRotationMatrix()(2, 2) < std::cos(kMaxTilt))
        throw std::runtime_error("The robot tilts too far");

    Command command;
    const double weight = std::min(double(phase_++) / blend_, 1.);
    if (mode_ == Mode::kStand) {
        command = {walking_.stand(), kStandKp, kStandKd};
        from_.kp = kStandKp, from_.kd = kStandKd;
    } else if (mode_ == Mode::kWalk)
        command = walking_.step(s, remote.sticks);
    else {
        locate(s, time);
        palms_ = robot_.palms(s, pelvis_);
        if (remote.pause) {
            std::cout << "Paused" << std::endl;
            pause(time);
        }
        if (!problem() && request.entry == entry_ && time - request.received < kClientTimeout) {
            if (request.path.times.empty()) {
                std::cout << "The path of the client is invalid" << std::endl;
                pause(time);
            } else {
                path_ = request.path;
                hand_ = request.hand;
                active_ = request.active;
                heard_ = request.received;
                accepted_ = true;
            }
        } else if (active_ && time - heard_ > kClientTimeout) {
            std::cout << "No request for a second" << std::endl;
            pause(time);
        }
        const bool tripped = whole_body_.tripped();
        const double started = now();
        command = whole_body_.step(s, pelvis_, [&](double ahead) { return path_.at(time + ahead); }, active_, hand_);
        const double elapsed = now() - started;
        if (elapsed > 0.05)
            throw std::runtime_error("The whole-body model took more than 50 ms");
        if (active_ && elapsed > kTick)
            whole_body_.trip();
        if (whole_body_.tripped() && !tripped) {
            std::cout << "The controller stopped following the hands. Standing still, walk (R1+X) to start again." << std::endl;
            pause(time);
        }
    }
    return last_ = mix(from_, command, weight);
}
} // namespace g1
