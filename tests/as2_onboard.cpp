// The program of the real AS2 without its motors and its CAN bus, as a library for test_as2_real.py.
#include "link.h"
#include "piper.h"

#include <memory>

namespace {
double (*clock_)();

struct Onboard {
    Onboard(const std::string &model, as2::Policy policy, const std::string &drives)
        : robot(model), odometry(robot), machine(robot, std::move(policy)), piper(as2::Drives(drives)) {}
    as2::Robot robot;
    as2::Odometry odometry;
    as2::Machine machine;
    as2::Piper piper;
    as2::Remote remote;
    as2::Sensors sensors;
    std::unique_ptr<as2::Link> link;
};
} // namespace

double as2::now() { return clock_(); }

extern "C" {
Onboard *start(const char *model, const char *drives, void (*infer)(const float *, float *), double (*clock)(),
               bool link) {
    clock_ = clock;
    const auto run = [infer](const std::vector<float> &input) {
        std::vector<float> output(as2::kJoints);
        infer(input.data(), output.data());
        return output;
    };
    auto *o = new Onboard(model, as2::Policy(model, run), drives);
    if (link)
        o->link = std::make_unique<as2::Link>();
    return o;
}
void finish(Onboard *o) { delete o; }

// reading: time, quaternion and rates of the IMU, its acceleration, then positions, speeds and torques of the joints
bool sense(Onboard *o, const double *reading, const uint8_t *packet) {
    as2::Sensors &s = o->sensors;
    const double *r = reading;
    s.time = *r++;
    s.imu = Eigen::Quaterniond(r[0], r[1], r[2], r[3]), r += 4;
    s.gyro = Eigen::Vector3d(r), r += 3;
    s.accel = Eigen::Vector3d(r), r += 3;
    std::copy_n(r, as2::kJoints, s.q.begin()), r += as2::kJoints;
    std::copy_n(r, as2::kJoints, s.dq.begin()), r += as2::kJoints;
    std::copy_n(r, as2::kLegs, s.torque.begin());
    std::array<uint8_t, 40> keys;
    std::copy_n(packet, 40, keys.begin());
    if (!o->remote.update(keys))
        return false;
    o->odometry.update(s);
    return true;
}

// One control step as in main.cpp. command gets q, kp and kd. Returns the mode.
int step(Onboard *o, double time, double closedness, double *command, double *grip, bool *arm) {
    const as2::Request request = o->link ? o->link->request() : as2::Request{};
    const as2::Command c = o->machine.step(o->sensors, o->remote.consume(), request, time);
    const as2::Mode mode = o->machine.mode();
    mode == as2::Mode::kReach || mode == as2::Mode::kHands ? o->odometry.start() : o->odometry.stop();
    std::copy(c.q.begin(), c.q.end(), command);
    std::copy(c.kp.begin(), c.kp.end(), command + as2::kJoints);
    std::copy(c.kd.begin(), c.kd.end(), command + 2 * as2::kJoints);
    *arm = c.arm;
    if (o->machine.accepted() && !std::isnan(request.grip))
        *grip = request.grip;
    if (o->link)
        o->link->send(o->machine, o->sensors.time, closedness);
    return int(mode);
}
void lie_down(Onboard *o, double time) { o->machine.lie_down(time); }

// The rows of [R | p] of the body and of the measured and the wanted hand, then the four feet in the frame of the body
void look(Onboard *o, double *result) {
    using Rows = Eigen::Matrix<double, 3, 4, Eigen::RowMajor>;
    Eigen::Map<Rows>{result} = o->sensors.body.affine();
    Eigen::Map<Rows>{result + 12} = o->machine.hand().affine();
    Eigen::Map<Rows>{result + 24} = o->machine.aim().affine();
    const auto feet = o->robot.feet(o->sensors.q);
    for (size_t f = 0; f < 4; ++f)
        Eigen::Map<Eigen::Vector3d>{result + 36 + 3 * f} = feet[f].position;
}

uint32_t piper_target(Onboard *o, int joint, double q, double kp, double kd, uint8_t *data) {
    const as2::Message message = o->piper.target(size_t(joint), q, kp, kd);
    std::copy(message.data.begin(), message.data.end(), data);
    return message.id;
}
uint32_t piper_grip(double closedness, uint8_t *data) {
    const as2::Message message = as2::Piper::grip(closedness);
    std::copy(message.data.begin(), message.data.end(), data);
    return message.id;
}
void piper_read(Onboard *o, uint32_t id, const uint8_t *data, double time) {
    as2::Message message{id, {}};
    std::copy_n(data, 8, message.data.begin());
    o->piper.read(message, time);
}
// q, dq and the closedness. Returns whether the joints are fresh.
bool piper_state(Onboard *o, double time, double *result) {
    std::copy(o->piper.q.begin(), o->piper.q.end(), result);
    std::copy(o->piper.dq.begin(), o->piper.dq.end(), result + 6);
    result[12] = o->piper.closedness(time);
    return o->piper.fresh(time);
}
}
