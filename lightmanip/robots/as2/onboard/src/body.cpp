#include "body.h"

#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace as2 {
namespace {
using Eigen::Matrix3d;
using Eigen::Vector3d;

constexpr double kGravity = 9.81;
constexpr double kLoaded = 40, kFree = 15; // N, when a foot begins and ceases to carry the robot
// Of the filter, as standard deviations: noise per second and errors of the measurements, in meters and seconds
constexpr double kBodyNoise = 1e-4, kSpeedNoise = 0.3, kStanceNoise = 2e-3, kSwingNoise = 2;
constexpr double kFootError = 3e-3, kFootSpeedError = 0.05, kFloorError = 5e-3;
constexpr double kStill = 0.1; // rad/s, for the offset of the gyro
constexpr double kOffsetTime = 10; // seconds over which it is averaged

double square(double x) { return x * x; }
} // namespace

double heading(const Matrix3d &r) { return std::atan2(r(1, 0), r(0, 0)); }
Matrix3d turn(double yaw) { return Eigen::AngleAxisd(yaw, Vector3d::UnitZ()).toRotationMatrix(); }

Robot::Robot(const std::string &path) {
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error("Cannot open " + path);
    const auto data = nlohmann::json::parse(file);
    foot_radius = data["foot_radius"];
    feet_ = data["feet"];
    hand_ = data["hand"];
    for (const auto &link : data["links"]) {
        const std::array<double, 4> q = link["quat"];
        const std::array<double, 3> p = link["pos"], axis = link["axis"];
        Pose offset = Pose::Identity();
        offset.linear() = Eigen::Quaterniond(q[0], q[1], q[2], q[3]).normalized().toRotationMatrix();
        offset.translation() = Vector3d(p.data());
        links_.push_back({link["parent"], link["joint"], offset, Vector3d(axis.data())});
    }
}

std::vector<Pose> Robot::links(const Joints &q) const {
    std::vector<Pose> poses;
    for (const auto &link : links_) {
        Pose pose = link.parent < 0 ? link.offset : poses[size_t(link.parent)] * link.offset;
        if (link.joint >= 0)
            pose.rotate(Eigen::AngleAxisd(q[size_t(link.joint)], link.axis));
        poses.push_back(pose);
    }
    return poses;
}

Pose Robot::hand(const Joints &q) const { return links(q)[hand_]; }

std::array<Robot::Foot, 4> Robot::feet(const Joints &q) const {
    const auto poses = links(q);
    std::array<Foot, 4> feet;
    for (size_t f = 0; f < 4; ++f) {
        Foot &foot = feet[f];
        foot.position = poses[feet_[f]].translation();
        for (int i = links_[feet_[f]].parent; i >= 0; i = links_[size_t(i)].parent) {
            const Link &link = links_[size_t(i)];
            const Pose &pose = poses[size_t(i)];
            const Vector3d axis = pose.linear() * link.axis;
            foot.turns.col(link.joint % 3) = axis;
            foot.moves.col(link.joint % 3) = axis.cross(foot.position - pose.translation());
        }
    }
    return feet;
}

void Odometry::update(Sensors &s) {
    const double dt = s.time - time_;
    find_gyro_offset(s, dt);
    s.gyro -= offset_;
    const Matrix3d measured = s.imu.toRotationMatrix();
    if (!running_)
        yaw_ = heading(measured);
    const Matrix3d rotation = turn(-yaw_) * measured;
    const auto feet = robot_.feet(s.q);
    if (!running_)
        reset(feet, rotation);
    else if (dt > 0)
        filter(s, feet, rotation, dt);
    if (!x_.allFinite())
        throw std::runtime_error("The odometry failed");
    s.body.linear() = rotation;
    s.body.translation() = x_.head<3>();
    time_ = s.time;
    imu_ = s.imu;
}

void Odometry::reset(const std::array<Robot::Foot, 4> &feet, const Matrix3d &rotation) {
    x_.setZero();
    p_ = 1e-6 * decltype(p_)::Identity();
    for (const auto &foot : feet)
        x_[2] += (robot_.foot_radius - (rotation * foot.position).z()) / 4;
    for (int f = 0; f < 4; ++f)
        x_.segment<3>(6 + 3 * f) = x_.head<3>() + rotation * feet[size_t(f)].position;
    carries_.fill(true);
}

// A Kalman filter. The accelerometer predicts, and each foot tells where the body is relative to it. A foot that carries
// the robot rolls on the floor but does not slip.
void Odometry::filter(const Sensors &s, const std::array<Robot::Foot, 4> &feet, const Matrix3d &rotation, double dt) {
    std::array<Vector3d, 4> place, speed, roll; // of the feet relative to the body, and along the floor
    for (size_t f = 0; f < 4; ++f) {
        const auto &foot = feet[f];
        const Vector3d dq(s.dq[3 * f], s.dq[3 * f + 1], s.dq[3 * f + 2]);
        const Vector3d torque(s.torque[3 * f], s.torque[3 * f + 1], s.torque[3 * f + 2]);
        const double load = -(rotation * foot.moves.transpose().fullPivLu().solve(torque)).z();
        carries_[f] = load > (carries_[f] ? kFree : kLoaded);
        place[f] = rotation * foot.position;
        speed[f] = rotation * (s.gyro.cross(foot.position) + foot.moves * dq);
        roll[f] = (rotation * (s.gyro + foot.turns * dq)).cross(Vector3d(0, 0, robot_.foot_radius));
    }

    const Vector3d accel = rotation * s.accel - Vector3d(0, 0, kGravity);
    x_.head<3>() += x_.segment<3>(3) * dt + accel * dt * dt / 2;
    x_.segment<3>(3) += accel * dt;
    decltype(p_) f = decltype(p_)::Identity();
    f.block<3, 3>(0, 3) = dt * Matrix3d::Identity();
    p_ = f * p_ * f.transpose();
    p_.diagonal().head<3>().array() += square(kBodyNoise) * dt;
    p_.diagonal().segment<3>(3).array() += square(kSpeedNoise) * dt;
    for (int k = 0; k < 4; ++k) {
        const bool carries = carries_[size_t(k)];
        if (carries)
            x_.segment<3>(6 + 3 * k) += roll[size_t(k)] * dt;
        p_.diagonal().segment<3>(6 + 3 * k).array() += square(carries ? kStanceNoise : kSwingNoise) * dt;
    }

    Eigen::Matrix<double, Eigen::Dynamic, 18, 0, 28, 18> h = Eigen::Matrix<double, 28, 18>::Zero();
    Eigen::Matrix<double, Eigen::Dynamic, 1, 0, 28, 1> z(28), error(28);
    int rows = 0;
    for (int k = 0; k < 4; ++k) {
        h.block<3, 3>(rows, 0) = -Matrix3d::Identity();
        h.block<3, 3>(rows, 6 + 3 * k) = Matrix3d::Identity();
        z.segment<3>(rows) = place[size_t(k)];
        error.segment<3>(rows).setConstant(square(kFootError));
        rows += 3;
        if (!carries_[size_t(k)])
            continue;
        h.block<3, 3>(rows, 3) = Matrix3d::Identity();
        z.segment<3>(rows) = roll[size_t(k)] - speed[size_t(k)];
        error.segment<3>(rows).setConstant(square(kFootSpeedError));
        h(rows + 3, 8 + 3 * k) = 1;
        z[rows + 3] = robot_.foot_radius;
        error[rows + 3] = square(kFloorError);
        rows += 4;
    }
    h.conservativeResize(rows, 18), z.conservativeResize(rows), error.conservativeResize(rows);
    const Eigen::MatrixXd hp = h * p_;
    Eigen::MatrixXd innovation = hp * h.transpose();
    innovation.diagonal() += error;
    const Eigen::MatrixXd gain = innovation.llt().solve(hp).transpose();
    x_ += gain * (z - h * x_);
    p_ -= gain * hp;
    p_ = (p_ + p_.transpose()).eval() / 2;
}

// The gyro reads about half a degree per second at rest, the quaternion of the IMU does not turn.
void Odometry::find_gyro_offset(const Sensors &s, double dt) {
    if (dt <= 0 || dt > 0.05)
        return;
    Eigen::Quaterniond step = imu_.conjugate() * s.imu;
    if (step.w() < 0)
        step.coeffs() *= -1;
    const Vector3d offset = s.gyro - 2 * step.vec() / dt;
    if ((s.gyro - offset_).norm() < kStill && (offset - offset_).cwiseAbs().maxCoeff() < kStill)
        offset_ += std::max(1. / ++samples_, dt / kOffsetTime) * (offset - offset_);
}
} // namespace as2
