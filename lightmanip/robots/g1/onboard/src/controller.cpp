#include "controller.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>

namespace g1 {
namespace {
constexpr int kPast = 50; // ticks of target history

template <typename T> Ort::Value tensor(T *data, std::initializer_list<int64_t> shape) {
    static const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    int64_t size = 1;
    for (auto n : shape)
        size *= n;
    return Ort::Value::CreateTensor<T>(memory, data, size, shape.begin(), shape.size());
}

Pose mix(const Pose &a, const Pose &b, double weight) {
    const Eigen::Matrix<double, 3, 4> m = (1 - weight) * a.affine() + weight * b.affine();
    const Eigen::Vector3d x = m.col(0).normalized(), y = (m.col(1) - x * x.dot(m.col(1))).normalized();
    Pose result = Pose::Identity();
    result.linear() << x, y, x.cross(y);
    result.translation() = m.col(3);
    return result;
}

Joints joints(const float *action, const Joints &scale, const Joints *origin = nullptr) {
    Joints q{};
    for (size_t j = 0; j < q.size(); ++j) {
        q[j] = scale[j] * action[j] + (origin ? (*origin)[j] : 0);
        if (!std::isfinite(q[j]))
            throw std::runtime_error("The model returned a value that is not finite");
    }
    return q;
}
} // namespace

double heading(const Eigen::Matrix3d &r) {
    // Keep the heading of the forward axis through 60 degrees of pelvis inclination.
    // Fade in the left axis (turned right by 90 degrees) before forward can become vertical.
    const double t = std::clamp(1. - 2. * r(2, 2), 0., 1.);
    const double w = t * t * (3. - 2. * t);
    return std::atan2(r(1, 0) - w * r(0, 1), r(0, 0) + w * r(1, 1));
}
Eigen::Matrix3d turn(double yaw) {
    return Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
}
Eigen::Matrix3d without_heading(const Eigen::Matrix3d &r) { return turn(-heading(r)) * r; }

Robot::Robot(const std::string &path) {
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error("Cannot open " + path);
    const auto data = nlohmann::json::parse(file);
    kp = data["kp"], kd = data["kd"], scale = data["action_scale"];
    ankle_height = data["ankle_height"];
    wrists_ = data["wrists"], ankles_ = data["ankles"];
    for (int h : {kLeft, kRight})
        for (int k = 0; k < 3; ++k)
            palm_[h][k] = data["palm_in_wrist"][h][k];
    for (const auto &link : data["links"]) {
        const std::array<double, 4> q = link["quat"];
        const std::array<double, 3> p = link["pos"], axis = link["axis"];
        Pose offset = Pose::Identity();
        offset.linear() = Eigen::Quaterniond(q[0], q[1], q[2], q[3]).normalized().toRotationMatrix();
        offset.translation() = Eigen::Vector3d(p.data());
        links_.push_back({link["name"], link["parent"], link["joint"], offset, Eigen::Vector3d(axis.data())});
    }
}

size_t Robot::link(const std::string &name) const {
    for (size_t i = 0; i < links_.size(); ++i)
        if (links_[i].name == name)
            return i;
    throw std::runtime_error("The G1 has no link " + name);
}

std::vector<Pose> Robot::links(const Pose &pelvis, const Joints &q) const {
    std::vector<Pose> poses;
    for (const auto &link : links_) {
        Pose pose = link.parent < 0 ? pelvis : poses[size_t(link.parent)] * link.offset;
        if (link.joint >= 0)
            pose.rotate(Eigen::AngleAxisd(q[size_t(link.joint)], link.axis));
        poses.push_back(pose);
    }
    return poses;
}

Palms Robot::palms(const Sensors &s, const Pelvis &pelvis) const {
    Pose base = Pose::Identity();
    base.linear() = turn(pelvis.yaw) * without_heading(s.imu.toRotationMatrix());
    base.translation() = pelvis.position;
    const auto poses = links(base, s.q);
    Palms palms{poses[wrists_[0]], poses[wrists_[1]]};
    for (int h : {kLeft, kRight})
        palms[h].translate(palm_[h]);
    return palms;
}

std::array<Eigen::Vector3d, 2> Robot::ankles(const Sensors &s) const {
    Pose base = Pose::Identity();
    base.linear() = without_heading(s.imu.toRotationMatrix());
    const auto poses = links(base, s.q);
    return {poses[ankles_[0]].translation(), poses[ankles_[1]].translation()};
}

Palms Path::at(double time) const {
    const auto next = std::upper_bound(times.begin(), times.end(), time) - times.begin();
    const size_t i = size_t(std::max<long>(next - 1, 0)), j = std::min(i + 1, times.size() - 1);
    const double weight = j > i ? std::clamp((time - times[i]) / (times[j] - times[i]), 0., 1.) : 0;
    return {mix(poses[i][0], poses[j][0], weight), mix(poses[i][1], poses[j][1], weight)};
}

Model::Model(const std::string &path) : session_(nullptr) {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "g1");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    session_ = Ort::Session(env, path.c_str(), options);
}

std::vector<Ort::Value> Model::run(const std::vector<const char *> &inputs, const std::vector<Ort::Value> &values,
                                   const std::vector<const char *> &outputs) {
    return session_.Run(Ort::RunOptions{nullptr}, inputs.data(), values.data(), values.size(), outputs.data(),
                        outputs.size());
}

Joints Model::numbers(const char *key) const {
    Ort::AllocatorWithDefaultOptions allocator;
    const auto text = session_.GetModelMetadata().LookupCustomMetadataMapAllocated(key, allocator);
    std::stringstream list(text ? text.get() : "");
    Joints result{};
    std::string item;
    for (double &value : result) {
        if (!std::getline(list, item, ','))
            throw std::runtime_error(std::string("The model has no metadata ") + key);
        value = std::stod(item);
    }
    return result;
}

WholeBody::WholeBody(const Robot &robot, const std::string &model) : robot_(robot), model_(model) {
    const Palms still{Pose::Identity(), Pose::Identity()};
    for (int i = 0; i < 10; ++i) // the first inferences are slow
        step({}, {}, [&](double) { return still; }, true, kBoth);
    reset(still);
}

void WholeBody::reset(const Palms &palms) {
    aim_ = palms;
    state_.fill(0);
    action_.fill(0);
    frames_.clear();
    past_.clear();
    last_ankles_.reset();
    carried_.reset();
    active_ = tripped_ = false;
}

Command WholeBody::step(const Sensors &s, const Pelvis &pelvis, const std::function<Palms(double)> &target,
                        bool active, Hand hand) {
    // Targets now and at the times that the model asks for.
    std::vector<Palms> plan{target(0)};
    for (int i = 0; i < 11; ++i)
        plan.push_back(target(kTick * (1 + 2 * i)));
    for (int i = 1; i <= 10; ++i)
        plan.push_back(target(0.1 * i));

    const Eigen::Matrix3d heading = turn(pelvis.yaw), tilt = without_heading(s.imu.toRotationMatrix());
    Pose base = Pose::Identity();
    base.linear() = heading;
    base.translation() = pelvis.position;
    if (hand != hand_)
        carried_.reset();
    hand_ = hand;
    aim_ = plan[0];
    if (hand != kBoth) {
        const int idle = 1 - hand;
        if (!carried_)
            carried_ = base.inverse() * plan[0][idle];
        for (size_t i = 1; i < plan.size(); ++i)
            plan[i][idle] = base * *carried_;
        aim_[idle] = base * *carried_;
    }
    past_.push_back(plan[0]);
    if (past_.size() > kPast + 1)
        past_.pop_front();

    std::vector<float> observation(11 * 28, 0.f); // the first four columns stay zero
    const Palms palms = robot_.palms(s, pelvis);
    for (int i = 0; i < 11; ++i)
        for (int h : {kLeft, kRight}) {
            const Pose &aim = plan[size_t(1 + i)][h];
            float *row = &observation[size_t(28 * i)];
            Eigen::Map<Eigen::Vector3f>(row + 4 + 3 * h) =
                (heading.transpose() * (aim.translation() - palms[h].translation())).cast<float>();
            Eigen::Map<Eigen::Matrix<float, 3, 2, Eigen::RowMajor>>(row + 10 + 6 * h) =
                (palms[h].linear().transpose() * aim.linear().leftCols<2>()).cast<float>();
        }
    std::array<float, 93> frame;
    auto out = std::copy(s.q.begin(), s.q.end(), frame.begin());
    out = std::copy(s.dq.begin(), s.dq.end(), out);
    out = std::copy(s.gyro.begin(), s.gyro.end(), out);
    for (int k = 0; k < 3; ++k)
        *out++ = float(-tilt(2, k));
    std::copy(action_.begin(), action_.end(), out);
    if (frames_.empty())
        frames_.assign(9, frame);
    frames_.push_back(frame);
    if (frames_.size() > 10)
        frames_.pop_front();
    constexpr std::array<int, 6> terms{0, 29, 58, 61, 64, 93}; // joints, speeds, gyro, gravity, actions
    for (size_t k = 0; k + 1 < terms.size(); ++k)
        for (const auto &f : frames_)
            observation.insert(observation.end(), f.begin() + terms[k], f.begin() + terms[k + 1]);

    if (active && !active_) {
        last_ankles_.reset();
        if (!tripped_)
            state_.fill(0);
    }
    active_ = active;
    const bool following = active && !tripped_;
    std::vector<float> targets = following ? target_input(s, pelvis, plan, hand) : std::vector<float>(470, 0.f);
    std::array<double, 3> pose{pelvis.position.x(), pelvis.position.y(), pelvis.yaw};
    double turning = (tilt * s.gyro).z();
    int64_t mode = tripped_ ? 2 : active ? 0 : 1;
    std::vector<Ort::Value> values;
    values.push_back(tensor(observation.data(), {1, 1238}));
    values.push_back(tensor(targets.data(), {1, 470}));
    values.push_back(tensor(pose.data(), {1, 3}));
    values.push_back(tensor(&turning, {1, 1}));
    values.push_back(tensor(state_.data(), {1, 89}));
    values.push_back(tensor(&mode, {1, 1}));
    const auto results = model_.run({"obs", "targets", "pelvis_pose", "world_wz", "state_in", "mode"}, values,
                                    {"actions", "state_out", "error"});
    const int64_t error = *results[2].GetTensorData<int64_t>();
    if (error != 0 && error != 1)
        throw std::runtime_error("The whole-body model rejected its inputs");
    tripped_ |= error == 1; // the joint targets stay valid, the robot stands
    std::copy_n(results[0].GetTensorData<float>(), action_.size(), action_.begin());
    std::copy_n(results[1].GetTensorData<double>(), state_.size(), state_.begin());
    return {joints(action_.data(), robot_.scale), robot_.kp, robot_.kd};
}

std::vector<float> WholeBody::target_input(const Sensors &s, const Pelvis &pelvis, const std::vector<Palms> &plan,
                                           Hand hand) {
    const Eigen::Matrix3d heading = turn(pelvis.yaw), tilt = without_heading(s.imu.toRotationMatrix());
    std::vector<Palms> knots;
    for (int ago = kPast; ago >= 0; ago -= 5) {
        knots.push_back(past_[size_t(std::max(int(past_.size()) - 1 - ago, 0))]);
        if (hand != kBoth)
            knots.back()[1 - hand] = plan[1][1 - hand];
    }
    knots.insert(knots.end(), plan.begin() + 12, plan.end());

    std::vector<float> input;
    const auto add = [&](const Eigen::Vector3d &v) { input.insert(input.end(), {float(v[0]), float(v[1]), float(v[2])}); };
    for (const Palms &palms : knots)
        for (const Pose &palm : palms) {
            add(heading.transpose() * (palm.translation() - pelvis.position));
            add(heading.transpose() * palm.linear().col(0));
            add(heading.transpose() * palm.linear().col(1));
        }
    input.insert(input.end(), 10, 1.f);
    const auto ankles = robot_.ankles(s);
    input.push_back(float(robot_.ankle_height - std::min(ankles[0].z(), ankles[1].z())));
    input.insert(input.end(), 3, 0.f);
    add(tilt * s.gyro);
    add(-tilt.row(2).transpose());
    input.insert(input.end(), s.q.begin(), s.q.end());
    input.insert(input.end(), s.dq.begin(), s.dq.end());
    for (const auto &ankle : ankles)
        add(ankle);
    for (size_t f = 0; f < 2; ++f)
        add(last_ankles_ ? Eigen::Vector3d((ankles[f] - (*last_ankles_)[f]) / kTick) : Eigen::Vector3d::Zero());
    last_ankles_ = ankles;
    input.insert(input.end(), 2, 1.f);
    return input;
}

Walking::Walking(const std::string &model)
    : model_(model), kp_(model_.numbers("joint_stiffness")), kd_(model_.numbers("joint_damping")),
      scale_(model_.numbers("action_scale")), stand_(model_.numbers("default_joint_pos")) {
    for (int i = 0; i < 10; ++i)
        step({}, {});
    reset();
}

void Walking::reset() {
    action_.fill(0);
    tick_ = 0;
}

Command Walking::step(const Sensors &s, const std::array<double, 3> &sticks) {
    const Eigen::Vector3d command(std::clamp(sticks[0], -0.5, 1.0), std::clamp(sticks[1], -0.5, 0.5),
                                  std::clamp(sticks[2], -1.0, 1.0)); // m/s and rad/s
    const Eigen::Vector3d down = -s.imu.toRotationMatrix().row(2).transpose();
    const double phase = 2 * M_PI * std::fmod(double(tick_++) * kTick / 0.6, 1.0); // two steps take 0.6 s
    const bool still = command.norm() < 0.1;

    std::vector<float> input;
    for (const auto &v : {s.gyro, down, command})
        input.insert(input.end(), v.begin(), v.end());
    input.push_back(still ? 0.f : float(std::sin(phase)));
    input.push_back(still ? 0.f : float(std::cos(phase)));
    for (size_t j = 0; j < s.q.size(); ++j)
        input.push_back(float(s.q[j] - stand_[j]));
    input.insert(input.end(), s.dq.begin(), s.dq.end());
    input.insert(input.end(), action_.begin(), action_.end());
    std::vector<Ort::Value> values;
    values.push_back(tensor(input.data(), {1, 98}));
    const auto results = model_.run({"obs"}, values, {"actions"});
    std::copy_n(results[0].GetTensorData<float>(), action_.size(), action_.begin());
    return {joints(action_.data(), scale_, &stand_), kp_, kd_};
}
} // namespace g1
