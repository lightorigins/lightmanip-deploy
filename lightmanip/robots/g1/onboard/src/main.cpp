// Runs the G1: motors at 1 kHz, the controller at 50 Hz, the grippers and a UDP port for the client.
// The motor part follows Unitree's low-level example for the G1.
#include "machine.h"

#include <fstream>
#include <arpa/inet.h>
#include <csignal>
#include <cstring>
#include <exception>
#include <iostream>
#include <mutex>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <unitree/idl/go2/MotorCmds_.hpp>
#include <unitree/idl/go2/MotorStates_.hpp>
#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

using namespace g1;
using unitree::robot::ChannelPublisher;
using unitree::robot::ChannelSubscriber;
using unitree_go::msg::dds_::MotorCmds_;
using unitree_go::msg::dds_::MotorStates_;
using unitree_hg::msg::dds_::LowCmd_;
using unitree_hg::msg::dds_::LowState_;

namespace {
constexpr double kMaxAge = 0.1; // seconds, for the state of the robot and the result of the controller

volatile std::sig_atomic_t interrupted = 0;

void sleep(double seconds) { std::this_thread::sleep_for(std::chrono::duration<double>(seconds)); }

uint32_t crc32(const void *data, size_t words) {
    uint32_t crc = 0xffffffff;
    for (size_t i = 0; i < words; ++i) {
        uint32_t word;
        std::memcpy(&word, static_cast<const char *>(data) + 4 * i, 4);
        for (uint32_t bit = 0x80000000; bit; bit >>= 1) {
            crc = crc & 0x80000000 ? crc << 1 ^ 0x04c11db7 : crc << 1;
            if (word & bit)
                crc ^= 0x04c11db7;
        }
    }
    return crc;
}
template <typename Message> uint32_t crc_of(const Message &m) { return crc32(&m, sizeof m / 4 - 1); }

struct State {
    Sensors sensors;
    Joints torque{};
    double received = -1e9;
    uint8_t machine = 0;
    bool serial = false; // ankle and waist joints are pitch and roll
    int faulty = -1;     // a motor that reports an error
    bool stop = false, quit = false;
    uint64_t stops = 0; // how often L2+B was pressed
    bool fresh() const { return now() - received < kMaxAge; }
};

class Motors {
  public:
    explicit Motors(bool watch_only = false) {
        std::atomic<bool> busy{false};
        ChannelSubscriber<LowCmd_> others("rt/lowcmd");
        others.InitChannel([&](const void *) { busy = true; }, 1);
        states_.InitChannel([this](const void *m) { receive(*static_cast<const LowState_ *>(m)); }, 1);
        sleep(1);
        others.CloseChannel();
        if (watch_only)
            return;
        if (busy)
            throw std::runtime_error("Another program commands the motors");
        commands_.InitChannel();
    }

    State state(Remote::Input *input = nullptr) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (input)
            *input = remote_.consume();
        return state_;
    }

    bool write(const Command &command) {
        LowCmd_ message{};
        message.mode_pr() = 0; // ankle and waist targets are pitch and roll
        message.mode_machine() = 5;
        for (size_t j = 0; j < command.q.size(); ++j) {
            auto &motor = message.motor_cmd()[j];
            motor.mode() = 1;
            motor.q() = float(command.q[j]);
            motor.kp() = float(command.kp[j]);
            motor.kd() = float(command.kd[j]);
        }
        message.crc() = crc_of(message);
        return commands_.Write(message);
    }

  private:
    void receive(const LowState_ &message) {
        if (message.crc() != crc_of(message))
            return;
        std::lock_guard<std::mutex> lock(mutex_);
        if (state_.received > 0 && message.tick() == tick_)
            return; // the same state again
        tick_ = message.tick();
        const auto &packet = message.wireless_remote();
        const bool stop = Remote::stop(packet); // counts even if the rest of the state is not usable
        state_.stops += stop && !state_.stop;
        state_.stop = stop;
        state_.quit |= Remote::quit(packet);

        State next = state_;
        const auto &imu = message.imu_state();
        const auto &q = imu.quaternion();
        next.sensors.imu = Eigen::Quaterniond(q[0], q[1], q[2], q[3]);
        next.sensors.gyro = Eigen::Vector3f(imu.gyroscope().data()).cast<double>();
        next.faulty = -1;
        bool valid = std::abs(next.sensors.imu.norm() - 1) < 0.1 && next.sensors.gyro.allFinite();
        next.sensors.imu.normalize();
        for (size_t j = 0; j < next.torque.size(); ++j) {
            const auto &motor = message.motor_state()[j];
            next.sensors.q[j] = motor.q();
            next.sensors.dq[j] = motor.dq();
            next.torque[j] = motor.tau_est();
            valid &= std::isfinite(motor.q()) && std::isfinite(motor.dq());
            if (motor.motorstate())
                next.faulty = int(j);
        }
        next.machine = message.mode_machine();
        next.serial = message.mode_pr() == 0;
        next.received = now();
        if (valid && remote_.update(packet, next.received))
            state_ = next; // otherwise the state goes stale
    }

    std::mutex mutex_;
    State state_;
    uint32_t tick_ = 0;
    Remote remote_;
    ChannelSubscriber<LowState_> states_{"rt/lowstate"};
    ChannelPublisher<LowCmd_> commands_{"rt/lowcmd"};
};

// A Dex1-1 behind Unitree's dex1_1_service. It brakes when no commands arrive.
class Gripper {
  public:
    explicit Gripper(const std::string &side)
        : states_("rt/dex1/" + side + "/state"), commands_("rt/dex1/" + side + "/cmd") {
        states_.InitChannel(
            [this](const void *m) {
                const auto &states = static_cast<const MotorStates_ *>(m)->states();
                if (states.empty() || !std::isfinite(states[0].q()))
                    return;
                std::lock_guard<std::mutex> lock(mutex_);
                q_ = states[0].q();
                received_ = now();
            },
            1);
        commands_.InitChannel();
    }

    // 0 is open, 1 is closed. NaN without a gripper.
    float closedness() {
        std::lock_guard<std::mutex> lock(mutex_);
        return now() - received_ < 0.1 ? float(std::clamp(1 - q_ / kOpen, 0., 1.)) : NAN;
    }

    // Moves the jaw towards a closedness, every 5 ms.
    void step(double target) {
        double q;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            q = q_;
            if (!std::isfinite(target) || now() - received_ > 0.05 || q < -0.2 || q > kOpen + 0.2) {
                command_ = NAN; // no fresh or a wrong state: brake
                return;
            }
        }
        double open = 1 - target;
        if (open < 0.9)
            open -= 1 / 7.; // closes further than predicted, to press on the object
        const double goal = std::clamp(open * kOpen, 0., kOpen - 0.13); // stays off the mechanical stop
        if (std::isnan(command_))
            command_ = q;
        command_ += std::clamp(goal - command_, -0.045, 0.045); // 9 rad/s
        command_ = std::clamp(command_, q - 0.18, q + 0.18);    // limits the force on an object
        MotorCmds_ message;
        message.cmds().resize(1);
        message.cmds()[0].q() = float(command_);
        message.cmds()[0].kp() = 5;
        message.cmds()[0].kd() = 0.05f;
        commands_.Write(message);
    }

  private:
    static constexpr double kOpen = 5.39; // rad
    std::mutex mutex_;
    double q_ = 0, received_ = -1e9, command_ = NAN;
    ChannelSubscriber<MotorStates_> states_;
    ChannelPublisher<MotorCmds_> commands_;
};

// The client on this computer. ../../driver.py has the other end.
class Client {
  public:
    Client() : socket_(listen_udp(19900)), thread_([this] { receive(); }) {}
    ~Client() {
        stop_ = true;
        thread_.join();
        close(socket_);
    }

    Request request() {
        std::lock_guard<std::mutex> lock(mutex_);
        return request_;
    }

    void send(const Machine &machine, double time, const std::array<float, 2> &closedness) {
        Status status{};
        std::memcpy(status.magic, "G1S1", 4);
        status.mode = int32_t(machine.mode());
        status.entry = machine.entry();
        status.problem = machine.problem();
        std::copy(closedness.begin(), closedness.end(), status.grip);
        status.time = time;
        const auto &pelvis = machine.pelvis();
        const double base[]{pelvis.position.x(), pelvis.position.y(), machine.floor(), pelvis.yaw};
        std::copy(std::begin(base), std::end(base), status.base);
        for (size_t h = 0; h < 2; ++h) {
            Eigen::Map<Rows>(status.palms[h]) = machine.palms()[h].affine();
            Eigen::Map<Rows>(status.aim[h]) = machine.aim()[h].affine();
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (address_.sin_port)
            sendto(socket_, &status, sizeof status, 0, reinterpret_cast<sockaddr *>(&address_), sizeof address_);
    }

  private:
    using Rows = Eigen::Matrix<double, 3, 4, Eigen::RowMajor>;
    static constexpr int kMaxPoses = 256;
#pragma pack(push, 1)
    struct Status {
        char magic[4];
        int32_t mode;
        uint32_t entry;
        int32_t problem;
        float grip[2];
        double time, base[4], palms[2][12], aim[2][12]; // x, y, floor and yaw. Poses are the rows of [R | p].
    };
    struct Header {
        char magic[4];
        uint32_t entry;
        int32_t hand, active, count, padding;
        float grip[2];
    };
    struct Point {
        double time, palms[2][12];
    };
#pragma pack(pop)

    void receive() {
        std::vector<char> data(sizeof(Header) + kMaxPoses * sizeof(Point));
        while (!stop_) {
            sockaddr_in from{};
            socklen_t length = sizeof from;
            const ssize_t size = recvfrom(socket_, data.data(), data.size(), 0, reinterpret_cast<sockaddr *>(&from), &length);
            Header header;
            if (size < ssize_t(sizeof header))
                continue;
            std::memcpy(&header, data.data(), sizeof header);
            if (std::memcmp(header.magic, "G1C1", 4) != 0 || header.count < 0 || header.count > kMaxPoses ||
                header.hand < 0 || header.hand > 2 || size != ssize_t(sizeof header + size_t(header.count) * sizeof(Point)))
                continue;
            Request request{header.entry, Hand(header.hand), bool(header.active), {}, {header.grip[0], header.grip[1]}, now()};
            bool valid = header.count > 0;
            for (int i = 0; i < header.count; ++i) {
                Point point;
                std::memcpy(&point, data.data() + sizeof header + size_t(i) * sizeof point, sizeof point);
                valid &= std::isfinite(point.time) && (!i || point.time > request.path.times.back());
                Palms palms;
                for (size_t h = 0; h < 2; ++h) {
                    palms[h] = Pose::Identity();
                    palms[h].affine() = Eigen::Map<Rows>(point.palms[h]);
                    const Eigen::Matrix3d r = palms[h].linear();
                    valid &= palms[h].matrix().allFinite() && (r.transpose() * r).isIdentity(1e-3) && r.determinant() > 0;
                }
                request.path.times.push_back(point.time);
                request.path.poses.push_back(palms);
            }
            if (!valid)
                request.path = {};
            std::lock_guard<std::mutex> lock(mutex_);
            address_ = from;
            request_ = std::move(request);
        }
    }

    int socket_;
    std::atomic<bool> stop_{false};
    std::mutex mutex_;
    sockaddr_in address_{};
    Request request_;
    std::thread thread_;
};

// The program of Unitree that controls the robot after it is switched on.
void release_unitree_controller(bool allowed) {
    unitree::robot::b2::MotionSwitcherClient switcher;
    switcher.SetTimeout(5.0f);
    switcher.Init();
    std::string form, name;
    const auto running = [&] {
        if (switcher.CheckMode(form, name) != 0)
            throw std::runtime_error("The robot does not tell whether Unitree's controller runs");
        return !name.empty();
    };
    if (!running())
        return;
    if (!allowed)
        throw std::runtime_error("Unitree's controller runs. Hang the robot on a gantry, then use --release. The robot "
                                 "goes limp.");
    if (name != "ai")
        throw std::runtime_error("Unitree's controller is in the mode " + name + ", switch it back first");
    if (switcher.ReleaseMode() != 0 || (sleep(1), running()))
        throw std::runtime_error("Unitree's controller did not stop");
}

// Prints what the robot and the odometry report. Sends nothing to the motors.
int observe(Motors &motors, const Robot &robot, const Odometry &odometry) {
    while (!interrupted) {
        sleep(1);
        const State state = motors.state();
        if (!state.fresh()) {
            std::cout << "No state from the robot" << std::endl;
            continue;
        }
        Pelvis pelvis;
        const std::string problem = odometry.read(state.sensors, pelvis);
        const auto ankles = robot.ankles(state.sensors);
        std::printf("machine %d, motor errors: %s, pelvis %.3f m above the ankles\n", state.machine,
                    state.faulty < 0 ? "none" : std::to_string(state.faulty).c_str(), -std::min(ankles[0].z(), ankles[1].z()));
        if (problem.empty())
            std::printf("pelvis x %.3f y %.3f z %.3f m, heading %.1f degrees\n", pelvis.position.x(), pelvis.position.y(),
                        pelvis.position.z(), pelvis.yaw * 180 / M_PI);
        else
            std::printf("odometry: %s\n", problem.c_str());
        std::fflush(stdout);
    }
    return 0;
}

// Joints that should push but do not: the motors are off although they report no error.
bool powerless(const Command &command, const State &state) {
    int count = 0;
    for (size_t j = 0; j < command.q.size(); ++j) {
        const bool linked = j == 4 || j == 5 || j == 10 || j == 11 || j == 13 || j == 14; // two motors move two joints
        count += !linked && std::abs(command.kp[j] * (command.q[j] - state.sensors.q[j])) > 15 &&
                 std::abs(state.torque[j]) < 2;
    }
    return count >= 3;
}

int control(Motors &motors, Machine &machine, Client &client) {
    const double started = now();
    while (!motors.state().fresh()) {
        if (interrupted || now() - started > 5)
            throw std::runtime_error("No state from the robot");
        sleep(0.01);
    }
    if (motors.state().machine != 5)
        throw std::runtime_error("This is not a 29-DoF G1");
    if (motors.state().faulty >= 0)
        throw std::runtime_error("Motor " + std::to_string(motors.state().faulty) + " reports an error");
    std::array<std::unique_ptr<Gripper>, 2> grippers{std::make_unique<Gripper>("left"), std::make_unique<Gripper>("right")};
    std::atomic<bool> stop{false};
    std::exception_ptr problem, controller_problem; // printed after the robot is limp, a terminal can block
    std::mutex mutex;
    Command command;
    std::array<float, 2> grip{NAN, NAN};
    bool damped = true;
    uint64_t stops = 0;      // the presses of L2+B that this command knows
    double measured = now(); // the time of the state behind it

    std::thread controller([&] {
        try {
            for (double due = now(); !stop; sleep(due - now())) {
                const double time = now();
                Remote::Input input;
                const State state = motors.state(&input);
                if (!state.fresh())
                    throw std::runtime_error("No state from the robot for 100 ms");
                input.damp |= state.stop || state.stops != stops;
                const Request request = client.request();
                const std::array<float, 2> closedness{grippers[0]->closedness(), grippers[1]->closedness()};
                const uint32_t entry = machine.entry();
                if (!machine.problem() && request.entry == entry && request.active)
                    for (int h : {kLeft, kRight})
                        if (request.hand != 1 - h && std::isnan(closedness[size_t(h)])) {
                            std::cout << "No state from a gripper" << std::endl;
                            input.pause = true;
                        }
                const Command result = machine.step(state.sensors, input, request, time);
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    command = result;
                    damped = machine.mode() == Mode::kDamping;
                    stops = state.stops;
                    measured = state.received;
                    if (machine.entry() != entry)
                        grip = {NAN, NAN}; // after an interruption the grippers brake
                    else if (machine.accepted())
                        for (int h : {kLeft, kRight})
                            if (request.hand != 1 - h && !std::isnan(request.grip[size_t(h)]))
                                grip[size_t(h)] = request.grip[size_t(h)];
                }
                client.send(machine, state.received, closedness);
                due = std::max(due + kTick, now()); // a late step is not made up for
            }
        } catch (...) {
            controller_problem = std::current_exception();
            stop = true;
        }
    });

    std::cout << "Damping. L2+Up: stand up, R1+X: walk, L2 for 2 s + Down: hands, B: pause the hands\n"
                 "L2+B: damping, A: damping and exit"
              << std::endl;
    const auto damp = [&] {
        Command result{motors.state().sensors.q, {}, {}};
        result.kd.fill(3);
        return result;
    };
    try {
        long tick = 0;
        double faulty_since = INFINITY, powerless_since = INFINITY;
        for (double due = now(); !stop && !interrupted; sleep(due - now())) {
            const State state = motors.state();
            if (state.quit)
                break;
            if (!state.fresh())
                throw std::runtime_error("No state from the robot for 100 ms");
            if (state.machine != 5)
                throw std::runtime_error("The robot changed its type");
            faulty_since = state.faulty < 0 ? INFINITY : std::min(faulty_since, now());
            if (now() - faulty_since > 0.03)
                throw std::runtime_error("Motor " + std::to_string(state.faulty) + " reports an error, power-cycle the robot");
            Command latest;
            bool limp;
            std::array<float, 2> jaws;
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (now() - measured > kMaxAge)
                    throw std::runtime_error("The controller is late by 100 ms");
                latest = command;
                jaws = grip;
                limp = damped || state.stop || state.stops != stops; // L2+B does not wait for the controller
            }
            if (!limp && !state.serial)
                throw std::runtime_error("The robot changed the layout of its ankle and waist joints");
            powerless_since = limp || !powerless(latest, state) ? INFINITY : std::min(powerless_since, now());
            if (now() - powerless_since > 0.05)
                throw std::runtime_error("The motors are off, power-cycle the robot");
            if (!motors.write(limp ? damp() : latest))
                throw std::runtime_error("Cannot send the motor command");
            if (tick++ % 5 == 0)
                for (size_t side = 0; side < 2; ++side)
                    grippers[side]->step(limp ? NAN : jaws[side]);
            due = std::max(due + 0.001, now());
        }
    } catch (...) {
        problem = std::current_exception();
    }
    stop = true;
    for (int i = 0; i < 100; ++i) { // the last command stays with the motors
        motors.write(damp());
        sleep(0.001);
    }
    controller.join();
    if (problem || controller_problem)
        std::rethrow_exception(problem ? problem : controller_problem);
    return 0;
}
} // namespace

int main(int argc, char **argv) {
    std::string network, config;
    const std::string here = G1_ROOT;
    bool watch_only = false, release = false, usage = argc < 3;
    for (int i = 1; i < argc; ++i) {
        const std::string word = argv[i];
        if (word == "--observe")
            watch_only = true;
        else if (word == "--release")
            release = true;
        else if (word[0] == '-')
            usage = true;
        else
            (network.empty() ? network : config) = word;
    }
    if (usage || config.empty()) {
        std::cerr << "g1_robot NETWORK ODOMETRY [--observe | --release]\n"
                     "  NETWORK    interface to the robot, for example eth0\n"
                     "  ODOMETRY   where its sensor sits on the robot, for example config/dlio.conf\n"
                     "  --observe  print the state and the odometry, never command the motors\n"
                     "  --release  stop Unitree's controller first\n";
        return 2;
    }
    std::signal(SIGINT, [](int) { interrupted = 1; });
    std::signal(SIGTERM, [](int) { interrupted = 1; });
    try {
        const Robot robot(here + "/../model/g1.json");
        const Odometry odometry(robot, config);
        unitree::robot::ChannelFactory::Instance()->Init(0, network);
        if (watch_only) {
            Motors motors(true);
            return observe(motors, robot, odometry);
        }
        Machine machine(robot, odometry, here + "/../model/walking.onnx", here + "/../model/g1_whole_body.onnx");
        Client client; // takes its port before anything changes on the robot
        release_unitree_controller(release);
        Motors motors;
        return control(motors, machine, client);
    } catch (const std::exception &problem) {
        std::cerr << "STOP: " << problem.what() << std::endl;
        return 1;
    }
}
