// Runs the AS2: legs at 1 kHz, the arm at 200 Hz, the controller at 50 Hz, the gripper and a UDP port for the client.
// The part for the legs follows Unitree's low-level examples.
#include "link.h"
#include "piper.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iostream>
#include <linux/can.h>
#include <linux/can/raw.h>
#include <memory>
#include <mutex>
#include <net/if.h>
#include <onnxruntime_cxx_api.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>
#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

double as2::now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

using namespace as2;
using unitree::robot::ChannelPublisher;
using unitree::robot::ChannelSubscriber;
using unitree_hg::msg::dds_::LowCmd_;
using unitree_hg::msg::dds_::LowState_;

namespace {
constexpr double kMaxAge = 0.1; // seconds, for the state of the robot and the result of the controller
constexpr std::array<size_t, 4> kSlots{3, 0, 9, 6}; // of our legs among Unitree's motors: right comes before left

volatile std::sig_atomic_t interrupted = 0;

void sleep(double seconds) { std::this_thread::sleep_for(std::chrono::duration<double>(seconds)); }
size_t motor(size_t joint) { return kSlots[joint / 3] + joint % 3; }

template <typename Message> uint32_t crc_of(const Message &message) {
    uint32_t crc = 0xffffffff;
    for (size_t i = 0; i < sizeof message / 4 - 1; ++i) {
        uint32_t word;
        std::memcpy(&word, reinterpret_cast<const char *>(&message) + 4 * i, 4);
        for (uint32_t bit = 0x80000000; bit; bit >>= 1) {
            crc = crc & 0x80000000 ? crc << 1 ^ 0x04c11db7 : crc << 1;
            if (word & bit)
                crc ^= 0x04c11db7;
        }
    }
    return crc;
}

class Arm {
  public:
    Arm(const std::string &network, const Drives &drives) : piper_(drives), socket_(socket(PF_CAN, SOCK_RAW, CAN_RAW)) {
        ifreq request{};
        std::strncpy(request.ifr_name, network.c_str(), IFNAMSIZ - 1);
        sockaddr_can address{};
        address.can_family = AF_CAN;
        const timeval timeout{0, 100000};
        setsockopt(socket_, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout);
        if (ioctl(socket_, SIOCGIFINDEX, &request) != 0)
            throw std::runtime_error("No CAN network " + network);
        address.can_ifindex = request.ifr_ifindex;
        if (bind(socket_, reinterpret_cast<sockaddr *>(&address), sizeof address) != 0)
            throw std::runtime_error("Cannot use the CAN network " + network);
        thread_ = std::thread([this] { receive(); });
    }
    ~Arm() {
        stop_ = true;
        thread_.join();
        close(socket_);
    }

    void send(const Message &message) {
        can_frame frame{};
        frame.can_id = message.id;
        frame.can_dlc = 8;
        std::copy(message.data.begin(), message.data.end(), frame.data);
        if (write(socket_, &frame, sizeof frame) != sizeof frame)
            throw std::runtime_error("Cannot send to the arm");
    }

    Piper state() {
        std::lock_guard<std::mutex> lock(mutex_);
        return piper_;
    }

    // Asks for the firmware, whose version tells how the arm understands its messages.
    std::string firmware() {
        send(Piper::ask_firmware());
        for (int i = 0; i < 100 && state().firmware().empty(); ++i)
            sleep(0.01);
        const std::string version = state().firmware();
        int a = 0, b = 0, c = 0;
        if (std::sscanf(version.c_str(), "S-V%d.%d-%d", &a, &b, &c) != 3)
            throw std::runtime_error("The arm does not answer. Is it switched on, and the CAN network up at 1 Mbit/s?");
        if (std::array{a, b, c} < std::array{1, 8, 8})
            throw std::runtime_error("The arm has the firmware " + version + ", this needs S-V1.8-8 or later");
        return version;
    }

    // Moves the joints, every 5 ms. The motors stay on from the first command on: without power the arm drops.
    void step(const Command &command) {
        if (!command.arm)
            return;
        if (ticks_ < 400 && ticks_ % 10 == 0) // for 2 s
            send(Piper::enable());
        ++ticks_;
        send(Piper::mode());
        for (size_t i = 0; i < 6; ++i) {
            const size_t j = kLegs + i;
            send(piper_.target(i, command.q[j], command.kp[j], command.kd[j]));
        }
    }

    // Moves the gripper, every 20 ms. It keeps its last target.
    void grip(double closedness) {
        if (std::isfinite(closedness) && std::isfinite(state().closedness(now())))
            send(Piper::grip(closedness));
    }

  private:
    void receive() {
        while (!stop_) {
            can_frame frame;
            if (read(socket_, &frame, sizeof frame) != sizeof frame || frame.can_dlc != 8)
                continue;
            Message message{frame.can_id, {}};
            std::copy_n(frame.data, 8, message.data.begin());
            std::lock_guard<std::mutex> lock(mutex_);
            piper_.read(message, now());
        }
    }

    std::mutex mutex_;
    Piper piper_;
    int socket_;
    long ticks_ = 0;
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

struct State {
    Sensors sensors;
    uint8_t machine = 0;
    bool arm = false; // whether the joints of the arm are up to date
    bool stop = false;
    uint64_t stops = 0, count = 0; // how often L2+B was pressed, and how many states came
    bool fresh() const { return now() - sensors.time < kMaxAge; }
};

class Motors {
  public:
    Motors(Arm &arm, const Robot &robot, bool watch_only = false) : arm_(arm), odometry_(robot) {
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

    // Whether the world stays where it is, or moves along with the robot.
    void fix_world(bool fixed) {
        std::lock_guard<std::mutex> lock(mutex_);
        fixed ? odometry_.start() : odometry_.stop();
    }

    bool write(const Command &command, uint8_t machine) {
        LowCmd_ message{};
        message.mode_pr() = 0;
        message.mode_machine() = machine;
        for (size_t j = 0; j < kLegs; ++j) {
            auto &m = message.motor_cmd()[motor(j)];
            m.mode() = 1;
            m.q() = float(command.q[j]);
            m.kp() = float(command.kp[j]);
            m.kd() = float(command.kd[j]);
        }
        message.crc() = crc_of(message);
        return commands_.Write(message);
    }

  private:
    void receive(const LowState_ &message) {
        if (message.crc() != crc_of(message))
            return;
        const double time = now();
        const Piper piper = arm_.state();
        std::lock_guard<std::mutex> lock(mutex_);
        const auto &packet = message.wireless_remote();
        const bool stop = Remote::stop(packet); // counts even if the rest of the state is not usable
        state_.stops += stop && !state_.stop;
        state_.stop = stop;

        State next = state_;
        Sensors &s = next.sensors;
        const auto &imu = message.imu_state();
        const auto &q = imu.quaternion();
        s.time = time;
        s.imu = Eigen::Quaterniond(q[0], q[1], q[2], q[3]);
        s.gyro = Eigen::Vector3f(imu.gyroscope().data()).cast<double>();
        s.accel = Eigen::Vector3f(imu.accelerometer().data()).cast<double>();
        bool valid = std::abs(s.imu.norm() - 1) < 0.1 && s.gyro.allFinite() && s.accel.allFinite();
        s.imu.normalize();
        for (size_t j = 0; j < kLegs; ++j) {
            const auto &m = message.motor_state()[motor(j)];
            s.q[j] = m.q(), s.dq[j] = m.dq(), s.torque[j] = m.tau_est();
            valid &= std::isfinite(m.q()) && std::isfinite(m.dq()) && std::isfinite(m.tau_est());
        }
        std::copy(piper.q.begin(), piper.q.end(), s.q.begin() + kLegs);
        std::copy(piper.dq.begin(), piper.dq.end(), s.dq.begin() + kLegs);
        next.arm = piper.fresh(time);
        next.machine = message.mode_machine();
        ++next.count;
        if (!valid || !remote_.update(packet))
            return; // the state goes stale
        try {
            odometry_.update(s);
        } catch (const std::exception &) {
            return;
        }
        state_ = next;
    }

    Arm &arm_;
    std::mutex mutex_;
    State state_;
    Remote remote_;
    Odometry odometry_;
    ChannelSubscriber<LowState_> states_{"rt/lowstate"};
    ChannelPublisher<LowCmd_> commands_{"rt/lowcmd"};
};

Policy load_policy(const std::string &path, const std::string &json) {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "as2");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    const auto session = std::make_shared<Ort::Session>(env, path.c_str(), options);
    const auto infer = [session](const std::vector<float> &input) {
        static const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const std::array<int64_t, 2> shape{1, int64_t(input.size())};
        const auto values = Ort::Value::CreateTensor<float>(memory, const_cast<float *>(input.data()), input.size(),
                                                           shape.data(), shape.size());
        const char *name = "obs", *result = "actions";
        const auto output = session->Run(Ort::RunOptions{nullptr}, &name, &values, 1, &result, 1);
        const float *data = output[0].GetTensorData<float>();
        return std::vector<float>(data, data + output[0].GetTensorTypeAndShapeInfo().GetElementCount());
    };
    for (int i = 0; i < 10; ++i) // the first inferences are slow
        infer(std::vector<float>(3081, 0.f));
    return Policy(json, infer);
}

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
        throw std::runtime_error("Unitree's controller runs. Let the robot lie down with it, then use --release. The "
                                 "legs go limp.");
    if (switcher.ReleaseMode() != 0)
        throw std::runtime_error("Unitree's controller did not stop");
    for (double started = now(); running(); sleep(0.02))
        if (now() - started > 10)
            throw std::runtime_error("Unitree's controller did not stop");
}

// Prints what the robot and the arm report. Moves nothing.
int observe(Motors &motors, Arm &arm, const Robot &robot) {
    uint64_t count = motors.state().count;
    while (!interrupted) {
        sleep(1);
        const State state = motors.state();
        if (!state.fresh()) {
            std::cout << "No state from the robot" << std::endl;
            continue;
        }
        const Pose hand = state.sensors.body * robot.hand(state.sensors.q);
        const Eigen::Vector3d p = hand.translation(), x = hand.linear().col(0);
        std::printf("%d states/s, body %.3f m above the floor, arm %s, gripper %.2f\n", int(state.count - count),
                    state.sensors.body.translation().z(), state.arm ? "answers" : "SILENT", arm.state().closedness(now()));
        std::printf("fingertips %.3f m ahead, %.3f m to the left, %.3f m high, pointing %.0f degrees down\n", p.x(), p.y(),
                    p.z(), -std::asin(std::clamp(x.z(), -1., 1.)) * 180 / M_PI);
        std::fflush(stdout);
        count = state.count;
    }
    return 0;
}

int control(Motors &motors, Arm &arm, Machine &machine, Link &link) {
    if (!motors.state().fresh())
        throw std::runtime_error("No state from the robot");
    if (!motors.state().arm)
        throw std::runtime_error("No state from the arm");
    std::atomic<bool> stop{false};
    std::exception_ptr problem, controller_problem; // printed after the robot is limp, a terminal can block
    std::mutex mutex;
    Command command;
    double grip = NAN;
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
                const Request request = link.request();
                const double closedness = arm.state().closedness(time);
                const uint32_t entry = machine.entry();
                if (!state.arm)
                    machine.stop("No state from the arm", state.sensors.q);
                if (interrupted && machine.mode() == Mode::kDamping)
                    break;
                if (interrupted && machine.mode() != Mode::kLie)
                    machine.lie_down(time);
                if (machine.mode() == Mode::kHands && request.active && request.entry == entry && std::isnan(closedness)) {
                    std::cout << "No state from the gripper" << std::endl;
                    input.pause = true;
                }
                const Command result = machine.step(state.sensors, input, request, time);
                motors.fix_world(machine.mode() == Mode::kReach || machine.mode() == Mode::kHands);
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    command = result;
                    damped = machine.mode() == Mode::kDamping;
                    stops = state.stops;
                    measured = state.sensors.time;
                    if (machine.accepted() && !std::isnan(request.grip))
                        grip = request.grip;
                }
                link.send(machine, state.sensors.time, closedness);
                due = std::max(due + kTick, now()); // a late step is not made up for
            }
        } catch (...) {
            controller_problem = std::current_exception();
        }
        stop = true;
    });

    std::cout << "Damping. L2+Up: stand up, R1+X: hands, L2+Down: one step back, B: pause the hand\n"
                 "L2+B: damping, Ctrl+C: lie down and exit"
              << std::endl;
    const auto limp = [&](Command result) { // the arm keeps its last target
        std::copy_n(motors.state().sensors.q.begin(), kLegs, result.q.begin());
        std::fill_n(result.kp.begin(), kLegs, 0.);
        std::fill_n(result.kd.begin(), kLegs, 2.);
        return result;
    };
    Command latest;
    try {
        long tick = 0;
        for (double due = now(); !stop && interrupted < 2; sleep(due - now())) {
            const State state = motors.state();
            if (!state.fresh())
                throw std::runtime_error("No state from the robot for 100 ms");
            bool damp;
            double jaw;
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (now() - measured > kMaxAge)
                    throw std::runtime_error("The controller is late by 100 ms");
                latest = command;
                jaw = grip;
                damp = damped || state.stop || state.stops != stops; // L2+B does not wait for the controller
            }
            if (!motors.write(damp ? limp(latest) : latest, state.machine))
                throw std::runtime_error("Cannot send the motor command");
            if (tick % 5 == 0)
                arm.step(latest);
            if (tick % 20 == 2)
                arm.grip(jaw);
            ++tick;
            due = std::max(due + 0.001, now());
        }
    } catch (...) {
        problem = std::current_exception();
    }
    stop = true;
    for (int i = 0; i < 100; ++i) { // the last command stays with the motors
        motors.write(limp(latest), motors.state().machine);
        sleep(0.001);
    }
    controller.join();
    if (problem || controller_problem)
        std::rethrow_exception(problem ? problem : controller_problem);
    return 0;
}
} // namespace

int main(int argc, char **argv) {
    std::string network, can;
    const std::string here = AS2_ROOT;
    bool watch_only = false, release = false, usage = false;
    for (int i = 1; i < argc; ++i) {
        const std::string word = argv[i];
        if (word == "--observe")
            watch_only = true;
        else if (word == "--release")
            release = true;
        else if (word[0] == '-')
            usage = true;
        else
            (network.empty() ? network : can) = word;
    }
    if (usage || can.empty()) {
        std::cerr << "as2_robot NETWORK CAN [--observe | --release]\n"
                     "  NETWORK    interface to the robot, for example eth0\n"
                     "  CAN        interface to the arm, for example can0\n"
                     "  --observe  print the state of the robot and the arm, never move them\n"
                     "  --release  stop Unitree's controller first\n";
        return 2;
    }
    std::signal(SIGINT, [](int) { interrupted = interrupted + 1; });
    std::signal(SIGTERM, [](int) { interrupted = interrupted + 1; });
    try {
        const std::string json = here + "/../model/as2.json";
        const Robot robot(json);
        Arm arm(can, Drives(here + "/config/piper.conf"));
        std::cout << "Arm with the firmware " << arm.firmware() << std::endl;
        unitree::robot::ChannelFactory::Instance()->Init(0, network);
        if (watch_only) {
            Motors motors(arm, robot, true);
            return observe(motors, arm, robot);
        }
        Machine machine(robot, load_policy(here + "/../model/as2_policy.onnx", json));
        Link link; // takes its port before anything changes on the robot
        release_unitree_controller(release);
        Motors motors(arm, robot);
        return control(motors, arm, machine, link);
    } catch (const std::exception &problem) {
        std::cerr << "STOP: " << problem.what() << std::endl;
        return 1;
    }
}
