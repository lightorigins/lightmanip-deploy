#include "piper.h"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace as2 {
namespace {
constexpr double kDegree = M_PI / 180;
constexpr double kOpen = 0.1;   // meters between the open fingers
constexpr double kForce = 0.9;  // of the gripper, in its own unit
constexpr std::array<double, 6> kLow{-2.618, 0, -2.967, -1.745, -1.222, -2.967}, kHigh{2.618, 3.1416, 0, 1.745, 1.222, 2.967};

// The nearest of the values that fit into so many bits.
uint32_t pack(double value, double low, double high, int bits) {
    const double steps = (1 << bits) - 1;
    return uint32_t(std::lround(std::clamp((value - low) / (high - low), 0., 1.) * steps));
}
int32_t big_endian(const uint8_t *data, int bytes) {
    uint32_t value = 0;
    for (int i = 0; i < bytes; ++i)
        value = value << 8 | data[i];
    return bytes == 2 ? int16_t(value) : int32_t(value);
}
} // namespace

Drives::Drives(const std::string &config) {
    std::ifstream file(config);
    if (!file)
        throw std::runtime_error(config + " is missing. Copy piper.conf.example and fill in what you measured");
    int found = 0;
    for (std::string line, key; std::getline(file, line);) {
        std::istringstream words(line.substr(0, line.find('#')));
        if (!(words >> key))
            continue;
        auto &values = key == "stiffness" ? stiffness : key == "damping" ? damping : throw std::runtime_error(config + ": " + key);
        for (double &value : values)
            if (!(words >> value) || value <= 0)
                throw std::runtime_error(config + ": " + key + " needs six positive numbers");
        ++found;
    }
    if (found != 2)
        throw std::runtime_error(config + " needs stiffness and damping");
}

Message Piper::ask_firmware() { return {0x4AF, {1}}; }
Message Piper::enable() { return {0x471, {7, 2}}; } // all motors
Message Piper::mode() { return {0x151, {1, 6, 50, 0xAD}}; } // each joint with a target and gains of its own

Message Piper::target(size_t joint, double q, double kp, double kd) const {
    if (!std::isfinite(q) || !std::isfinite(kp) || !std::isfinite(kd))
        throw std::runtime_error("A target of the arm is not finite");
    const uint32_t p = pack(std::clamp(q, kLow[joint], kHigh[joint]), -12.5, 12.5, 16);
    const uint32_t v = pack(0, -45, 45, 12), t = pack(0, -16, 16, 12); // no speed and no torque of its own
    const uint32_t k = pack(kp / drives_.stiffness[joint], 0, 500, 12), d = pack(kd / drives_.damping[joint], -5, 5, 12);
    return {uint32_t(0x15A + joint),
            {uint8_t(p >> 8), uint8_t(p), uint8_t(v >> 4), uint8_t(v << 4 | k >> 8), uint8_t(k), uint8_t(d >> 4),
             uint8_t(d << 4 | t >> 8), uint8_t(t)}};
}

Message Piper::grip(double closedness) {
    const auto width = uint32_t(std::lround((1 - std::clamp(closedness, 0., 1.)) * kOpen * 1e6));
    const auto force = uint32_t(std::lround(kForce * 1e3));
    return {0x159, {uint8_t(width >> 24), uint8_t(width >> 16), uint8_t(width >> 8), uint8_t(width), uint8_t(force >> 8),
                    uint8_t(force), 1, 0}};
}

void Piper::read(const Message &message, double time) {
    const uint8_t *data = message.data.data();
    if (message.id >= 0x2A5 && message.id <= 0x2A7) {
        for (size_t i = 0; i < 2; ++i) {
            const size_t j = 2 * (message.id - 0x2A5) + i;
            q[j] = big_endian(data + 4 * i, 4) * 1e-3 * kDegree;
            q_time_[j] = time;
        }
    } else if (message.id >= 0x251 && message.id <= 0x256) {
        dq[message.id - 0x251] = big_endian(data, 2) * 1e-3;
        dq_time_[message.id - 0x251] = time;
    } else if (message.id == 0x2A8) {
        width_ = big_endian(data, 4) * 1e-6;
        fault_ = data[6] & 0x3F || data[7]; // voltage, temperature, current, sensor or driver, or not in width mode
        width_time_ = time;
    } else if (message.id == 0x4AF && text_.size() < 512)
        text_.append(message.data.begin(), message.data.end());
}

bool Piper::fresh(double time) const {
    const auto old = [&](double then) { return time - then > 0.05; };
    return std::none_of(q_time_.begin(), q_time_.end(), old) && std::none_of(dq_time_.begin(), dq_time_.end(), old);
}

double Piper::closedness(double time) const {
    return fault_ || time - width_time_ > 0.5 ? NAN : std::clamp(1 - width_ / kOpen, 0., 1.);
}

std::string Piper::firmware() const {
    const auto at = text_.find("S-V");
    return at == std::string::npos || at + 8 > text_.size() ? "" : text_.substr(at, 8);
}
} // namespace as2
