// The other end of ../../driver.py: takes the path of the hand on a UDP port of this computer, and tells where it is.
#pragma once

#include "machine.h"

#include <atomic>
#include <mutex>
#include <netinet/in.h>
#include <thread>

namespace as2 {
constexpr int kPort = 19910;

class Link {
  public:
    Link();
    ~Link();
    Request request();
    // time is that of the state behind the machine's last step, closedness that of the gripper or NaN.
    void send(const Machine &machine, double time, double closedness);

  private:
    void receive();
    int socket_;
    std::atomic<bool> stop_{false};
    std::mutex mutex_;
    sockaddr_in address_{};
    Request request_;
    std::thread thread_;
};
} // namespace as2
