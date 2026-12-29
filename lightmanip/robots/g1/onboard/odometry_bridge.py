"""Sends a nav_msgs/Odometry topic to the g1_robot program. Needs ROS 2, run it on the same computer.

python3 odometry_bridge.py TOPIC
"""

import socket
import struct
import sys
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions

PACKET = struct.Struct("<4sIdq7d")


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("g1_odometry_bridge")
    out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    last = [0]

    def forward(message):
        received = time.monotonic()
        stamp = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
        if stamp == last[0]:
            return
        last[0] = stamp
        p, q = message.pose.pose.position, message.pose.pose.orientation
        out.sendto(PACKET.pack(b"ODM1", 0, received, stamp, p.x, p.y, p.z, q.x, q.y, q.z, q.w), ("127.0.0.1", 19870))

    # Only the latest pose counts. Best effort also receives from reliable publishers.
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    node.create_subscription(Odometry, sys.argv[1], forward, qos)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        while True:
            executor.spin_once(0.1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main()
