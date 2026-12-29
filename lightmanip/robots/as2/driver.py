"""A real AS2 with its PiPER arm. The program as2_robot, see onboard, moves it: it runs the whole-body controller, the
legs, the arm with its gripper, the odometry and the remote."""

import numpy as np

from ...hands import pose
from ...real import onboard
from . import model

LYING = 1  # a mode in onboard/src/machine.h


def in_front(x, y, z, down):
    """The TCP x ahead of the robot, y to its left and z above the floor, pointing so many degrees down."""
    c, s = np.cos(np.radians(down)), np.sin(np.radians(down))
    return pose([[c, 0, s], [0, 1, 0], [-s, 0, c]], [x, y, z])[None]


class Station(onboard.Onboard):
    BEFORE = "Start as2_robot on this computer and let the robot reach out (R1+X). Press Enter to connect. "
    PROGRAM, PORT, MARK, HANDS = "as2_robot", 19910, b"A2", 4
    TOOL = pose(np.eye(3), model().site("single_tcp").pos)[None]
    PROBLEMS = {1: "Entering the hands mode"}
    GRIPPER = "Is it connected to the arm, and was its zero set?"
    in_front = staticmethod(in_front)

    def advice(self, mode):
        if mode <= LYING:
            return "Let the robot stand (L2+Up) and reach out (R1+X) first"
        return "Press R1+X for the hands mode"
