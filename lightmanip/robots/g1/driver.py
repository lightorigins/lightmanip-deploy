"""A real G1. The program g1_robot, see onboard, moves it: it runs the whole-body controller, the motors, the odometry,
the grippers and the remote."""

from ...real import onboard, station
from .hands import TOOL, in_front

STANDING = 1  # a mode in onboard/src/machine.h
USED = {"left": [0], "right": [1], "both": [0, 1]}


class Station(onboard.Onboard):
    BEFORE = "Start g1_robot on this computer and let the robot walk (R1+X). Press Enter to connect. "
    PROGRAM, PORT, MARK, TOOL, HANDS = "g1_robot", 19900, b"G1", TOOL, 3
    PROBLEMS = {
        1: "The odometry is lost",
        2: "The controller stopped following the hands. Walk (R1+X), then enter the hands mode again",
        3: "Entering the hands mode",
    }
    GRIPPER = "Does dex1_1_service run?"
    in_front = staticmethod(in_front)

    @staticmethod
    def layout(config):
        if config["hands"] == "both":
            return station.Station.layout(config)
        return ("top", "left") if "top" in config["cameras"] else ("left",), ["single"]

    def hands_in_use(self, config):
        return USED[config["hands"]]

    def open_cameras(self, settings):
        if len(self.used) == 1:  # the API calls the camera of a single hand left, whichever hand it is
            settings = {**settings, "left": settings[("left", "right")[self.used[0]]]}
        super().open_cameras(settings)

    def advice(self, mode):
        if mode <= STANDING:
            return "Let the robot stand (L2+Up) and walk (R1+X) first"
        return "Hold L2 for 2 s, then press Down for the hands mode"
