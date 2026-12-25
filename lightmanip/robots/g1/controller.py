"""Moves the simulated G1 like the program on the real one: the whole-body controller runs 50 times a second."""

import math

from ...simulation.controller import WholeBodyController
from .hands import BODY, in_front, to_palms
from .whole_body import DT, Sensors, WholeBody, matrix

START = 0.304, -0.216, 0.808, 0.9819, 0.0133, 0.1886, 0.0061  # the right palm where a task begins, see in_front
DELAY = 0.01  # seconds from a command to the motors
FALLEN = 0.3  # meters: how high the pelvis is above the floor even when the robot kneels


class Controller(WholeBodyController):
    RATE = 1000  # steps of physics a second
    SETTLE = 5  # seconds in which the robot brings its hands to the start pose

    def __init__(self, robot, kinematics):
        super().__init__(robot, kinematics)
        self.body, self.height = WholeBody(), 1
        self.body.warm_up()
        model = kinematics.model
        self.motors = [model.actuator(name).id for name in BODY["joints"]]
        joints = model.actuator_trnid[self.motors, 0]
        self.qpos, self.dofs = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        self.hands.glide(0.5, in_front(*START), speed=0.25)

    def check(self):
        if self.body.tripped:
            raise RuntimeError("The controller has stopped following the hands. The robot stands still")
        if self.height < FALLEN:
            raise RuntimeError("The robot fell")

    def cycle(self, data):
        phase = self.cycles % round(DT * self.RATE)
        if phase == 0:
            now, self.height = self.time, data.qpos[2]
            self.targets = self.body.step(
                self._sensors(data), lambda ahead: to_palms(self.hands.at(now + ahead)), self.hands.active
            )
        if phase == round(DELAY * self.RATE):
            data.ctrl[self.motors] = self.targets
        self.cycles += 1

    def _sensors(self, data):
        turn = matrix(data.qpos[3:7])
        yaw = math.atan2(turn[1, 0], turn[0, 0])
        joints, speeds = data.qpos[self.qpos], data.qvel[self.dofs]
        return Sensors(joints, speeds, data.qpos[3:7], data.qvel[3:6], data.qpos[:3].copy(), yaw)
