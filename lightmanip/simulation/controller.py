"""What moves the simulated robots.

Controller moves arms on a fixed base. Inverse kinematics gives the joint angles for each row of targets. 400 times a
second the controller follows a smooth curve through them. Its command has a position gain, a velocity gain that keeps
the damping ratio near 0.9 in every pose, compensation of gravity, and feed-forward of the torque that the curve's
acceleration and velocity need. All dynamics come from the robot's own model. Units are N m, rad and s.

WholeBodyController is the base for robots that bring their hands to the targets in a way of their own.
"""

import mujoco
import numpy as np

from ..hands import Hands, poses, values
from ..motion import LOOK_AHEAD, Curve

DAMPING_RATIO = 0.9


class Controller:
    """Moves all arms. Arrays have one line for each arm and one column for each joint.

    A robot that moves in another way has its own class with these two constants and all methods without an underscore.
    """

    RATE = 400  # cycles a second, each with one step of physics
    SETTLE = 1  # seconds until the robot is ready to begin

    def __init__(self, robot, kinematics):
        self.ik, self.missed = kinematics, 0
        self.motors = np.array([[kinematics.model.actuator(name).id for name in arm.joints] for arm in robot.arms])
        # The robot alone, without anything that it carries. It has the same joints in the same order.
        self.model = robot.model().compile()
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = kinematics.home[: self.model.nq]
        self.qpos, self.dofs = kinematics.qpos, kinematics.dofs
        self.stiffness = np.array([arm.stiffness for arm in robot.arms], float)
        self.time, self.position = 0.0, kinematics.home[self.qpos]
        self.goal = self.position.copy()  # for the last row
        self.stop()

    def begin(self, state):
        """Where the next chunk starts, from the measured state: there."""
        return state

    def follow(self, rows, interval):
        """Takes a row of targets and the rows after it, interval seconds apart: an array of rows x arms x 10."""
        curves = []
        for arm, curve in enumerate(self.curves):
            joints, goals = self.goal[arm], []
            for target in rows[: 1 + LOOK_AHEAD, arm]:
                joints, miss, _ = self.ik.solve(arm, joints, target)
                self.missed += not goals and miss > 0.02  # meters
                goals.append(joints)
            self.goal[arm] = goals[0]
            curves.append(curve.onward(self.time, goals, interval))
        self.curves = curves  # at once, as the physics runs in another thread

    def stop(self):
        """The arms stay where the command is now."""
        self.curves = [Curve(self.time, position[None].copy()) for position in self.position]

    def cycle(self, data):
        """Commands the motors for the next step of physics.

        A motor's torque is command - stiffness * angle - damping * velocity.
        """
        self.time += 1 / self.RATE
        self.position, velocity, acceleration = np.array([curve.at(self.time) for curve in self.curves]).swapaxes(0, 1)
        inertia, forward = self._dynamics(self.position, velocity, acceleration)
        damping = 2 * DAMPING_RATIO * np.sqrt(self.stiffness * inertia)
        command = self.stiffness * self.position + damping * velocity + forward
        data.ctrl[self.motors] = command + self._gravity(data.qpos[self.qpos])
        self.ik.model.actuator_biasprm[self.motors, 2] = -damping

    def _gravity(self, position):
        """The torques that hold the arms' own weight."""
        self.data.qpos[self.qpos], self.data.qvel[:] = position, 0
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        return self._inverse(0)

    def _inverse(self, with_acceleration):
        torque = np.zeros(self.model.nv)
        mujoco.mj_comVel(self.model, self.data)
        mujoco.mj_rne(self.model, self.data, with_acceleration, torque)
        return torque[self.dofs]

    def _dynamics(self, position, velocity, acceleration):
        """Each joint's inertia in a pose, and the torques that the velocity and the acceleration need there."""
        gravity, matrix = self._gravity(position), np.zeros((self.model.nv, self.model.nv))
        mujoco.mj_crb(self.model, self.data)
        mujoco.mj_fullM(self.model, self.data, matrix)
        self.data.qvel[self.dofs], self.data.qacc[self.dofs] = velocity, acceleration
        return matrix.diagonal()[self.dofs], self._inverse(1) - gravity


class WholeBodyController:
    """Keeps the path of the hands. A subclass has RATE and SETTLE too, and moves the body along the path in cycle."""

    def __init__(self, robot, kinematics):
        self.cycles, joints = 0, np.empty((len(robot.arms), 0))
        home = [np.hstack([position, *axes[:, :2].T]) for position, axes in kinematics.hands(joints)]
        self.hands = Hands(0, poses(np.array(home)))

    @property
    def time(self):
        return self.cycles / self.RATE

    @property
    def missed(self):
        """How often a chunk had to start at the measured hand, because that was too far from its target."""
        return self.hands.slips

    def check(self):
        """Raises an error if the robot cannot go on."""

    def begin(self, state):
        self.check()
        state = np.reshape(state, (-1, 10))
        tcps = self.hands.begin(poses(state))
        return np.column_stack([values(tcps), state[:, 9]]).ravel().tolist()

    def follow(self, rows, interval):
        self.check()
        self.hands.follow(self.time, rows, interval)

    def stop(self):
        self.hands.rest(self.time)
