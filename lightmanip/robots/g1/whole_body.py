"""Whole-body controller for the 29-DoF Unitree G1. Hand targets in, joint targets out, at 50 Hz.

One ONNX file is the controller. This file builds its inputs and carries its state from one tick to the next.
onboard/src/controller.cpp does the same on the robot.
"""

import math
from collections import deque

import numpy as np

from ...hands import pose
from .hands import BODY, LEFT, MODEL, RIGHT

WEIGHTS = MODEL / "g1_whole_body.onnx"
DT = 0.02

# When the controller looks up the hand targets, in seconds from now.
AHEAD = np.r_[0, DT * np.arange(1, 22, 2), 0.1 * np.arange(1, 11)]
HISTORY = np.arange(50, -1, -5)  # ticks ago
ACTIVE, STANDING, TRIPPED = 0, 1, 2


def matrix(quaternion):
    """The rotation matrix of a quaternion in w, x, y, z order."""
    w, x, y, z = np.asarray(quaternion, float) / np.linalg.norm(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def about_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class Sensors:
    """One tick of measurements. Joints are in Unitree motor order.

    imu is the pelvis quaternion (w, x, y, z) and gyro its body rates. position and yaw are the
    pelvis in the fixed world frame of your odometry, the frame of the hand targets.
    """

    def __init__(self, q, dq, imu, gyro, position, yaw):
        self.q, self.dq = np.asarray(q, float), np.asarray(dq, float)
        self.gyro, self.position, self.yaw = np.asarray(gyro, float), np.asarray(position, float), yaw
        self.heading = about_z(yaw)
        imu = matrix(imu)
        self.tilt = about_z(-math.atan2(imu[1, 0], imu[0, 0])) @ imu  # the IMU without its heading


class WholeBody:
    def __init__(self):
        import onnxruntime  # only who moves a G1 has to wait for it

        self.scale, self.stand, self.palm = (np.array(BODY[key]) for key in ("action_scale", "stand", "palm_in_wrist"))
        self.links = []
        for link in BODY["links"]:
            x, y, z = link["axis"]
            cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            offset = pose(matrix(link["quat"]), link["pos"])
            self.links.append((link["parent"], link["joint"], offset, cross, cross @ cross))
        if WEIGHTS.stat().st_size < 1000:
            raise RuntimeError(f"{WEIGHTS.name} is only a pointer. Install Git LFS, then run: git lfs pull")
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(WEIGHTS, options, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self):
        """Call before the first tick and after every stop. The only way out of a trip."""
        self.state = np.zeros((1, 89))
        self.action = np.zeros(29, np.float32)
        self.frames, self.past = deque(maxlen=10), deque(maxlen=51)
        self.last_ankles = self.carried = None
        self.active = self.tripped = False

    def warm_up(self):
        """The first inferences are slow."""
        still = Sensors(self.stand, np.zeros(29), [1, 0, 0, 0], np.zeros(3), np.zeros(3), 0)
        for _ in range(10):
            self.step(still, lambda ahead: np.tile(np.eye(4), (len(ahead), 2, 1, 1)))
        self.reset()

    def forward(self, base, q):
        """World poses of the links, from the pose of the pelvis."""
        poses = []
        for parent, joint, offset, cross, square in self.links:
            link = base if parent < 0 else poses[parent] @ offset
            if joint >= 0:
                turn = np.eye(4)
                turn[:3, :3] += math.sin(q[joint]) * cross + (1 - math.cos(q[joint])) * square
                link = link @ turn
            poses.append(link)
        return poses

    def palms(self, sensors):
        """Measured palm poses [2, 4, 4] in the world. The hand targets are poses of this frame."""
        links = self.forward(pose(sensors.heading @ sensors.tilt, sensors.position), sensors.q)
        palms = np.stack([links[i] for i in BODY["wrists"]])
        palms[:, :3, 3] += np.einsum("hij,hj->hi", palms[:, :3, :3], self.palm)
        return palms

    def step(self, sensors, target, active=True, hand=None):
        """One 20 ms tick. Returns the 29 joint position targets for the gains kp and kd in g1.json.

        target(seconds) gives the palm poses [n, 2, 4, 4] (left, right) that many seconds from now.
        active lets the pelvis move to reach them. Otherwise the robot stands still. With hand set
        to LEFT or RIGHT the other hand keeps its place relative to the pelvis.
        """
        s = sensors
        plan = np.array(target(AHEAD))
        base = pose(s.heading, s.position)
        if hand is not None:
            idle = 1 - hand
            if self.carried is None:
                self.carried = np.linalg.inv(base) @ plan[0, idle]
            plan[1:, idle] = base @ self.carried
        self.past.append(plan[0])

        palms = self.palms(s)
        goals = np.zeros((11, 28), np.float32)  # the first four columns stay zero
        for h in (LEFT, RIGHT):
            aim = plan[1:12, h]
            goals[:, 4 + 3 * h : 7 + 3 * h] = (aim[:, :3, 3] - palms[h, :3, 3]) @ s.heading
            goals[:, 10 + 6 * h : 16 + 6 * h] = (palms[h, :3, :3].T @ aim[:, :3, :2]).reshape(11, 6)
        frame = np.r_[s.q, s.dq, s.gyro, -s.tilt[2], self.action].astype(np.float32)
        while len(self.frames) < 9:
            self.frames.append(frame)
        self.frames.append(frame)
        terms = np.split(np.stack(self.frames), [29, 58, 61, 64], axis=1)
        observation = np.concatenate([goals.ravel(), *(term.ravel() for term in terms)])

        starting = active and not self.active
        self.active = active
        if starting:
            self.last_ankles = None
            if not self.tripped:
                self.state = np.zeros((1, 89))
        targets = self.target_input(s, plan, hand) if active and not self.tripped else np.zeros(470)
        actions, self.state, error = self.session.run(
            ["actions", "state_out", "error"],
            {
                "obs": observation[None],
                "targets": targets[None].astype(np.float32),
                "pelvis_pose": np.array([[s.position[0], s.position[1], s.yaw]]),
                "world_wz": np.array([[(s.tilt @ s.gyro)[2]]]),
                "state_in": self.state,
                "mode": np.array([[TRIPPED if self.tripped else ACTIVE if active else STANDING]]),
            },
        )
        if error[0, 0] > 1:
            raise RuntimeError("The whole-body model rejected its inputs")
        self.tripped |= bool(error[0, 0])  # the joint targets stay valid, the robot stands
        self.action = actions[0]
        return self.scale * self.action

    def target_input(self, s, plan, hand):
        past = np.stack([self.past[max(len(self.past) - 1 - ago, 0)] for ago in HISTORY])
        if hand is not None:
            past[:, 1 - hand] = plan[1, 1 - hand]
        knots = np.concatenate([past, plan[12:]])
        position = (knots[..., :3, 3] - s.position) @ s.heading
        axes = s.heading.T @ knots[..., :3, :2]
        knots = np.concatenate([position, axes[..., 0], axes[..., 1]], axis=-1)

        links = self.forward(pose(s.tilt, np.zeros(3)), s.q)
        ankles = np.concatenate([links[i][:3, 3] for i in BODY["ankles"]])
        speed = np.zeros(6) if self.last_ankles is None else (ankles - self.last_ankles) / DT
        self.last_ankles = ankles
        height = BODY["ankle_height"] - min(ankles[2], ankles[5])
        body = [height, 0, 0, 0, *(s.tilt @ s.gyro), *-s.tilt[2], *s.q, *s.dq, *ankles, *speed]
        return np.concatenate([knots.ravel(), np.ones(10), body, np.ones(2)])
