"""Moves the simulated AS2: 50 times a second a learned policy turns the path of the hand into targets for all joints.

The dog walks, crouches and leans by itself, as far as the hand needs it. as2.json has the gains that belong to it.
"""

import json
from collections import deque
from pathlib import Path

import numpy as np

from ...hands import pose
from ...simulation.controller import WholeBodyController

MODEL = Path(__file__).parent / "model"
WEIGHTS = MODEL / "as2_policy.onnx"
BODY = json.loads((MODEL / "as2.json").read_text())
START = (0.45, 0, 0.57), 60  # where the hand is when a task begins, in meters, and how many degrees it points down
AHEAD = 0.05 * np.arange(1, 9)  # when the policy looks up the hand's targets, seconds from now
ANCHOR = 0.5  # seconds for which it gets them relative to the same measured hand
HISTORY = 50  # ticks that it remembers
FALLEN = 0.5  # the cosine of the tilt, 60 degrees


class Controller(WholeBodyController):
    RATE = 1000  # steps of physics a second
    SETTLE = 4  # seconds in which the robot brings its hand to the start pose
    TICK = 20  # steps from one run of the policy to the next

    def __init__(self, robot, kinematics):
        super().__init__(robot, kinematics)
        import onnxruntime  # only who moves an AS2 has to wait for it

        if WEIGHTS.stat().st_size < 1000:
            raise RuntimeError(f"{WEIGHTS.name} is only a pointer. Install Git LFS, then run: git lfs pull")
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        self.policy = onnxruntime.InferenceSession(WEIGHTS, options, providers=["CPUExecutionProvider"])
        self.stand, self.scale = np.array(BODY["stand"]), np.array(BODY["action_scale"])
        model = kinematics.model
        self.trunk, self.wrist = model.body("base_link").id, model.body("tcp_link").id
        self.tool = np.linalg.inv(pose(np.eye(3), model.site("single_tcp").pos))  # the policy moves tcp_link
        self.motors = np.array([model.actuator(name).id for name in BODY["joints"]])
        joints = model.actuator_trnid[self.motors, 0]
        self.qpos, self.dofs = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        self._tune(model)
        self.upright, self.anchored = 1, None  # the cosine of the body's tilt, when the last anchor was taken
        self.action, self.targets, self.history = np.zeros(len(joints)), self.stand, None
        (x, y, z), down = START
        c, s = np.cos(np.radians(down)), np.sin(np.radians(down))
        self.hands.glide(0.5, pose([[c, 0, s], [0, 1, 0], [-s, 0, c]], [x, y, z])[None])

    def _tune(self, model):
        """Gives the motors their gains and limits."""
        stiffness, damping, torque = (np.array(BODY[key]) for key in ("kp", "kd", "torque"))
        model.actuator_gainprm[self.motors, 0] = stiffness
        model.actuator_biasprm[self.motors, 1:3] = -np.column_stack([stiffness, damping])
        model.actuator_forcelimited[self.motors] = True
        model.actuator_forcerange[self.motors] = np.column_stack([-torque, torque])

    def check(self):
        if self.upright < FALLEN:
            raise RuntimeError("The robot fell")

    def cycle(self, data):
        if self.cycles % self.TICK == 0:
            data.ctrl[self.motors] = self.targets  # the ones of the tick before
            observation = self._observe(data)[None].astype(np.float32)
            self.action = np.clip(self.policy.run(None, {"obs": observation})[0][0], -100, 100)
            self.targets = self.stand + self.scale * self.action
        self.cycles += 1

    def _observe(self, data):
        now, down = self.time, -data.xmat[self.trunk][6:]
        self.upright = -down[2]
        if self.anchored is None or now - self.anchored > ANCHOR - 1e-6:
            hand = pose(data.xmat[self.wrist].reshape(3, 3), data.xpos[self.wrist])
            self.anchored, self.anchor = now, np.linalg.inv(hand)
        goals = self.anchor @ self.hands.at(now + AHEAD)[:, 0] @ self.tool
        frame = (
            data.qpos[self.qpos] - self.stand,
            0.05 * data.qvel[self.dofs],
            np.clip(self.action, -20, 20),
            0.25 * data.qvel[3:6],  # of the body's rotation, in its own frame
            down,
        )
        if self.history is None:
            self.history = [deque([term] * HISTORY, HISTORY) for term in frame]
        for past, term in zip(self.history, frame, strict=True):
            past.append(term)
        known = np.ones(len(goals))
        places, axes = 10 * goals[:, :3, 3], 1.5 * goals[:, :2, :3]  # the first two rows of the rotation
        return np.concatenate([places, axes, known, now - self.anchored, *self.history], axis=None)
