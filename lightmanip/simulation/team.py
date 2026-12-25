"""Several robots in one MuJoCo world, and the one hand of each that a session of LightManip-0 moves.

A robot's controller stays as it is: it sees a copy of its own robot, which stands where it does when it is alone.
Before each of its cycles the joints come from the shared world into this copy, and then the motors' commands go back.
"""

import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np
from PIL import Image

from .. import client
from ..hands import apart, ease, mix, pose, poses, values
from ..kinematics import Kinematics
from .controller import Controller
from .station import add_motors

STEPS = 1000  # of physics in a second
ROW = 1 / 30  # seconds between two targets on a way that does not come from the model
SPEED, TURN = 0.3, 1.4  # m/s and rad/s on such a way
FREE = mujoco.mjtJoint.mjJNT_FREE
WIDTH = {int(FREE): (7, 6), int(mujoco.mjtJoint.mjJNT_BALL): (4, 3)}  # of a joint in qpos and qvel, if not 1


def level(x, y, turn=0, z=0):
    """A frame that stands upright at a place in the world, turned to the left by some degrees."""
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    return pose([[c, -s, 0], [s, c, 0], [0, 0, 1]], [x, y, z])


def matrix(quat):
    result = np.zeros(9)
    mujoco.mju_quat2Mat(result, quat)
    return result.reshape(3, 3)


def quaternion(rotation):
    result = np.zeros(4)
    mujoco.mju_mat2Quat(result, np.ascontiguousarray(rotation).ravel())
    return result


def about(angles):
    """Turns about the vertical, for an array of angles."""
    result = np.tile(np.eye(4), (*np.shape(angles), 1, 1))
    result[..., 0, 0] = result[..., 1, 1] = np.cos(angles)
    result[..., 1, 0] = np.sin(angles)
    result[..., 0, 1] = -result[..., 1, 0]
    return result


def swing(start, goal, weight):
    """Poses of hands on the way from start to goal, for weights from 0 to 1, in the robot's frame: X is its front.

    The fingers turn about the vertical, always past the front and never past the back. So a hand that goes from one
    side to the other keeps level what it holds.
    """
    a, b = (np.arctan2(hands[:, 1, 0], hands[:, 0, 0]) for hands in (start, goal))
    weight = weight[:, None]
    way = about(a + weight * (b - a)) @ mix(about(-a) @ start, about(-b) @ goal, weight)
    way[..., :3, 3] = start[:, :3, 3] + weight[..., None] * (goal - start)[:, :3, 3]
    return way


class Member:
    """One robot of the team. Its hands are poses in the world. The API's rows are in the frame of each arm's base."""

    def __init__(self, world, name, robot, place):
        self.world, self.name, self.robot, self.place = world, name, robot, place
        spec = robot.model()
        add_motors(spec, robot)
        self.model = m = spec.compile()
        self.data, self.ik = mujoco.MjData(m), Kinematics(robot, m)
        self.data.qpos[:] = self.ik.home
        self.data.ctrl[:] = self.ik.home[m.jnt_qposadr[m.actuator_trnid[:, 0]]]
        mujoco.mj_forward(m, self.data)
        self.controller = (robot.controller or Controller)(robot, self.ik)
        self.walks = m.jnt_type[0] == FREE
        self.bases = place @ self._bases()
        self.grippers = [m.actuator(f"{arm.name}_gripper").id for arm in robot.arms]
        self.fingers = [m.joint(arm.finger).qposadr[0] for arm in robot.arms]
        self.opened, self.closed, speed = np.array([(arm.opened, arm.closed, arm.speed) for arm in robot.arms]).T
        self.shut, self.stride = np.zeros(len(robot.arms)), speed / self.controller.RATE
        self.fresh = True  # it has no target yet
        self.way, self.due = None, 0  # poses of the hands that it still has to go through, and when the next one is due

    def _bases(self):
        if self.walks:
            return np.eye(4)
        return np.array([pose(self.data.xmat[b].reshape(3, 3), self.data.xpos[b]) for b in self.ik.base])

    def join(self, model, data):
        """Finds the robot in the world, gives its motors and joints there what its controller set, and places it."""
        m, near = self.model, f"{self.name}/"
        joints = [
            model.joint(near + m.joint(j).name).id
            if m.joint(j).name
            else model.body_jntadr[model.body(near + m.body(m.jnt_bodyid[j]).name).id]
            for j in range(m.njnt)
        ]
        widths = [WIDTH.get(int(kind), (1, 1)) for kind in m.jnt_type]
        self.qpos, self.dofs = (
            np.concatenate([start[j] + np.arange(width[i]) for j, width in zip(joints, widths, strict=True)])
            for i, start in enumerate((model.jnt_qposadr, model.jnt_dofadr))
        )
        self.motors = np.array([model.actuator(near + m.actuator(u).name).id for u in range(m.nu)])
        for field in ("gainprm", "biasprm", "forcerange", "forcelimited"):
            getattr(model, f"actuator_{field}")[self.motors] = getattr(m, f"actuator_{field}")
        for field in ("armature", "frictionloss", "damping"):
            getattr(model, f"dof_{field}")[self.dofs] = getattr(m, f"dof_{field}")
        data.qpos[self.qpos], data.ctrl[self.motors] = self._shift(self.data.qpos, self.place), self.data.ctrl
        self.tips = [self._tips(model, model.joint(near + arm.finger).bodyid[0]) for arm in self.robot.arms]

    @staticmethod
    def _tips(model, finger):
        """The bodies of a gripper's fingers: they slide on the same part of the robot."""
        slide = model.jnt_bodyid[model.jnt_type == mujoco.mjtJoint.mjJNT_SLIDE]
        return {int(body) for body in slide if model.body_parentid[body] == model.body_parentid[finger]}

    def _shift(self, qpos, frame):
        """The robot's joints as another frame sees them. Only the free joint changes."""
        qpos = qpos.copy()
        if self.walks:
            body = frame @ pose(matrix(qpos[3:7]), qpos[:3])
            qpos[:3], qpos[3:7] = body[:3, 3], quaternion(body[:3, :3])
        return qpos

    def cycle(self, model, data):
        if self.way is not None and self.world.time >= self.due:
            self._step()
        own = self.data
        own.qpos[:], own.qvel[:] = self._own(data.qpos), data.qvel[self.dofs]
        if self.walks:
            own.qvel[:3] = self.place[:3, :3].T @ own.qvel[:3]
            mujoco.mj_kinematics(self.model, own)
        now, grip = own.ctrl[self.grippers], self.opened + self.shut * (self.closed - self.opened)
        own.ctrl[self.grippers] = np.clip(grip, now - self.stride, now + self.stride)
        self.controller.cycle(own)
        data.ctrl[self.motors] = own.ctrl
        model.actuator_biasprm[self.motors, 2] = self.model.actuator_biasprm[:, 2]  # arms change it in every pose

    def _own(self, qpos):
        return self._shift(qpos[self.qpos], np.linalg.inv(self.place))

    # What a session needs. A state has a row for each arm.

    def observe(self, qpos):
        state = self._state(qpos)
        if self.fresh:  # a session that begins with something in the hand gets the gripper's target
            state[:, 9] = self.shut
        return state

    def measure(self):
        """Where the next chunk starts."""
        start = self.controller.begin(self._state(self.world.snapshot()).ravel().tolist())
        return np.reshape(start, (-1, 10))

    def _state(self, qpos):
        own = self._own(qpos)
        data = mujoco.MjData(self.model)
        data.qpos[:] = own
        mujoco.mj_kinematics(self.model, data)
        shut = np.clip((own[self.fingers] - self.opened) / (self.closed - self.opened), 0, 1)
        hands = [self.ik.tcp(data, arm) for arm in range(len(shut))]
        return np.array([[*at, *axes[:, 0], *axes[:, 1], value] for (at, axes), value in zip(hands, shut, strict=True)])

    def follow(self, rows, interval):
        """Takes a row of targets and the ones after it: rows x arms x 10."""
        with self.world.lock:
            self.way = None
        self.fresh, self.shut = False, np.clip(rows[0, :, 9], 0, 1)
        self.controller.follow(rows, interval)

    def hold(self):
        with self.world.lock:
            self.controller.stop()
        self.fresh = True

    # Its hands in the world

    def hands(self, qpos=None):
        return self.see(self._state(self.world.snapshot() if qpos is None else qpos))

    def see(self, rows):
        return self.bases @ poses(rows)

    def aims(self):
        """Where the hands should be now. A way that goes on from here begins without a jerk."""
        if not self.walks:
            return self.hands()
        with self.world.lock:
            return self.place @ self.controller.hands.at(np.array([self.controller.time]))[0]

    def go(self, goal):
        """Moves the hands to a goal and returns the seconds that this takes. Does not wait for it."""
        start, goal = np.linalg.inv(self.place) @ self.aims(), np.linalg.inv(self.place) @ goal
        steps = swing(start, goal, np.linspace(0, 1, 20))
        far, turn = (gap.sum(axis=0).max() for gap in apart(steps[1:], steps[:-1]))
        seconds = 1.875 * max(far / SPEED, turn / TURN, 0.2)  # ease is 1.875 times faster halfway
        way = self.place @ swing(start, goal, ease(np.arange(ROW, seconds + ROW, ROW) / seconds))
        with self.world.lock:
            self.way, self.due = way, self.world.time
        return len(way) * ROW

    def let_go(self, arm, back=0.12):
        """Opens a hand and draws it back. Does not wait for that."""
        self.shut = np.where(np.arange(len(self.shut)) == arm, 0, self.shut)
        goal = self.aims()
        goal[arm, :3, 3] -= back * goal[arm, :3, 0]
        self.go(goal)

    def _step(self):
        """Gives the controller the next pose of the way and those after it. The grippers stay as they are."""
        if not len(self.way):
            self.controller.stop()
            self.way, self.fresh = None, True
            return
        hands = values(np.linalg.inv(self.bases) @ self.way[:50])
        shut = np.broadcast_to(self.shut[:, None], (*hands.shape[:2], 1))
        self.controller.follow(np.concatenate([hands, shut], axis=-1), ROW)
        self.way, self.due = self.way[1:], self.due + ROW


class Hand(client.Robot):
    """One hand of a robot for a session. cameras: the robot's own, for each of the API's views."""

    arm_order = ("single",)

    def __init__(self, member, arm, cameras, on_plan=lambda points: None):
        self.member, self.arm, self.world, self.on_plan = member, arm, member.world, on_plan
        self.cameras, self.views = cameras, tuple(cameras)
        self.others, self.planned = None, False

    def time(self):
        return self.world.time

    def wait(self, moment):
        self.world.wait(moment)

    def observe(self, views):
        qpos = self.world.snapshot()
        images = self.world.pictures([f"{self.member.name}/{self.cameras[view]}" for view in views], qpos)
        return images, self.member.observe(qpos)[self.arm].tolist()

    def measure(self):
        self.planned = False
        return self.member.measure()[self.arm].tolist()

    def move_to(self, row, upcoming, interval):
        if self.others is None:
            self.others = self.member.measure()  # the robot's other hand stays there
        rows = np.repeat(self.others[None], 1 + len(upcoming), 0)
        rows[:, self.arm] = [row, *upcoming]
        self.member.follow(rows, interval)
        if not self.planned:  # the first row of a chunk
            self.planned = True
            self.on_plan(self.member.see(rows)[:, self.arm, :3, 3])

    def hold(self):
        self.others = None
        self.member.hold()


class World:
    """The robots, what furnish adds, and the physics, which run in a thread of their own.

    Everybody goes by the world's clock. It keeps real time, or falls behind on a slow computer, and nothing else
    changes then. Without realtime it only moves while somebody waits.
    crew: for each robot its name, its description and the frame in which it stands.
    """

    def __init__(self, crew, furnish, realtime=True):
        spec = mujoco.MjSpec()
        option = spec.option
        option.timestep, option.integrator = 1 / STEPS, mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        option.cone, option.impratio, option.noslip_iterations = mujoco.mjtCone.mjCONE_ELLIPTIC, 10, 2
        furnish(spec)
        self.crew = {name: Member(self, name, robot, place) for name, (robot, place) in crew.items()}
        for name, member in self.crew.items():
            robot = member.robot.model()
            add_motors(robot, member.robot)
            at = spec.worldbody.add_frame(pos=member.place[:3, 3], quat=quaternion(member.place[:3, :3]))
            spec.attach(robot, prefix=f"{name}/", frame=at)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        for member in self.crew.values():
            member.join(self.model, self.data)
        self.steps, self.lock, self.recording, self.fault = 0, threading.Lock(), [], None
        self.drawing, self.renderers = ThreadPoolExecutor(max_workers=1), {}  # an OpenGL context belongs to one thread
        self.advance(max(member.controller.SETTLE for member in self.crew.values()))
        self.recording.clear()
        self.realtime, self.ticked = realtime, threading.Condition()
        self.running, self.thread = realtime, threading.Thread(target=self._run, daemon=True)
        if realtime:
            self.thread.start()

    @property
    def time(self):
        return self.steps / STEPS

    def _run(self):
        due = time.monotonic()
        try:
            while self.running:
                self.advance(0.01)
                with self.ticked:
                    self.ticked.notify_all()
                due = max(due + 0.01, time.monotonic() - 0.1)  # a longer stall is not made up for
                time.sleep(max(0, due - time.monotonic()))
        except Exception as problem:  # the client learns of it when it asks for the state
            self.fault = problem
        with self.ticked:
            self.ticked.notify_all()

    def wait(self, moment):
        """Returns when the clock has reached a moment, or when the world has ended."""
        if not self.realtime:
            return self.advance(max(0, moment - self.time))
        with self.ticked:
            self.ticked.wait_for(lambda: self.time > moment - 1e-6 or self.fault or not self.running)

    def advance(self, seconds):
        with self.lock:
            for _ in range(round(seconds * STEPS)):
                self.steps += 1
                for member in self.crew.values():
                    rate = member.controller.RATE
                    if self.steps * rate // STEPS > (self.steps - 1) * rate // STEPS:
                        member.cycle(self.model, self.data)
                mujoco.mj_step(self.model, self.data)
                if self.steps % 33 == 0:  # 30 times a second
                    self.recording.append((self.time, self.data.qpos.copy()))

    def snapshot(self):
        if self.fault:
            raise RuntimeError(f"The simulation has stopped: {self.fault}") from self.fault
        with self.lock:
            return self.data.qpos.copy()

    def pose(self, qpos=None):
        data = mujoco.MjData(self.model)
        data.qpos[:] = self.snapshot() if qpos is None else qpos
        mujoco.mj_kinematics(self.model, data)
        return data

    def play(self, goals):
        """Robots move their hands at the same time, each to its goal. Returns when all are there."""
        self.wait(self.time + max(self.crew[name].go(goal) for name, goal in goals.items()) + 2 * ROW)

    def touching(self, thing):
        """The bodies that touch a thing."""
        body, found = self.model.body(thing).id, set()
        with self.lock:
            for contact in self.data.contact[: self.data.ncon]:
                pair = {int(self.model.geom_bodyid[geom]) for geom in contact.geom}
                found |= pair - {body} if body in pair else set()
        return found

    def pictures(self, cameras, qpos):
        """JPEG images, drawn when the first one is asked for."""
        yield from self.drawing.submit(self._photograph, cameras, qpos).result()

    def _photograph(self, cameras, qpos):
        images = []
        for picture in self.draw(cameras, qpos):
            buffer = io.BytesIO()
            Image.fromarray(picture).save(buffer, "JPEG", quality=90)
            images.append(buffer.getvalue())
        return images

    def draw(self, cameras, qpos, height=480, width=640):
        """Only for the drawing thread."""
        if (height, width) not in self.renderers:
            self.renderers[height, width] = mujoco.Renderer(self.model, height, width)
        data, renderer = self.pose(qpos), self.renderers[height, width]
        mujoco.mj_forward(self.model, data)
        for camera in cameras:
            renderer.update_scene(data, camera)
            yield renderer.render()

    def close(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join()
        self.drawing.submit(lambda: [renderer.close() for renderer in self.renderers.values()]).result()
        self.drawing.shutdown()
