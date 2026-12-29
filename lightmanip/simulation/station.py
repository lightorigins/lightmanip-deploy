"""A robot at a table in MuJoCo, with the methods that the LightManip-0 client needs from a robot.

Physics runs in real time in its own thread. The robot keeps moving while a request is out and holds the last target
when no reply has arrived.
"""

import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np
from PIL import Image

from .. import client
from ..kinematics import Kinematics
from .controller import Controller
from .tasks import Scene

TICK = 0.01  # seconds of physics at a time
TABLE = (0.84, 1.5, 0.04)  # meters
TABLE_AHEAD = 0.52  # from the desk point to the middle of the table


def build(robot, add_objects, rate):
    """The robot's model plus a floor, a table, lights, a camera for the video, motors and the task's objects."""
    spec, desk = robot.model(), np.array(robot.desk)
    spec.option.timestep, spec.option.integrator = 1 / rate, mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone, spec.option.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, 10
    world = spec.worldbody
    surroundings(spec, desk + [0.4, 0, 0], 1.2)
    wood = {"rgba": [0.83, 0.80, 0.75, 1], "friction": [1, 0.01, 0.001]}
    at = desk + [TABLE_AHEAD, 0, -TABLE[2] / 2]
    world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=np.divide(TABLE, 2), pos=at, **wood)
    at, tiles = [*desk[:2], robot.floor], {"size": [4, 4, 0.1], "rgba": [0.42, 0.42, 0.43, 1]}
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=at, **tiles)
    ahead = np.subtract(robot.focus, robot.eye)
    right = np.cross(ahead, [0, 0, 1])
    world.add_camera(name="overview", pos=desk + robot.eye, fovy=36, xyaxes=[*right, *np.cross(right, ahead)])

    add_motors(spec, robot)
    add_objects(world)
    return spec.compile()


def surroundings(spec, center, extent):
    """The light, the sky and the quality of the pictures."""
    spec.stat.extent, spec.stat.center = extent, center
    spec.visual.map.znear, spec.visual.map.zfar = 0.005 / extent, 24 / extent
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 960, 720
    spec.visual.quality.shadowsize, spec.visual.quality.offsamples = 8192, 8
    light = spec.visual.headlight
    light.ambient, light.diffuse, light.specular = [0.38] * 3, [0.25] * 3, [0] * 3
    grey, flat = [0.72, 0.73, 0.74], mujoco.mjtBuiltin.mjBUILTIN_FLAT
    sky = {"type": mujoco.mjtTexture.mjTEXTURE_SKYBOX, "builtin": flat, "width": 64, "height": 64}
    spec.add_texture(name="sky", rgb1=grey, rgb2=grey, **sky)
    sun = {"type": mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, "diffuse": [0.5] * 3, "specular": [0.1] * 3}
    spec.worldbody.add_light(pos=np.add(center, [0.2, 0.7, 2.4]), dir=[-0.1, -0.25, -1], **sun)


def add_motors(spec, robot):
    """Gives the joints of arms that move on their own the motors that the controller needs."""
    joints = [name for arm in robot.arms for name in arm.joints]
    for motor in list(spec.actuators):
        if motor.target in joints:
            spec.delete(motor)
    for arm in robot.arms:
        for joint, stiffness, limit in zip(arm.joints, arm.stiffness, arm.torque, strict=True):
            # Torque: command - stiffness * angle - damping * velocity. The controller sets the damping in every cycle.
            motor = spec.add_actuator(name=joint, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
            motor.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            motor.gainprm[0], motor.biasprm[1] = 1, -stiffness
            motor.forcelimited, motor.forcerange = True, [-limit, limit]


class Station(client.Robot):
    """A robot, the table and a task's objects. The seed says where they lie."""

    def __init__(self, robot, task, seed=0, realtime=True):
        self.robot, self.task, self.scene = robot, task, Scene(task, seed, robot.desk)
        self.views, self.arm_order = robot.views, [arm.name for arm in robot.arms]
        control = robot.controller or Controller
        self.model = m = build(robot, self.scene, control.RATE)
        self.data, self.ik = mujoco.MjData(m), Kinematics(robot, m)
        self.controller = control(robot, self.ik)
        self.grippers = [m.actuator(f"{arm.name}_gripper").id for arm in robot.arms]
        self.fingers = [m.joint(arm.finger).qposadr[0] for arm in robot.arms]
        self.opened, self.closed, speed = np.array([(arm.opened, arm.closed, arm.speed) for arm in robot.arms]).T
        self.grip, self.stride = (
            self.opened,
            speed / control.RATE,
        )  # the fingers' last target, and how far they go in a cycle
        self.data.qpos[:] = self.ik.home
        for motor in range(m.nu):  # what the controller does not move holds its pose
            if m.actuator_trntype[motor] == mujoco.mjtTrn.mjTRN_JOINT:
                self.data.ctrl[motor] = self.ik.home[m.jnt_qposadr[m.actuator_trnid[motor, 0]]]
        mujoco.mj_forward(m, self.data)  # so that the controller finds the bodies in their places
        self.lock, self.recording, self.fault = threading.Lock(), [], None
        self.drawing = ThreadPoolExecutor(max_workers=1)  # an OpenGL context belongs to one thread
        self.renderers = {}
        self.observed_at = self.previous_row = None
        self.row_intervals = []
        self.advance(control.SETTLE)
        self.recording.clear()
        self.running, self.thread = realtime, None
        if realtime:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    # What the client needs

    def observe(self, views):
        self._check()
        qpos = self.snapshot()
        self.observed_at = time.monotonic()
        return self._images(views, qpos), self._state(qpos)

    def _images(self, views, qpos):
        # Only the request worker consumes this generator. OpenGL stays on its own thread.
        yield from self.drawing.submit(self._photograph, views, qpos).result()

    def measure(self):
        self._check()
        return self.controller.begin(self._state(self.snapshot()))

    def _check(self):
        if self.fault:
            raise RuntimeError(f"The simulation has stopped: {self.fault}") from self.fault

    def _state(self, qpos):
        data, values = self._pose(qpos), []
        shut = np.clip((qpos[self.fingers] - self.opened) / (self.closed - self.opened), 0, 1)
        for arm, value in enumerate(shut):
            position, axes = self.ik.tcp(data, arm)
            values += [*position, *axes[:, 0], *axes[:, 1], value]
        return [float(value) for value in values]

    def move_to(self, row, upcoming, interval):
        """Takes one row of targets, 10 for each arm, and the rows of the chunk after it. Returns at once."""
        now = time.monotonic()
        if self.previous_row is not None:
            self.row_intervals.append(1000 * (now - self.previous_row))
        self.previous_row = now if upcoming else None
        rows = np.reshape([row, *upcoming], (-1, len(self.robot.arms), 10))
        self.grip = self.opened + np.clip(rows[0, :, 9], 0, 1) * (self.closed - self.opened)
        self.controller.follow(rows, interval)

    def hold(self):
        """Keeps the hands where they are, and the grippers at their last target."""
        with self.lock:
            self.controller.stop()

    def finished(self, instruction):
        """The task's own check. A real robot needs another way, such as a key that the operator presses."""
        return self.succeeded()

    # The task

    def progress(self):
        """How many things are where they belong, and how many there are."""
        return self.task.placed(self, self.scene)

    def succeeded(self):
        count, total = self.progress()
        if count < total or not self.task.let_go:
            return count == total
        return all(
            np.linalg.norm(hand - self.position(part)) > 0.05 for hand in self.hands() for part in self.scene.parts
        )

    def position(self, name, frame=None):
        """Where an object is now, from the desk point or from another object."""
        data = self._pose(self.snapshot())
        return self._from(data, data.body(name).xpos, frame)

    def hands(self, frame=None):
        """Where the TCP of each arm is now, from the same points."""
        data = self._pose(self.snapshot())
        return [self._from(data, data.site_xpos[site], frame) for site in self.ik.site]

    def _from(self, data, at, frame):
        if frame is None:
            return at - self.robot.desk
        return data.body(frame).xmat.reshape(3, 3).T @ (at - data.body(frame).xpos)

    # Simulation

    def _run(self):
        due = time.monotonic()
        try:
            while self.running:
                self.advance(TICK)
                due = max(due + TICK, time.monotonic() - 0.1)  # a longer stall is not made up for
                time.sleep(max(0, due - time.monotonic()))
        except Exception as problem:  # the client learns of it when it asks for the state
            self.fault = problem

    def advance(self, seconds):
        """Runs the physics for some time, in whole ticks."""
        data = self.data
        for _ in range(round(seconds / TICK)):
            with self.lock:
                for _ in range(round(TICK * self.controller.RATE)):
                    now = data.ctrl[self.grippers]
                    data.ctrl[self.grippers] = np.clip(self.grip, now - self.stride, now + self.stride)
                    self.controller.cycle(data)
                    mujoco.mj_step(self.model, data)
                if not self.recording or data.time - self.recording[-1][0] > 0.039:  # 25 times a second
                    self.recording.append((data.time, data.qpos.copy()))

    def snapshot(self):
        with self.lock:
            return self.data.qpos.copy()

    def _pose(self, qpos):
        """Where everything is in a state of the joints. Any thread may ask, so each gets its own data."""
        data = mujoco.MjData(self.model)
        data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, data)
        return data

    # Pictures. Everything below runs in the drawing thread.

    def _draw(self, camera, data, height=480, width=640):
        if (height, width) not in self.renderers:
            self.renderers[height, width] = mujoco.Renderer(self.model, height, width)
        renderer = self.renderers[height, width]
        renderer.update_scene(data, camera)
        return renderer.render()

    def _lit(self, qpos):
        data = self._pose(qpos)
        mujoco.mj_forward(self.model, data)
        return data

    def _photograph(self, views, qpos):
        data, images = self._lit(qpos), []
        for view in views:
            buffer = io.BytesIO()
            Image.fromarray(self._draw(view, data)).save(buffer, "JPEG", quality=90)
            images.append(buffer.getvalue())
        return images

    def _film(self, write):
        for _, qpos in self.recording:
            data, frame = self._lit(qpos), np.zeros((720, 1280, 3), np.uint8)
            frame[:, :960] = self._draw("overview", data, 720, 960)
            for i, view in enumerate(self.views[:3]):
                frame[240 * i : 240 * (i + 1), 960:] = self._draw(view, data, 240, 320)
            write(frame.tobytes())

    def film(self, write):
        """Draws the recorded run, 25 frames a second of 1280 x 720 RGB, and gives each frame to write."""
        self.drawing.submit(self._film, write).result()

    def stop(self):
        """Ends the simulation. The recording stays, and film can still draw it."""
        self.running = False
        if self.thread:
            self.thread.join()

    def close(self):
        self.stop()
        self.drawing.submit(lambda: [renderer.close() for renderer in self.renderers.values()]).result()
        self.drawing.shutdown()
