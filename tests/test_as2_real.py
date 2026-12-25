"""The real AS2 offline: its program, without the parts for the motors and the CAN bus, moves a simulated robot.

This needs a C++ compiler, Eigen and nlohmann-json. Where they are not in a usual place, say so in CPATH.
"""

import ctypes
import dataclasses
import shutil
import struct
import subprocess
import threading
import time
import tomllib
from pathlib import Path

import mujoco
import numpy as np
import pytest

pytest.importorskip("cv2", reason="needs --extra as2")

from test_g1 import Service
from test_g1_real import Eye

from lightmanip import client, robots
from lightmanip.hands import apart
from lightmanip.real import station
from lightmanip.robots.as2 import controller
from lightmanip.robots.as2.driver import in_front
from lightmanip.simulation.station import Station
from lightmanip.simulation.tasks import TASKS

FOLDER, DRIVES = Path(controller.__file__).parent, Path(__file__).with_name("piper.conf")
CONFIG = tomllib.loads((FOLDER / "station.toml").read_text())
DAMPING, LIE, STAND, REACH, HANDS = range(5)
KEYS = {"R1": 1, "L2": 32, "B": 512, "X": 1024, "Up": 4096, "Down": 16384}
GYRO_OFFSET = np.array([0.0076, 0.0087, -0.0015])  # rad/s, as real ones have
LYING = [0, 1.25, -2.68]

Numbers, Floats = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float)
Infer, Clock = ctypes.CFUNCTYPE(None, Floats, Floats), ctypes.CFUNCTYPE(ctypes.c_double)


@pytest.fixture(scope="session")
def library(tmp_path_factory):
    compiler, folder = shutil.which("c++"), tmp_path_factory.mktemp("as2")
    places = [
        Path(root) / name for root in ("/usr", "/usr/local", "/opt/homebrew") for name in ("include", "include/eigen3")
    ]
    flags = ["-std=c++17", "-O2", "-fPIC", *(f"-isystem{place}" for place in places[1:] if place.exists())]
    headers = b"#include <Eigen/Geometry>\n#include <nlohmann/json.hpp>\n#include <netinet/in.h>\n"
    probe = [compiler, *flags, "-fsyntax-only", "-xc++", "-"]
    if not compiler or subprocess.run(probe, input=headers, capture_output=True).returncode:
        pytest.skip("needs a C++ compiler, Eigen and nlohmann-json")
    source = FOLDER / "onboard/src"
    files = [Path(__file__).with_name("as2_onboard.cpp"), *sorted(set(source.glob("*.cpp")) - {source / "main.cpp"})]
    command = [compiler, *flags, "-Wall", "-Wextra", "-Werror", f"-I{source}", "-c"]
    jobs = [subprocess.Popen([*command, file, "-o", folder / f"{file.stem}.o"]) for file in files]
    assert not any([job.wait() for job in jobs])
    subprocess.run([compiler, "-shared", *folder.glob("*.o"), "-o", folder / "onboard.so", "-lpthread"], check=True)
    library = ctypes.CDLL(str(folder / "onboard.so"))
    library.start.restype = ctypes.c_void_p
    library.piper_target.restype = library.piper_grip.restype = ctypes.c_uint32
    for name in ("sense", "piper_state"):
        getattr(library, name).restype = ctypes.c_bool
    return library


def pointer(array):
    return array.ctypes.data_as(Numbers)


class Body(controller.Controller):
    """In the place of the simulation's controller: the AS2's motors, sensors and remote, with its program."""

    SETTLE = 0
    library = link = None

    def __init__(self, robot, kinematics):
        super().__init__(robot, kinematics)
        self.model, self.began = kinematics.model, 0
        self.keys, self.sticks, self.lost = (), (0, 0, 0), False
        self.command, self.grip = np.zeros((3, 18)), ctypes.c_double(np.nan)
        self.arm, self.mode, self.shut, self.speed, self.looks = ctypes.c_bool(), DAMPING, 0.0, None, np.zeros(48)
        self.callbacks = Infer(self.infer), Clock(time.monotonic)  # they have to live as long as the program
        files = FOLDER / "model/as2.json", DRIVES
        model, drives = (str(file).encode() for file in files)
        program = self.library.start(model, drives, *self.callbacks, bool(self.link))
        self.program = ctypes.c_void_p(program)

    def infer(self, seen, actions):
        self.seen = np.ctypeslib.as_array(seen, (3081,)).copy()
        np.ctypeslib.as_array(actions, (18,))[:] = self.policy.run(None, {"obs": self.seen[None]})[0][0]

    @property
    def now(self):
        return self.began + self.time

    def packet(self):
        """What Unitree's remote sends."""
        ahead, left, turn = self.sticks
        packet = bytearray(40)
        struct.pack_into("<H", packet, 2, sum(KEYS[key] for key in self.keys))
        struct.pack_into("<ff", packet, 4, -left, -turn)
        struct.pack_into("<f", packet, 20, ahead)
        return bytes(packet)

    def cycle(self, data):
        speed = data.qvel[:3].copy()
        pull = (speed - (speed if self.speed is None else self.speed)) * self.RATE + [0, 0, 9.81]
        self.speed = speed
        if self.cycles % 2 == 0 and not self.lost:  # 500 states a second
            imu = *data.qpos[3:7], *(data.qvel[3:6] + GYRO_OFFSET), *(data.xmat[self.trunk].reshape(3, 3).T @ pull)
            joints = *data.qpos[self.qpos], *data.qvel[self.dofs], *data.actuator_force[self.motors[:12]]
            assert self.library.sense(self.program, pointer(np.array([self.now, *imu, *joints])), self.packet())
        if self.cycles % self.TICK == 0:
            stiffness, damping = self.command[1:]  # of the tick before
            self.model.actuator_gainprm[self.motors, 0] = stiffness
            self.model.actuator_biasprm[self.motors, 1:3] = -np.column_stack([stiffness, damping])
            data.ctrl[self.motors] = self.command[0]
            now, shut = ctypes.c_double(self.now), ctypes.c_double(self.shut)
            results = pointer(self.command), ctypes.byref(self.grip), ctypes.byref(self.arm)
            self.mode = self.library.step(self.program, now, shut, *results)
            self.library.look(self.program, pointer(self.looks))
        self.cycles += 1

    def where(self):
        """The body, the hand and its target, as the program sees them."""
        poses = np.tile(np.eye(4), (3, 1, 1))
        poses[:, :3] = self.looks[:36].reshape(3, 3, 4)
        return poses


class Dog(Station):
    """An AS2 that lies on the floor with its arm folded. With link it stands up, then runs in real time."""

    def __init__(self, library, link=False):
        body = type("Body", (Body,), {"library": library, "link": link})
        free = dataclasses.replace(robots.load("as2"), desk=(6, 0, 0.3), controller=body)
        super().__init__(free, TASKS["tray"], realtime=False)
        data, program = self.data, self.controller
        data.qpos[program.qpos] = [*LYING * 4, *[0] * 6]
        data.qpos[2] = 0.09
        mujoco.mj_forward(self.model, data)
        self.going, self.live = True, None
        if link:
            program.began = time.monotonic() - 5  # the way up goes faster
            self.reach_out()
            self.live = threading.Thread(target=self.serve, daemon=True)
            self.live.start()

    def serve(self):
        while self.going:
            if self.controller.now > time.monotonic():
                time.sleep(0.002)
                continue
            self.advance(0.01)
            if not np.isnan(self.controller.grip.value):
                self.grip = self.opened * (1 - self.controller.grip.value)
            self.controller.shut = float(np.clip(1 - self.data.qpos[self.fingers[0]] / self.opened[0], 0, 1))

    def press(self, *keys, wait=0.0):
        self.controller.keys = keys
        for held, seconds in (keys, 0.1), ((), wait):
            self.controller.keys = held
            time.sleep(seconds) if self.live else self.advance(seconds)

    def reach_out(self):
        self.advance(0.2)
        self.press("L2", "Up", wait=2.6)
        self.press("R1", "X", wait=4.2)
        assert self.controller.mode == HANDS

    def errors(self):
        """How far the hand is from its target, in meters and rad."""
        return apart(*self.controller.where()[1:])

    def height(self):
        return self.data.qpos[2]

    def close(self):
        self.going = False
        if self.live:
            self.live.join()
        super().close()
        self.controller.library.finish(self.controller.program)


@pytest.fixture
def make(library):
    dogs = []

    def make(**options):
        dogs.append(Dog(library, **options))
        return dogs[-1]

    yield make
    for dog in dogs:
        dog.close()


def test_the_program_and_the_simulation_have_the_same_robot(make):
    dog = make()
    program, data, random = dog.controller, mujoco.MjData(dog.model), np.random.default_rng(0)
    data.qpos[:7] = 0, 0, 0, 1, 0, 0, 0
    for _ in range(20):
        joints = random.uniform(*dog.model.jnt_range[[dog.model.dof_jntid[dof] for dof in program.dofs]].T)
        data.qpos[program.qpos] = joints
        mujoco.mj_kinematics(dog.model, data)
        reading = np.array([program.now, 1, 0, 0, 0, *[0] * 6, *joints, *[0] * 30])
        program.library.sense(program.program, pointer(reading), bytes(40))
        program.library.step(program.program, ctypes.c_double(0), ctypes.c_double(0), *map(pointer, np.zeros((3, 54))))
        program.library.look(program.program, pointer(program.looks))
        body, hand, _ = program.where()
        wrist = data.body("tcp_link")
        assert np.allclose(hand[:3, 3] - body[:3, 3], wrist.xpos, atol=1e-6)
        assert np.allclose(hand[:3, :3], wrist.xmat.reshape(3, 3), atol=1e-6)
        balls = [g for g in range(dog.model.ngeom) if dog.model.body(dog.model.geom_bodyid[g]).name.endswith("_foot")]
        balls = [data.geom_xpos[g] for g in balls if dog.model.geom_contype[g]]
        assert np.allclose(program.looks[36:].reshape(4, 3), balls, atol=1e-6)


def test_the_program_and_the_simulation_ask_the_network_the_same(make):
    """C++ and Python each make the network's input from the state of the same robot."""
    dog = make()
    program, network, apart = dog.controller, dog.controller.policy, []

    class Network:
        def run(self, names, inputs):
            if apart:  # what the motors got, which is not yet the network's at the start
                program.action = (program.command[0] - program.stand) / program.scale
            past = 60 * controller.HISTORY  # the rest is about the hand's targets
            apart.append(np.abs(inputs["obs"][0] - program._observe(dog.data))[-past:].max())
            return network.run(names, inputs)

    program.policy = Network()
    dog.reach_out()
    dog.advance(1)
    assert len(apart) > 100 and max(apart) < 0.02


def test_from_the_floor_to_the_hands_and_back(make):
    dog = make()
    dog.advance(0.5)
    program = dog.controller
    assert program.mode == DAMPING and not program.arm and np.all(program.command[1] == 0)
    dog.press("R1", "X", wait=0.2)
    assert program.mode == DAMPING  # not from the floor
    dog.reach_out()
    dog.advance(2)
    distance, turn = dog.errors()
    assert dog.height() > 0.3 and distance < 0.02 and turn < 0.1

    # The sticks move the hand, and the body comes along.
    start, seen = dog.data.qpos[:2].copy(), program.where()[0, :3, 3]
    program.sticks = 1, 0, 0
    dog.advance(4)
    assert dog.errors()[0] < 0.05
    program.sticks = 0, 0, 0
    dog.advance(2)
    walked = dog.data.qpos[:2] - start
    assert walked[0] == pytest.approx(1, abs=0.35) and abs(walked[1]) < 0.1
    assert np.allclose(program.where()[0, :2, 3] - seen[:2], walked, atol=0.1 * walked[0])
    program.sticks = 0, 0, 1
    dog.advance(3)
    program.sticks = 0, 0, 0
    dog.advance(2)
    w, _, _, z = dog.data.qpos[3:7]
    assert 2 * np.arctan2(z, w) == pytest.approx(1.2, abs=0.3) and dog.errors()[0] < 0.02

    dog.press("L2", "Down", wait=3.2)
    assert program.mode == STAND and dog.height() > 0.28
    assert np.allclose(dog.data.qpos[program.qpos[12:]], 0, atol=0.1)  # folded
    dog.press("L2", "Down", wait=3.2)
    assert program.mode == DAMPING and dog.height() < 0.1 and program.arm


def test_the_remote_stops_the_robot_at_once(make):
    dog = make()
    dog.reach_out()
    program = dog.controller
    dog.press("L2", "B")
    held = program.command[0, 12:].copy()
    assert program.mode == DAMPING
    assert np.all(program.command[1, :12] == 0) and np.all(program.command[2, :12] == 2)
    assert np.all(program.command[1, 12:] > 0)  # the arm does not drop
    dog.advance(1)
    assert np.all(program.command[0, 12:] == held)
    dog.press("L2", "Down", wait=3.2)
    assert np.allclose(program.command[0, 12:], 0, atol=1e-6)


def test_it_lies_down_and_folds_its_arm_before_the_program_ends(make):
    dog = make()
    dog.reach_out()
    program = dog.controller
    program.library.lie_down(program.program, ctypes.c_double(program.now))
    dog.advance(1.5)
    assert program.mode == LIE and dog.height() > 0.15  # slowly
    dog.advance(1.8)
    assert program.mode == DAMPING and dog.height() < 0.1
    assert np.allclose(dog.data.qpos[program.qpos[12:]], 0, atol=0.1)


def test_a_robot_that_tips_over_goes_limp(make):
    dog = make()
    dog.reach_out()
    dog.data.qpos[3:7] = [0.7, 0.7, 0, 0]
    dog.advance(0.1)
    assert dog.controller.mode == DAMPING
    dog.press("L2", "Up", wait=0.1)
    assert dog.controller.mode == DAMPING  # not on its side


def test_the_messages_of_the_arm(make):
    program = make().controller
    library, now = program.library, 100.0
    lines = DRIVES.read_text().splitlines()
    drives = [[float(value) for value in line.split()[1:]] for line in lines if not line.startswith("#")]
    for joint in range(6):
        message = (ctypes.c_uint8 * 8)()
        gains = [controller.BODY[key][12 + joint] for key in ("kp", "kd")]
        target = 0.5 if joint != 2 else -0.5
        numbers = [ctypes.c_double(value) for value in (target, *gains)]
        assert library.piper_target(program.program, joint, *numbers, message) == 0x15A + joint
        bits = int.from_bytes(bytes(message), "big")
        q, dq, kp, kd, torque = bits >> 48, bits >> 36 & 4095, bits >> 24 & 4095, bits >> 12 & 4095, bits & 4095
        assert q / 65535 * 25 - 12.5 == pytest.approx(target, abs=4e-4)
        assert kp / 4095 * 500 * drives[0][joint] == pytest.approx(gains[0], abs=0.0611 * drives[0][joint])
        assert (kd / 4095 * 10 - 5) * drives[1][joint] == pytest.approx(gains[1], abs=0.00123 * drives[1][joint])
        assert dq == torque == 2048  # none

    def state(time):
        result = np.zeros(13)
        return library.piper_state(program.program, ctypes.c_double(time), pointer(result)), result

    def read(message, layout, *values):
        library.piper_read(program.program, message, struct.pack(layout, *values), ctypes.c_double(now))

    for i in range(3):
        read(0x2A5 + i, ">ii", 45000 + i, -90000)
    assert not state(now)[0]
    for joint in range(6):
        read(0x251 + joint, ">hhi", -1500, 0, 0)
    fresh, values = state(now)
    assert fresh and np.isnan(values[12])
    assert np.allclose(values[:6:2], np.radians(45), atol=1e-4) and np.allclose(values[1:6:2], -np.pi / 2)
    assert np.allclose(values[6:12], -1.5)
    assert not state(now + 0.1)[0]
    read(0x2A8, ">ihBB", 25000, 0, 0x40, 0)
    assert state(now)[1][12] == pytest.approx(0.75)
    assert np.isnan(state(now + 1)[1][12])
    read(0x2A8, ">ihBB", 25000, 0, 0x44, 0)  # too much current
    assert np.isnan(state(now)[1][12])
    message = (ctypes.c_uint8 * 8)()
    assert library.piper_grip(ctypes.c_double(0.75), message) == 0x159
    assert struct.unpack(">ihBB", bytes(message)) == (25000, 900, 1, 0)


@pytest.fixture
def connect(monkeypatch):
    monkeypatch.setattr(station, "Camera", Eye)
    monkeypatch.setattr("builtins.input", lambda text: "")
    opened = []

    def connect(dry_run=False):
        opened.append(station.kind(CONFIG)(CONFIG, dry_run))
        opened[-1].finished = lambda instruction: False
        return opened[-1]

    yield connect
    for real in opened:
        if real.running:
            real.close()


def test_a_session(make, connect, capfd):
    dog, real = make(link=True), connect()
    real.report()
    assert "single hand: TCP at 0.5" in capfd.readouterr().out
    real.start()
    assert apart(real.status.tcps, in_front(*CONFIG["start"]))[0].max() < 0.05
    service = Service(("left",), ("single",))
    client.run(real, ["Go ahead."], 10, service)
    time.sleep(1.5)
    end = real._state(real.status.tcps, real.status)
    assert np.allclose(service.travel(end), 3 * 0.08, atol=0.025)
    assert end[9] > 0.95 and dog.data.qpos[dog.fingers[0]] < 0.005  # the gripper is closed
    real.leave()
    distance, turn = apart(real.status.tcps, in_front(*CONFIG["rest"]))
    assert not real.running and distance.max() < 0.1 and turn.max() < 0.1  # it took a small step
    assert dog.controller.mode == HANDS and dog.height() > 0.28


def test_the_client_stops_when_the_robot_does(make, connect, capfd):
    dog, real = make(link=True), connect()
    real.start()
    dog.press("B", wait=0.1)
    with pytest.raises(RuntimeError, match="holds its hands"):
        real.measure()

    real.entry = real.status.entry  # as if it had begun again
    real.measure()
    far = real.hands.path[1].copy()
    far[..., 0, 3] += 0.3
    real._ask(True, real.hands.path[0], far)
    time.sleep(0.2)
    assert "does not begin at the hand" in capfd.readouterr().out
    assert dog.errors()[0] < 0.05

    real.entry = real.status.entry
    real.measure()
    dog.press("L2", "B", wait=0.1)
    with pytest.raises(RuntimeError, match="left the hands mode"):
        client.run(real, ["Go ahead."], 10, Service(("left",), ("single",)))
    dog.going = False
    time.sleep(0.7)
    with pytest.raises(RuntimeError, match="as2_robot does not answer"):
        real.measure()


def test_the_hand_holds_when_the_client_is_gone(make, connect, capfd):
    dog, real = make(link=True), connect()
    real.start()
    real.hands.active = True
    real._follow()
    real.running = False  # as if it crashed
    time.sleep(1.4)
    assert "No request for a second" in capfd.readouterr().out
    assert dog.controller.mode == HANDS and dog.errors()[0] < 0.03
