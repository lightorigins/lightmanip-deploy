"""The Python side of the real G1. A stand-in for g1_robot speaks its protocol and moves a simulated robot."""

import dataclasses
import socket
import struct
import threading
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2", reason="needs --extra g1")

from test_g1 import Service

from lightmanip import client, robots
from lightmanip.hands import Hands, apart
from lightmanip.real import cameras, station
from lightmanip.robots.g1.driver import Station as Real
from lightmanip.robots.g1.hands import LEFT, RIGHT, in_front, to_palms, to_tcps
from lightmanip.simulation.station import Station
from lightmanip.simulation.tasks import TASKS

CONFIG = tomllib.loads((Path(robots.__file__).parent / "g1/station.toml").read_text())
STATUS, REQUEST = struct.Struct("<4siIi2f5d24d24d"), struct.Struct("<4sIiiii2f")  # as in onboard/src/main.cpp
FREE = dataclasses.replace(robots.load("g1"), desk=(4, 0, 0.68))
YAW = 0.8  # the frame of the odometry has nothing to do with the one of the simulation
WORLD = np.eye(4)
WORLD[:2, :2] = [[np.cos(YAW), -np.sin(YAW)], [np.sin(YAW), np.cos(YAW)]]
WORLD[:3, 3] = 3, -2, 0.4


class Onboard:
    """What g1_robot does for its client in the hands mode."""

    def __init__(self):
        self.robot = Station(FREE, TASKS["tray"])
        self.mode, self.entry, self.problem, self.heard = Real.HANDS, 7, 0, []
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind(("127.0.0.1", Real.PORT))
        self.socket.settimeout(0.02)
        self.going, self.thread = True, threading.Thread(target=self.serve, daemon=True)
        self.thread.start()

    def serve(self):
        address, last = None, b""
        while self.going:
            try:
                packet, address = self.socket.recvfrom(2**16)
                if packet != last:
                    self.take(packet)
                last = packet
            except TimeoutError:
                pass
            if address:
                self.socket.sendto(self.status(), address)

    def take(self, packet):
        magic, entry, hand, active, count, _, *grip = REQUEST.unpack_from(packet)
        points = np.frombuffer(packet, "<f8", offset=REQUEST.size).reshape(count, 25)
        assert magic == b"G1C1" and count <= 256 and np.all(np.diff(points[:, 0]) > 0)
        self.heard.append((entry, hand, active, grip))
        if entry != self.entry or not count:
            return
        palms = np.tile(np.eye(4), (count, 2, 1, 1))
        palms[:, :, :3] = points[:, 1:].reshape(count, 2, 3, 4)
        turns = palms[..., :3, :3]
        assert np.allclose(turns.swapaxes(-1, -2) @ turns, np.eye(3), atol=1e-3)
        hands, late = self.robot.controller.hands, self.robot.controller.time - time.monotonic()
        hands.path, hands.active = (points[:, 0] + late, np.linalg.inv(WORLD) @ to_tcps(palms)), bool(active)
        shut = np.nan_to_num(grip) * (self.robot.closed - self.robot.opened)
        self.robot.grip = self.robot.opened + shut

    def status(self):
        measured = self.robot._state(self.robot.snapshot())
        controller, pelvis = self.robot.controller, WORLD @ [*self.robot.snapshot()[:2], 0, 1]
        tcps = Hands(0, np.array([np.eye(4)] * 2)).at(np.zeros(1))[0]
        for hand, row in enumerate(np.reshape(measured, (2, 10))):
            tcps[hand, :3] = np.column_stack([row[3:6], row[6:9], np.cross(row[3:6], row[6:9]), row[:3]])
        aim = controller.hands.at(np.array([controller.time]))[0]
        palms = [to_palms(WORLD @ poses)[:, :3].ravel() for poses in (tcps, aim)]
        shut = np.array(measured)[9::10]
        numbers = [*shut, time.monotonic(), *pelvis[:3], YAW, *palms[0], *palms[1]]
        return STATUS.pack(b"G1S1", self.mode, self.entry, self.problem, *numbers)

    def close(self):
        self.going = False
        self.thread.join()
        self.socket.close()
        self.robot.close()


class Eye(cameras.Camera):
    """A camera that always has a fresh frame."""

    rate, crop = 15, 0.9

    def __init__(self, name, **settings):
        self.name, self.settings = name, settings

    @property
    def newest(self):
        return np.full((480, 640, 3), 80, np.uint8), time.monotonic()

    def close(self):
        pass


@pytest.fixture
def onboard():
    onboard = Onboard()
    yield onboard
    onboard.close()


@pytest.fixture
def connect(monkeypatch):
    monkeypatch.setattr(station, "Camera", Eye)
    monkeypatch.setattr("builtins.input", lambda text: "")
    opened = []

    def connect(dry_run=False, **changes):
        opened.append(station.kind(CONFIG)({**CONFIG, **changes}, dry_run))
        opened[-1].finished = lambda instruction: False
        return opened[-1]

    yield connect
    for real in opened:
        if real.running:
            real.close()


def test_a_session_with_both_hands(onboard, connect, capsys):
    real = connect()
    real.report()
    assert "right hand: TCP at" in capsys.readouterr().out
    real.start()
    time.sleep(0.1)
    assert onboard.heard[-1][:3] == (7, 2, 0)  # the hands hold while the operator places the objects
    goal = WORLD @ in_front(*CONFIG["start"])
    distance, turn = apart(real.status.tcps, goal)
    pelvis = real.status.base[:2] - WORLD[:2, 3]
    assert np.abs(distance).max() < 0.05 + np.linalg.norm(pelvis) and turn.max() < 0.1

    service = Service()
    client.run(real, ["Go ahead."], 10, service)
    time.sleep(1)
    end = real._state(real.status.tcps, real.status)
    assert np.allclose(service.travel(end), 3 * 0.08, atol=0.02)
    assert np.all(np.array(end)[9::10] > 0.95)
    assert onboard.heard[-1][:3] == (7, 2, 0)  # the hands hold

    before = real.status.tcps.copy()
    real.leave()
    assert not real.running
    assert apart(real.status.tcps, before)[0].min() > 0.1  # back beside the body


def test_one_hand_uses_the_layout_of_a_single_arm(onboard, connect):
    settings = {view: CONFIG["cameras"][view] for view in ("left", "right")}
    real = connect(hands="right", cameras=settings)
    assert real.views == ("left",) and real.arm_order == ["single"]
    assert "right" in real.cameras["left"].settings["device"]
    real.start()
    left, service = real.status.tcps[LEFT].copy(), Service(["left"], ["single"])
    client.run(real, ["Go ahead."], 10, service)
    time.sleep(1)
    assert service.travel(real._state(real.status.tcps, real.status)) == pytest.approx(3 * 0.08, abs=0.02)
    assert apart(real.status.tcps[LEFT], left)[0] < 0.05
    entry, hand, active, grip = onboard.heard[-1]
    assert (hand, active) == (RIGHT, 0) and np.isnan(grip[LEFT]) and grip[RIGHT] == 1


def test_the_client_stops_when_the_robot_does(onboard, connect):
    real = connect()
    with pytest.raises(AttributeError):
        real.hold()  # nothing to hold yet
    real.start()
    onboard.entry += 1  # the operator pressed B
    time.sleep(0.1)
    with pytest.raises(RuntimeError, match="holds its hands"):
        real.measure()
    onboard.mode = 2
    time.sleep(0.1)
    with pytest.raises(RuntimeError, match="left the hands mode"):
        client.run(real, ["Go ahead."], 10, Service())
    onboard.going = False
    time.sleep(0.7)
    with pytest.raises(RuntimeError, match="does not answer"):
        real.measure()


def test_targets_are_checked_before_they_are_sent(onboard, connect, capsys):
    real = connect(dry_run=True)
    real.start()
    start, sent = np.array(real.measure()), len(onboard.heard)
    rows = np.tile(start, (16, 1))
    rows[:, 0] += np.linspace(0.005, 0.08, 16)
    rows = rows.tolist()
    for i, row in enumerate(rows):
        real.move_to(row, rows[i + 1 :], 1 / 30)
    printed = capsys.readouterr().out
    assert printed.count("left: moves +8.0") == 1 and len(onboard.heard) == sent
    real.dry_run = False
    for i in 0, 5:
        rows[i][0] += 0.05
        with pytest.raises(RuntimeError, match="a step of"):
            real.move_to(rows[0], rows[1:], 1 / 30)
        rows[i][0] -= 0.05
    rows[5][0] = float("nan")
    with pytest.raises(RuntimeError, match="not a finite number"):
        real.move_to(rows[0], rows[1:], 1 / 30)
    assert len(onboard.heard) == sent


def test_needs_the_program_and_allows_one_client(connect, onboard):
    connect()
    with pytest.raises(RuntimeError, match="Another program"):
        connect()


def test_says_when_the_program_does_not_run(connect):
    with pytest.raises(RuntimeError, match="g1_robot does not answer"):
        connect()
