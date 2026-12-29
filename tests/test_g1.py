"""The G1 with its whole-body controller in the simulation. No API key is needed."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from lightmanip import client, robots
from lightmanip.hands import Hands, apart, poses, values
from lightmanip.robots.g1 import whole_body
from lightmanip.robots.g1.controller import START
from lightmanip.robots.g1.hands import LEFT, RIGHT, in_front
from lightmanip.robots.g1.whole_body import DT, Sensors, WholeBody, about_z
from lightmanip.simulation.station import Station
from lightmanip.simulation.tasks import TASKS

G1 = robots.load("g1")
FREE = dataclasses.replace(G1, desk=(4, 0, 0.68))  # with nothing in its way
ROW = 1 / 30


@pytest.fixture
def make():
    stations = []

    def make(robot=G1, task="tray", seed=0, realtime=False):
        stations.append(Station(robot, TASKS[task], seed, realtime))
        return stations[-1]

    yield make
    for station in stations:
        station.close()


def state(station):
    return np.reshape(station.measure(), (-1, 10))


def go(station, goals, speed=0.2):
    """Moves hands in straight lines, in chunks as the client plays them. goals: {hand: (position, axes, closed)}."""
    start = state(station)
    goal = start.copy()
    for hand, (place, axes, closed) in goals.items():
        goal[hand] = [*place, *axes, closed]
    chunks = max(int(np.ceil(apart(poses(start), poses(goal))[0].max() / speed / ROW / 16)), 1)
    share = np.arange(1, 16 * chunks + 1) / (16 * chunks)
    path = start + (share**3 * (10 - 15 * share + 6 * share**2))[:, None, None] * (goal - start)
    path[..., 9] = goal[:, 9]
    for rows in np.split(path, chunks):
        rows = rows.reshape(16, -1).tolist()
        for i, row in enumerate(rows):
            station.move_to(row, rows[i + 1 :], ROW)
            station.advance(0.03 if i % 3 else 0.04)
        station.measure()


def test_the_controller_repeats_a_recording():
    """The recording covers standing, moving the hands and a jump of the odometry."""
    data = np.load(Path(__file__).parent / "g1_replay.npz")
    body, targets = WholeBody(), data["targets"].astype(float)
    for tick, expected in enumerate(data["joints"]):
        sensors = Sensors(*(data[key][tick] for key in ("q", "dq", "imu", "gyro", "position", "yaw")))
        path = lambda ahead, tick=tick: targets[np.rint(tick + ahead / DT).astype(int)]  # noqa: E731
        assert np.allclose(body.step(sensors, path, data["active"][tick], RIGHT), expected, atol=1e-4)


def test_weights_that_were_not_fetched_are_explained(monkeypatch, tmp_path):
    pointer = tmp_path / "g1_whole_body.onnx"
    pointer.write_text("version https://git-lfs.github.com/spec/v1")
    monkeypatch.setattr(whole_body, "WEIGHTS", pointer)
    with pytest.raises(RuntimeError, match="git lfs pull"):
        WholeBody()


def test_stands_at_the_table_with_its_hands_in_front(make):
    station = make()
    distance, turn = apart(poses(state(station)), in_front(*START))
    assert distance.max() < 0.02 and turn.max() < 0.1
    before = station.data.qpos[:3].copy()
    assert 0.7 < before[2] < 0.82
    station.hold()
    station.advance(3)
    assert np.abs(station.data.qpos[:3] - before).max() < 0.05
    assert np.allclose(state(station)[:, 9], 0, atol=0.02)  # open


@pytest.mark.parametrize("name", TASKS)
def test_every_task_begins_as_on_the_other_robots_table(make, name):
    """The robot stands up to the table and raises its hands without touching anything."""
    for seed in range(2):
        ours, theirs = make(G1, name, seed), make(robots.load("yam"), name, seed)
        for thing in ours.scene.looks:
            assert np.allclose(ours.position(thing), theirs.position(thing), atol=0.002), (seed, thing)
        assert not ours.succeeded() and ours.progress()[0] == 0


@pytest.mark.parametrize(
    "moves", [{RIGHT: [0.8, 0, 0]}, {LEFT: [0.2, 0.1, -0.6]}, {LEFT: [0.3, 0, 0.2], RIGHT: [0.3, 0, -0.2]}]
)
def test_the_body_brings_the_hands_to_their_targets(make, moves):
    """A step away, near the floor, and with both hands. A hand that should stay gives way when the other is far."""
    station = make(FREE)
    start = state(station)
    go(station, {hand: (start[hand, :3] + move, start[hand, 3:9], 1) for hand, move in moves.items()})
    station.advance(1)
    end = np.reshape(station._state(station.snapshot()), (2, 10))  # measured, not the target
    for hand, move in moves.items():
        assert np.linalg.norm(end[hand, :3] - start[hand, :3] - move) < 0.03
    assert np.allclose(end[:, 9], [hand in moves for hand in (LEFT, RIGHT)], atol=0.02)
    assert station.data.qpos[2] > 0.35  # it may kneel, but does not fall


def test_a_scripted_hand_puts_the_block_into_the_tray(make):
    station = make()
    desk, red, tray = np.array(G1.desk), station.position("red"), station.position("tray")
    hand, down = LEFT if red[1] > 0 else RIGHT, [0.5, 0, -0.866, 0, 1, 0]
    block = station._pose(station.snapshot()).body("red").xmat.reshape(3, 3)
    turn = (np.arctan2(block[1, 0], block[0, 0]) + np.pi / 4) % (np.pi / 2) - np.pi / 4  # along the block's edges
    turn = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
    down = (np.reshape(down, (2, 3)) @ turn.T).ravel()
    for place, height, closed, speed in [
        (red, 0.12, 0, 0.25),
        (red, 0.018, 0, 0.12),
        (red, 0.018, 1, 0.12),
        (red, 0.018, 1, 0.12),
        (red, 0.15, 1, 0.15),
        (tray, 0.15, 1, 0.2),
        (tray, 0.05, 1, 0.12),
        (tray, 0.05, 0, 0.12),
        (tray, 0.05, 0, 0.12),
        (tray, 0.20, 0, 0.2),
    ]:
        go(station, {hand: (desk + [place[0], place[1], height], down, closed)}, speed)
    assert station.succeeded()


def test_a_chunk_goes_on_from_the_last_target():
    """The body trails. A chunk that started at the measured hand would pull it back."""
    start = in_front(*START)
    hands = Hands(0, start)
    rows = np.tile(np.column_stack([values(start), [0, 0]]), (16, 1, 1))
    rows[:, RIGHT, 0] += np.linspace(0.005, 0.08, 16)
    hands.follow(0, rows, ROW)
    path = hands.path
    hands.follow(ROW, rows[1:], ROW)
    assert hands.path is path  # the rest of the same chunk
    behind = hands.at(np.array([1.0]))[0]
    behind[RIGHT, 0, 3] -= 0.03
    assert np.allclose(hands.begin(behind)[RIGHT, :3, 3], rows[-1, RIGHT, :3], atol=1e-6)
    behind[RIGHT, 0, 3] -= 0.03  # too far to be the usual delay: something holds the hand
    assert np.allclose(hands.begin(behind)[RIGHT], behind[RIGHT]) and hands.slips == 1
    assert np.allclose(hands.at(np.array([1.0]))[0, LEFT], start[LEFT])


def test_the_path_does_not_pause_between_chunks():
    start = in_front(*START)
    hands, times = Hands(0, start), np.arange(0, 16 * ROW, 0.01)
    rows = np.tile(np.column_stack([values(start), [0, 0]]), (48, 1, 1))
    rows[:, RIGHT, 0] += 0.005 * np.arange(1, 49)  # 0.15 m/s
    path = []
    for chunk in range(3):
        now = 16 * ROW * chunk
        hands.follow(now, rows[16 * chunk : 16 * chunk + 16], ROW)
        path += [*hands.at(now + times)[:, RIGHT, 0, 3]]
    speeds = np.diff(path)[len(times) :] / 0.01
    assert speeds.mean() == pytest.approx(0.15, rel=0.05)
    assert speeds.max() < 0.25  # it does not have to catch up
    assert np.convolve(speeds, np.ones(10) / 10, "valid").min() > 0.09  # and at most rests for one row


def test_a_chunk_that_starts_elsewhere_is_joined_smoothly():
    start = in_front(*START)
    hands, there = Hands(0, start), start.copy()
    there[RIGHT, 0, 3] -= 0.06
    there[RIGHT, :3, :3] = there[RIGHT, :3, :3] @ about_z(0.3)
    rows = np.tile(np.column_stack([values(there), [0, 0]]), (16, 1, 1))
    hands.follow(1, rows, ROW)
    times = np.linspace(1, 1.5, 51)
    path = hands.at(times)
    assert np.allclose(path[0], start) and np.allclose(path[times > 1.34], there)
    distance, turn = apart(path[1:], path[:-1])
    assert distance.max() < 0.006 and turn.max() < 0.03
    assert np.allclose(path[:, LEFT], start[LEFT])


class Service:
    """Answers like the API: 16 rows that move each hand 8 cm ahead and close the gripper. Stops after three chunks."""

    def __init__(self, views=("top", "left", "right"), arms=("left", "right")):
        self.config = {"views": views, "arm_order": arms, "fps": 30, "block_hz": 15, "image_lead": 4, "chunk_size": 16}
        self.states = []

    def step(self, instruction, images, measured):
        assert len(images) == len(self.config["views"]) and all(image.startswith(b"\xff\xd8") for image in images)
        arms = len(self.config["arm_order"])
        self.states.append(np.reshape(measured, (arms, 10)))
        rows = np.tile([0.0, 0, 0, 1, 0, 0, 0, 1, 0, 1], (16, arms))
        rows[:, ::10] = np.linspace(0.005, 0.08, 16)[:, None]
        stop, step = len(self.states) > 3, len(self.states) - 1
        return {"step": step, "stop": stop, "moving": [True] * arms, "relative_actions": rows.tolist()}

    def close(self):
        pass

    def travel(self, end):
        """How far each hand has gone along its fingers since the first observation."""
        return np.sum((np.reshape(end, (-1, 10)) - self.states[0])[:, :3] * self.states[0][:, 3:6], axis=1)


def test_runs_under_the_client(make):
    station, service = make(FREE, realtime=True), Service()
    client.run(station, ["Go ahead."], 10, service)
    station.stop()
    station.advance(1)
    end = station._state(station.snapshot())
    assert np.allclose(service.travel(end), 3 * 0.08, atol=0.02)
    assert np.all(np.array(end)[9::10] > 0.95)


def test_the_client_learns_that_the_robot_cannot_go_on(make):
    station = make(FREE)
    row = station.measure()
    station.controller.body.tripped = True
    with pytest.raises(RuntimeError, match="stopped following"):
        station.move_to(row, [], ROW)
    station.controller.body.tripped = False
    station.data.qpos[2] = 0.1
    station.advance(0.03)
    with pytest.raises(RuntimeError, match="fell"):
        station.measure()


def test_the_client_learns_that_the_physics_has_stopped(make):
    station = make(FREE, realtime=True)
    station.controller.cycle = lambda data: 1 / 0
    station.thread.join(1)
    with pytest.raises(RuntimeError, match="simulation has stopped"):
        station.measure()
