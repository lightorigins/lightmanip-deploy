"""The AS2 with its learned controller in the simulation. No API key is needed."""

import dataclasses

import numpy as np
import pytest
from test_g1 import ROW, Service, go, state

from lightmanip import client, robots
from lightmanip.robots.as2 import controller
from lightmanip.simulation.station import Station
from lightmanip.simulation.tasks import TASKS, suited

AS2 = robots.load("as2")
FREE = dataclasses.replace(AS2, desk=(6, 0, 0.3))  # with nothing in its way


@pytest.fixture
def make():
    stations = []

    def make(robot=AS2, task="tray", seed=0, realtime=False):
        stations.append(Station(robot, TASKS[task], seed, realtime))
        return stations[-1]

    yield make
    for station in stations:
        station.close()


def measured(station):
    """Where the hand is, not its target."""
    return np.array(station._state(station.snapshot()))


def test_the_gains_fit_the_robot(make):
    moves = make(FREE).controller
    assert len(moves.stand) == moves.policy.get_outputs()[0].shape[1]
    assert np.allclose([AS2.home.get(joint, 0) for joint in controller.BODY["joints"]], moves.stand, atol=1e-4)


def test_weights_that_were_not_fetched_are_explained(monkeypatch, tmp_path, make):
    pointer = tmp_path / "as2_policy.onnx"
    pointer.write_text("version https://git-lfs.github.com/spec/v1")
    monkeypatch.setattr(controller, "WEIGHTS", pointer)
    with pytest.raises(RuntimeError, match="git lfs pull"):
        make()


@pytest.mark.parametrize("name", suited(AS2))
def test_every_task_begins_as_on_the_other_robots_table(make, name):
    """The dog stands at the table and holds its hand above it without touching anything."""
    for seed in range(4):
        ours, theirs = make(AS2, name, seed), make(robots.load("yam"), name, seed)
        for thing in ours.scene.looks:
            assert np.allclose(ours.position(thing), theirs.position(thing), atol=0.002), (seed, thing)
        assert not ours.succeeded() and ours.progress()[0] == 0
        assert np.linalg.norm(measured(ours)[:3] - controller.START[0]) < 0.02
        assert measured(ours)[9] < 0.02  # open


def test_stands_still(make):
    station = make()
    before = station.data.qpos[:3].copy()
    station.hold()
    station.advance(5)
    assert np.abs(station.data.qpos[:3] - before).max() < 0.05


@pytest.mark.parametrize(
    "move, walks", [([1, 0, 0], True), ([0, 0.8, 0], True), ([0.1, 0, -0.5], False), ([0.1, 0, 0.2], False)]
)
def test_the_body_brings_the_hand_to_its_target(make, move, walks):
    """Ahead, to the side, to the floor and up."""
    station = make(FREE)
    start = state(station)[0]
    go(station, {0: (start[:3] + move, start[3:9], 1)}, 0.15)
    station.advance(1)
    end = measured(station)
    assert np.linalg.norm(end[:3] - start[:3] - move) < 0.03
    assert np.allclose(end[3:9], start[3:9], atol=0.1)
    assert end[9] == pytest.approx(1, abs=0.02)
    assert (np.linalg.norm(station.data.qpos[:2]) > 0.15) == walks
    assert station.controller.missed == 0


def test_a_scripted_hand_puts_the_block_into_the_tray(make):
    station = make()
    desk, red, tray = np.array(AS2.desk), station.position("red"), station.position("tray")
    block = station._pose(station.snapshot()).body("red").xmat.reshape(3, 3)
    turn = (np.arctan2(block[1, 0], block[0, 0]) + np.pi / 4) % (np.pi / 2) - np.pi / 4  # along the block's edges
    turn = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
    down = (np.array([[0.5, 0, -0.866], [0, 1, 0]]) @ turn.T).ravel()
    for place, height, closed in [
        (red, 0.12, 0),
        (red, 0.015, 0),
        (red, 0.015, 1),
        (red, 0.15, 1),
        (tray, 0.15, 1),
        (tray, 0.05, 1),
        (tray, 0.05, 0),
        (tray, 0.20, 0),
    ]:
        go(station, {0: (desk + [place[0], place[1], height], down, closed)}, 0.15)
        station.advance(1)  # the body comes after
    assert station.succeeded()


def test_runs_under_the_client(make):
    station, service = make(FREE, realtime=True), Service(("left",), ("single",))
    client.run(station, ["Go ahead."], 10, service)
    station.stop()
    station.advance(1)
    end = station._state(station.snapshot())
    assert np.allclose(service.travel(end), 3 * 0.08, atol=0.02)
    assert end[9] > 0.95


def test_the_client_learns_that_the_robot_fell(make):
    station = make(FREE)
    station.move_to(station.measure(), [], ROW)
    station.data.qpos[3:7] = [0.7, 0.7, 0, 0]  # on its side
    station.advance(0.05)
    with pytest.raises(RuntimeError, match="fell"):
        station.measure()
