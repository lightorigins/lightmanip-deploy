import base64
import io
import json
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

import mujoco
import numpy as np
import pytest
from PIL import Image

from lightmanip import client, robots
from lightmanip.simulation import run
from lightmanip.simulation.play import root_cause
from lightmanip.simulation.station import Station
from lightmanip.simulation.tasks import BLUE, RED, TASKS, TRAY, Task, in_tray

YAM = robots.load("yam")
ROW = 1 / 30  # seconds between two rows at time scale 1
DOWN = [0, 0, -1, 0, 1, 0]  # fingers straight down, jaw along Y
STILL = [0, 0, 0, 1, 0, 0, 0, 1, 0]  # a relative pose that does not move the hand


def table(scene, rng):
    scene.box("tray", TRAY, (0.42, 0.005), BLUE)
    scene.block("red", (0.36, -0.215), 0, RED)


ONE_BLOCK = Task("Put the red block into the tray.", table, in_tray)


@pytest.fixture
def station():
    station = Station(YAM, ONE_BLOCK, realtime=False)
    yield station
    station.close()


def play(station, start, goal, closed, seconds):
    """Moves the right hand along a line. The left arm stays."""
    rows = round(seconds / 0.03)
    for k in range(1, rows + 1):
        point = np.array(start) + (np.array(goal) - start) * k / rows
        station.move_to([*station.measure()[:9], 0, *point, *DOWN, closed], [], ROW)
        station.advance(0.03)
    return goal


def test_state_follows_the_api_convention(station):
    state = np.array(station.measure()).reshape(2, 10)
    assert np.allclose(state[0], state[1], atol=2e-3)  # both arms at home, each in its own base frame
    assert np.allclose(state[:, 9], 0, atol=0.01)  # open
    for x, y in zip(state[:, 3:6], state[:, 6:9], strict=True):
        assert np.allclose([x @ x, y @ y, x @ y], [1, 1, 0], atol=1e-6)
        assert x[0] > 0 and x[2] < 0  # fingertips point forward and down
        assert np.allclose(y, [0, 1, 0], atol=0.01)  # the jaw opens left and right


@pytest.mark.parametrize("name", robots.names())
def test_the_tcp_is_at_the_front_end_of_the_fingertips(name):
    """That is how the API defines it. Behind them, a hand turns about the wrong point and pushes into the table."""
    robot = robots.load(name)
    model = robot.model().compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    for arm in robot.arms:
        site, finger = data.site(f"{arm.name}_tcp"), model.joint(arm.finger).bodyid[0]
        reach = []
        for geom in np.flatnonzero((model.geom_bodyid == finger) & (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)):
            mesh = model.mesh(model.geom_dataid[geom])
            points = model.mesh_vert[mesh.vertadr[0] : mesh.vertadr[0] + mesh.vertnum[0]].astype(float)
            points = np.einsum("ij,nj->ni", data.geom_xmat[geom].reshape(3, 3), points) + data.geom_xpos[geom]
            reach.append(np.einsum("ni,i->n", points - site.xpos, site.xmat.reshape(3, 3)[:, 0]).max())
        assert max(reach) == pytest.approx(0, abs=0.002)


def test_targets_are_reached_and_impossible_ones_are_counted(station):
    goal = play(station, station.measure()[10:13], [0.40, 0.10, 0.10], 0, 2.0)
    station.advance(0.5)
    state = np.array(station.measure()[10:])
    assert np.linalg.norm(state[:3] - goal) < 0.005
    assert np.allclose(state[3:9], DOWN, atol=0.02)
    assert station.controller.missed == 0
    station.move_to([*station.measure()[:10], 2, 0, 0, *DOWN, 0], [], ROW)
    assert station.controller.missed == 1


@pytest.mark.parametrize("time_scale", [0.5, 1, 1.5])
def test_the_arms_follow_the_rows_closely(station, time_scale):
    interval = ROW / time_scale
    middle = np.array([0.38, 0, 0.12])
    turn = [np.pi * k / 45 for k in range(120)]  # a circle of 12 cm in 3 seconds
    path = middle + [[0.06 * np.sin(t), 0.06 * np.cos(t), 0.03 * np.sin(2 * t)] for t in turn]
    rows = [[*point, *DOWN, 0] * 2 for point in path]
    for _ in range(60):  # to the start
        station.move_to(rows[0], [], ROW)
        station.advance(0.03)
    errors, ticks = [], 0  # the station moves in ticks of 10 ms, so it is a little before or after a row
    for k in range(100):
        station.move_to(rows[k], rows[k + 1 :], interval)
        step = round((k + 1) * interval / 0.01) - ticks
        station.advance(step * 0.01)
        ticks += step
        if k >= 30:
            now = ticks * 0.01 / interval
            here = [np.interp(now, range(len(path)), axis) for axis in path.T]
            errors.append(np.array(station.measure()).reshape(2, 10)[:, :3] - here)
    assert np.abs(errors).max() < 0.003
    station.hold()
    station.advance(1)
    held = station.snapshot()[station.ik.qpos]
    assert np.allclose(held, station.controller.position, atol=1e-4)  # the arms' weight does not pull them down


def test_a_scripted_hand_puts_the_block_into_the_tray(station):
    assert not station.succeeded()
    level = 0.0  # height of the block's middle in the arm's base frame
    at = play(station, station.measure()[10:13], [0.36, 0.09, 0.12], 0, 1.5)
    at = play(station, at, [0.36, 0.09, level], 0, 1.0)
    at = play(station, at, at, 1, 0.8)
    assert 0.4 < station.measure()[19] < 0.7  # closed on the block, not all the way
    at = play(station, at, [0.36, 0.09, 0.15], 1, 1.0)
    assert station.position("red")[2] > 0.14
    at = play(station, at, [0.42, 0.31, 0.12], 1, 1.5)
    at = play(station, at, [0.42, 0.31, 0.04], 1, 0.8)
    assert not station.succeeded()  # still held
    at = play(station, at, at, 0, 0.6)
    play(station, at, [0.42, 0.31, 0.16], 0, 0.8)
    assert station.succeeded()


def test_a_block_beside_a_turned_tray_is_not_in_it():
    def turned(scene, rng):
        scene.box("tray", TRAY, (0.42, 0.005), BLUE, np.pi / 4)
        scene.block("red", (0.42 + 0.07, 0.005 + 0.09), 0, RED)

    station = Station(YAM, ONE_BLOCK._replace(objects=turned), realtime=False)
    assert np.all(np.abs(station.position("red") - station.position("tray"))[:2] < TRAY[:2])
    assert not station.succeeded()
    station.close()


@pytest.mark.parametrize("name", TASKS)
def test_every_layout_is_in_reach_at_rest_and_not_yet_done(name):
    for seed in range(8):
        station = Station(YAM, TASKS[name], seed, realtime=False)
        before = {thing: station.position(thing) for thing in station.scene.looks}
        station.advance(0.2)
        for thing, at in before.items():
            assert np.linalg.norm(station.position(thing) - at) < 0.002, (seed, thing)
            assert -0.001 < at[2] < 0.03, (seed, thing)
            assert np.hypot(at[0], abs(at[1]) - 0.305) < 0.55, (seed, thing)  # from one of the two bases
        assert not station.succeeded() and station.progress()[0] == 0
        station.close()


class Service(BaseHTTPRequestHandler):
    """Answers one instruction like the API: the right hand moves 5 mm a row along its jaw, the left keeps still."""

    protocol_version = "HTTP/1.1"
    config: ClassVar = {
        "views": ["top", "left", "right"],
        "fps": 30,
        "chunk_size": 16,
        "block_hz": 15,
        "image_lead": 4,
        "layout_id": "abc",
        "arm_order": ["left", "right"],
        "pose_frame": "tcp",
        "state_dim": 20,
        "action_dim": 20,
    }

    def reply(self, status, value=None):
        body = b"" if value is None else json.dumps(value).encode()
        self.send_response(status)
        self.send_header("X-Request-Id", "request-42")
        if self.command == "POST" and self.headers["X-Session-ID"] == "NEW_SESSION":
            self.send_header("X-Session-ID", "session-1")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        other = dict(self.config, views=["left"], layout_id="other")
        self.reply(200, dict(self.config, layouts=[other, self.config]))

    def do_DELETE(self):
        self.server.deleted.append(self.path)
        self.reply(204)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.headers["X-Session-ID"], body))
        rows = [[*STILL, 0, 0, 0.005 * (k + 1), 0, *STILL[3:], 1] for k in range(16)]
        self.reply(
            200,
            {
                "step": body["step"],
                "relative_actions": rows,
                "moving": [False, True],
                "stop": body["step"] == 3,
                "pose_frame": "tcp",
                "fps": 30,
                "image_lead": body["image_lead"],
            },
        )

    def log_message(self, *_):
        pass


def test_the_client_runs_the_station_against_a_local_service(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Service)
    server.requests, server.deleted = [], []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("LIGHT_API_BASE", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("LIGHT_API_KEY", "test")
    station = Station(YAM, ONE_BLOCK)
    measured, targets, measure, move_to = [], [], station.measure, station.move_to
    photos, photograph = [], station._photograph
    ninth_row = threading.Event()

    def slow_render(views, qpos):
        photos.append(qpos)
        if len(photos) == 2:
            assert ninth_row.wait(timeout=2), "image rendering blocked the next row"
        return photograph(views, qpos)

    def send(row, upcoming, interval):
        targets.append(row)
        if len(targets) == 9:
            ninth_row.set()
        move_to(row, upcoming, interval)

    monkeypatch.setattr(station, "_photograph", slow_render)
    monkeypatch.setattr(station, "measure", lambda: measured.append(measure()) or measured[-1])
    monkeypatch.setattr(station, "move_to", send)
    try:
        reply = client.run(station, ["Move."], max_steps=10)
    finally:
        station.close()
        server.shutdown()
    assert reply["stop"] and server.deleted == ["/v1/manipulation/sessions/session-1"]
    sessions, bodies = zip(*server.requests, strict=True)
    assert sessions == ("NEW_SESSION", "session-1", "session-1", "session-1")
    assert [body["step"] for body in bodies] == [0, 1, 2, 3]
    assert [body["image_lead"] for body in bodies] == [0, 4, 4, 4]
    assert bodies[0]["layout_id"] == "abc"
    first = bodies[0]["state"]
    joins = [first, *measured[:-1]]
    for qpos, body in zip(photos, bodies, strict=True):
        station.data.qpos[:] = qpos
        assert body["state"] == measure()
    assert len(targets) == 16 * len(joins) == 48
    for here, begin, last in zip(joins, targets[::16], targets[15::16], strict=True):
        assert np.allclose(np.subtract(begin[10:13], here[10:13]), [0, 0.005, 0], atol=1e-3)  # from where the hand is
        assert np.allclose(np.subtract(last[10:13], here[10:13]), [0, 0.08, 0], atol=2e-3)
        assert np.allclose([begin[:9], last[:9]], [first[:9]] * 2, atol=1e-9)  # the left arm keeps its first target
    for image in bodies[0]["images"]:
        assert Image.open(io.BytesIO(base64.b64decode(image))).size == (640, 480)
    assert len(bodies[0]["images"]) == 3


def test_a_late_reply_starts_where_the_last_chunk_ended():
    """The arms slip while they wait, and a session answers with a chunk that keeps still."""
    begun, targets = time.monotonic(), []

    class Session:
        config: ClassVar = {"views": ["top"], "fps": 300, "chunk_size": 16, "block_hz": 150, "image_lead": 4}

        def step(self, *_):
            time.sleep(0.2)
            still = [*STILL, 0, *STILL, 0]
            return {
                "step": len(targets) // 16,
                "relative_actions": [still] * 16,
                "moving": [False, True],
                "stop": False,
            }

        def close(self):
            pass

    class Robot(client.Robot):
        def observe(self, views):
            return [], self.measure()

        def measure(self):
            moved = targets and time.monotonic() - self.moved > 0.1
            return [0.4, 0.3, 0.2, *DOWN, 0, 0.5 if moved else 0.4, -0.3, 0.2, *DOWN, 0]

        def move_to(self, row, upcoming, interval):
            self.moved = time.monotonic()
            targets.append(row)

        def hold(self):
            pass

    client.run(Robot(), ["Wait."], max_steps=4, session=Session())
    assert time.monotonic() - begun > 0.6 and len(targets) == 64
    assert np.allclose([row[10:13] for row in targets], [0.4, -0.3, 0.2])


@pytest.mark.parametrize("time_scale", [0.5, 2])
def test_the_time_scale_changes_only_when_the_rows_run(time_scale):
    """The images are taken after the same row and the requests are the same. Only the clock is stretched."""

    def play(**scale):
        log, sent = [], []

        class Session:
            config: ClassVar = {"views": ["top"], "fps": 60, "chunk_size": 16, "block_hz": 30, "image_lead": 4}

            def step(self, *request):
                sent.append(request)
                rows = [[*STILL[:2], 0.001 * k, *STILL[3:], 0] for k in range(16)]
                return {"step": len(sent) - 1, "relative_actions": rows, "moving": [True], "stop": len(sent) == 4}

            def close(self):
                pass

        class Robot(client.Robot):
            now = 0  # its own clock, so a busy computer changes nothing

            def time(self):
                return self.now

            def wait(self, moment):
                self.now = max(self.now, moment)

            def observe(self, views):
                log.append("images")
                return [b"image"], self.measure()

            def measure(self):
                return [0.4, 0, 0.2, *DOWN, 0]

            def move_to(self, row, upcoming, interval):
                log.append((row, len(upcoming), interval, self.now))

            def hold(self):
                pass

        client.run(Robot(), ["Move."], max_steps=9, session=Session(), **scale)
        rows = [entry for entry in log if entry != "images"]
        images = [k for k, entry in enumerate(log) if entry == "images"]
        seconds = [chunk[-1][3] - chunk[0][3] for chunk in (rows[:16], rows[16:32], rows[32:])]
        return sent, images, [row[:2] for row in rows], {row[2] for row in rows}, seconds

    plain, scaled = play(), play(time_scale=time_scale)
    assert scaled[:3] == plain[:3] and len(plain[2]) == 48
    assert plain[1] == [0, 9, 26, 43]  # at the start, then after row 8 of each chunk
    assert plain[3] == {1 / 60} and scaled[3] == {1 / 60 / time_scale}
    assert np.allclose(plain[4], 15 / 60) and np.allclose(scaled[4], 15 / 60 / time_scale)


def test_one_step_plays_one_complete_chunk_and_never_prefetches(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    state = [*STILL, 0] * 2
    (tmp_path / "state.json").write_text(json.dumps(state))
    for view in client.Recorded.views:
        (tmp_path / f"{view}.jpg").write_bytes(view.encode())

    class Session:
        config = Service.config

        def step(self, instruction, images, actual):
            assert list(images) == [b"top", b"left", b"right"]
            assert actual == state
            events.append("step")
            return {"step": 0, "relative_actions": [state] * 16, "moving": [False, False], "stop": False}

        def close(self):
            events.append("close")

    events = []
    robot = client.Recorded()
    monkeypatch.setattr(robot, "move_to", lambda row, upcoming, interval: events.append(len(upcoming)))
    monkeypatch.setattr(robot, "hold", lambda: events.append("hold"))
    client.run(robot, ["Wait."], max_steps=1, session=Session(), time_scale=10)
    assert events == ["step", *range(15, -1, -1), "hold", "close"]


def test_a_time_scale_of_zero_is_refused_before_a_session_starts():
    with pytest.raises(ValueError, match="time_scale"):
        client.run(None, ["Move."], max_steps=1, time_scale=0)


def test_a_row_is_placed_in_the_frame_of_the_hand():
    start = [0.4, 0.1, 0.2, *DOWN, 0.3]
    assert np.allclose(client.place([*STILL, 0.7], start), [*start[:9], 0.7])  # the gripper value is absolute
    ahead = [0.05, 0.02, 0.01, 0, 1, 0, -1, 0, 0, 0]  # 5 cm to the fingertips, 2 cm along the jaw, a quarter turn
    assert np.allclose(client.place(ahead, start), [0.41, 0.12, 0.15, 0, 1, 0, 0, 0, 1, 0])


def test_a_hand_on_the_table_is_not_sent_ever_deeper():
    station = Station(YAM, ONE_BLOCK, realtime=False)
    play(station, station.measure()[10:13], [0.35, 0, 0.03], 0, 2)
    chunk = [[*STILL, 0, 0.005 * (k + 1), 0, 0, *STILL[3:], 0] for k in range(16)]  # 8 cm towards the fingertips
    for _ in range(6):
        start = station.measure()
        targets = [client.place(row, start) for row in chunk]
        for k, row in enumerate(targets):
            station.move_to(row, targets[k + 1 :], ROW)
            station.advance(0.03)
    station.close()
    assert targets[-1][12] > YAM.desk[2] - 0.09  # at most one chunk below the table


@pytest.mark.draws
@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs FFmpeg")
def test_the_video_ends_with_the_run(monkeypatch, tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Service)
    server.requests, server.deleted = [], []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("LIGHT_API_BASE", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("LIGHT_API_KEY", "test")
    out, film = tmp_path / "run", Station._film

    def slow_film(station, write):  # like a computer without a graphics card
        time.sleep(1)
        film(station, write)

    monkeypatch.setattr(Station, "_film", slow_film)
    with pytest.raises(SystemExit) as end:
        run.main(["--headless", "--task", "tray", "--max-steps", "2", "--out", str(out)])
    server.shutdown()
    result = json.loads((out / "result.json").read_text())
    assert end.value.code == 0 and result["steps"] == 2 and not result["success"]
    assert result["observation_to_reply_ms"]["max"] >= result["round_trip_ms"]["max"]
    assert 0 < result["row_interval_ms"]["p95"] <= result["row_interval_ms"]["max"]
    count = ["-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0"]
    frames = int(subprocess.check_output(["ffprobe", "-v", "error", *count, str(out / "run.mp4")]))
    assert abs(frames - 25 * result["seconds"]) < 5


def test_the_reported_error_is_the_first_one(monkeypatch):
    class Busy(Service):
        def do_POST(self):
            if json.loads(self.rfile.read(int(self.headers["Content-Length"])))["step"]:
                return self.reply(429, "busy")
            return self.reply(
                200,
                {
                    "step": 0,
                    "relative_actions": [[*STILL, 0] * 2] * 16,
                    "moving": [False] * 2,
                    "stop": False,
                    "pose_frame": "tcp",
                    "fps": 30,
                    "image_lead": 0,
                },
            )

        def do_DELETE(self):
            self.reply(404, "gone")

    class Still(client.Robot):
        def observe(self, views):
            return [b"image"] * len(views), self.measure()

        def measure(self):
            return [*STILL, 0] * 2

        def move_to(self, row, upcoming, interval):
            pass

        def hold(self):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Busy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("LIGHT_API_BASE", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("LIGHT_API_KEY", "test")
    with pytest.raises(RuntimeError) as caught:
        client.run(Still(), ["Move."], max_steps=3)
    server.shutdown()
    assert "HTTP 429" in str(root_cause(caught.value))
    assert "request-42" in str(root_cause(caught.value))


@pytest.mark.parametrize(
    "bad",
    [
        {"step": 2},
        {"pose_frame": "flange"},
        {"moving": [True]},
        {"relative_actions": [[0] * 20] * 15},
        {"relative_actions": [[0] * 10] * 16},
        {"relative_actions": [[float("nan")] * 20] * 16},
    ],
)
def test_invalid_response_never_advances_the_step(monkeypatch, bad):
    def call(self, method, *args):
        if method == "GET":
            return {"layouts": [Service.config]}
        self.id = "first"
        return {
            "step": 0,
            "relative_actions": [[*STILL, 0] * 2] * 16,
            "moving": [True, False],
            "stop": False,
            "pose_frame": "tcp",
            "fps": 30,
            "image_lead": 0,
        } | bad

    monkeypatch.setenv("LIGHT_API_BASE", "http://127.0.0.1")
    monkeypatch.setattr(client.Session, "call", call)
    session = client.Session(client.Robot.views, client.Robot.arm_order)
    with pytest.raises(RuntimeError, match="Invalid"):
        session.step("Wait.", [b"image"] * 3, [*STILL, 0] * 2)
    assert session.next_step == 0


@pytest.mark.parametrize("status", [200, 429])
def test_a_rejected_first_request_is_only_sent_again_when_the_service_was_busy(monkeypatch, tmp_path, status):
    class Rejected(Service):
        def do_POST(self):
            self.server.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(status)
            self.send_header("X-Request-Id", "first-reply")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

    monkeypatch.setattr("lightorigins.manipulation.PAUSES", (0.01, 0.01))
    monkeypatch.setattr(run, "write_video", lambda *args: None)
    monkeypatch.setattr(run.shutil, "which", lambda name: name)
    monkeypatch.setattr(Station, "_photograph", lambda self, views, qpos: [b"image"] * len(views))
    with ThreadingHTTPServer(("127.0.0.1", 0), Rejected) as server:
        server.requests = []
        threading.Thread(target=server.serve_forever, daemon=True).start()
        monkeypatch.setenv("LIGHT_API_BASE", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setenv("LIGHT_API_KEY", "test")
        try:
            with pytest.raises(SystemExit) as exit_info:
                run.main(["--headless", "--out", str(tmp_path)])
        finally:
            server.shutdown()
    result = json.loads((tmp_path / "result.json").read_text())
    assert exit_info.value.code == 1
    assert result["steps"] == len(server.requests) == (3 if status == 429 else 1)
    assert {body["step"] for body in server.requests} == {0}
    assert result["row_interval_ms"] is None
    assert "first-reply" in result["error"]
    assert ("Missing X-Session-ID" if status == 200 else "HTTP 429") in result["error"]


def test_home_is_inside_the_joint_limits(station):
    low, high = station.ik.limits.transpose(2, 0, 1)
    home = station.ik.home[station.ik.qpos]
    assert np.all((home > low) & (home < high))
    assert np.allclose(station.position("tray")[2], 0, atol=1e-3)


def test_the_layout_has_to_fit_the_cameras_and_the_arms(monkeypatch):
    one = dict(Service.config, views=["left", "top"], arm_order=["single"], layout_id="one")
    monkeypatch.setenv("LIGHT_API_KEY", "test")
    monkeypatch.setattr(client.Session, "call", lambda *_: {"layouts": [one, Service.config]})
    assert client.Session(("top", "left"), ("single",)).config["layout_id"] == "one"
    assert client.Session(YAM.views, ["left", "right"]).config["layout_id"] == "abc"
    with pytest.raises(RuntimeError, match="No TCP layout"):
        client.Session(("top", "left"), ("left", "right"))
