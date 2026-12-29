import asyncio
import json
import os
import struct
import threading
import time

import numpy as np
import pytest
from aiohttp import ClientSession, WSServerHandshakeError
from aiohttp.test_utils import TestClient, TestServer

from lightmanip import client, robots
from lightmanip.robots.yam import EGO_HEIGHT
from lightmanip.simulation import pages, run, site, tasks
from lightmanip.simulation import studio as server
from lightmanip.simulation.show import Show
from lightmanip.simulation.site import Visited, application
from lightmanip.simulation.stage import Stage
from lightmanip.simulation.tasks import BOX, PARTS, TASKS, inside

YAM = robots.load("yam")


@pytest.fixture
def cell(request):
    task, seed = getattr(request, "param", ("pack", 0))
    made = Stage(YAM, TASKS[task], seed)
    yield made
    made.close()


def put(cell, name, position):
    """Places a loose body, lets it fall, and gives it time to come to rest."""
    joint = cell.model.body(name).jntadr[0]
    with cell.lock:
        cell.data.qpos[cell.model.jnt_qposadr[joint] :][:3] = position + YAM.desk
        cell.data.qvel[cell.model.jnt_dofadr[joint] :][:6] = 0


def test_the_same_layout_number_gives_the_same_layout():
    places = []
    for seed in (3, 3, 4):
        cell = Stage(YAM, TASKS["pack"], seed)
        places.append([cell.position(name) for name in sorted(cell.scene.parts)])
        cell.close()
    assert np.allclose(places[0], places[1], atol=1e-4)
    assert not np.allclose(places[0], places[2], atol=1e-2)


def test_pack_counts_the_parts_in_the_box_and_is_done_with_the_last(cell):
    assert len(cell.scene.parts) == len(PARTS)
    box = cell.position("box")
    spots = [(x, y) for x in (-0.04, 0.04) for y in (-0.07, 0, 0.07)]
    for count, (name, (x, y)) in enumerate(zip(cell.scene.parts, spots, strict=True), 1):
        put(cell, name, box + [x, y, 0.05])
        time.sleep(0.5)
        assert cell.progress() == (count, len(PARTS))
    assert cell.succeeded()
    put(cell, "nut", box + [0, 0.25, 0.03])
    time.sleep(0.4)
    assert not cell.succeeded()


def test_walls_and_parts_do_not_go_through_each_other(cell):
    box = cell.position("box")
    put(cell, "nut", box + [BOX[0], 0, 0.12])  # onto the wall itself
    time.sleep(1)
    at = cell.position("nut", "box")
    assert at[2] > 0.005  # above the box's floor, or outside on the table
    assert inside(cell, cell.scene, "nut", "box") or abs(at[0]) > BOX[0]


@pytest.mark.parametrize("cell", [("sort", 1)], indirect=True)
def test_sort_wants_each_kind_in_its_own_box(cell):
    for name, kind in cell.scene.parts.items():
        wrong = "grey box" if kind == "gear" else "blue box"
        put(cell, name, cell.position(wrong) + [0.03 if name[-1] in "02" else -0.03, 0, 0.05])
    time.sleep(0.6)
    assert cell.progress() == (0, 4)
    for name, kind in cell.scene.parts.items():
        right = "blue box" if kind == "gear" else "grey box"
        put(cell, name, cell.position(right) + [0.03 if name[-1] in "02" else -0.03, 0, 0.12])
    time.sleep(0.8)
    assert cell.progress() == (4, 4) and cell.succeeded()


@pytest.mark.parametrize("cell", [("lift", 0)], indirect=True)
def test_lift_needs_both_hands_at_the_box(cell):
    where, up = cell.position, np.array([0, 0, 0.1])
    hands = {"left": [0, 0.118, 0.05], "right": [0, -0.118, 0.05]}
    # As if the box with its parts were in the air.
    cell.position = lambda name, frame=None: where(name, frame) + (up if frame is None else 0)
    cell.hands = lambda frame: [np.array(at) for at in hands.values()]
    assert tasks.lifted(cell, cell.scene) == (1, 1)
    hands["right"] = [0, -0.3, 0.05]
    assert tasks.lifted(cell, cell.scene) == (0, 1)
    hands["right"], up[2] = [0, -0.118, 0.05], 0.03
    assert tasks.lifted(cell, cell.scene) == (0, 1)


def test_frame_and_plan_are_in_the_same_frame(cell):
    plan, frame = np.array(cell.plan([cell.measure()] * 16)), cell.frame()
    assert plan.shape == (2, 16, 3)
    assert np.allclose(plan[:, 0], frame[:6].reshape(2, 3), atol=2e-3)
    assert len(frame) == 6 + 7 * cell.model.nbody


def test_the_ego_camera_looks_down_at_the_middle_of_the_table(cell):
    camera = cell._pose(cell.snapshot()).body("top_camera")
    at, axes = camera.xpos - YAM.desk, camera.xmat.reshape(3, 3)
    assert np.isclose(at[2], EGO_HEIGHT)
    assert np.allclose(axes[:, 0], [0, -1, 0], atol=1e-4)  # the picture is level
    assert np.allclose(at - axes[:, 2] * at[2] / axes[2, 2], [0.396, 0, 0], atol=1e-3)


def test_the_page_gets_the_robot_but_not_the_shapes_that_it_draws_itself(cell):
    scene = json.loads(json.dumps(cell.describe()))
    assert scene["arms"] == ["left", "right"] and list(scene["cameras"]) == ["top", "left", "right"]
    loose = {scene["bodies"].index(name) for name in scene["looks"]}
    assert len(loose) == len(PARTS) + 1 and not loose & {shape["body"] for shape in scene["shapes"]}
    contents, _ = cell.meshes()
    assert {shape["mesh"] for shape in scene["shapes"] if shape["kind"] == "mesh"} == set(contents)
    white = next(shape for shape in scene["shapes"] if shape.get("mesh") == "link2")
    assert np.allclose(white["color"], [0.86, 0.86, 0.85]) and white["metal"] == 0


def test_meshes_are_the_models_own(cell):
    contents, data = cell.meshes()
    m = cell.model
    for i in range(m.nmesh):
        entry = contents[m.mesh(i).name]
        vertices = np.frombuffer(data, "<f4", 6 * entry["vertices"], entry["offset"]).reshape(-1, 6)
        index = np.frombuffer(data, "<u4", entry["indices"], entry["offset"] + 24 * entry["vertices"])
        faces = m.mesh_face[m.mesh_faceadr[i] :][: m.mesh_facenum[i]]
        assert np.allclose(vertices[index, :3], m.mesh_vert[m.mesh_vertadr[i] + faces.ravel()])
        assert np.allclose(np.linalg.norm(vertices[:, 3:], axis=1), 1, atol=1e-3)


# The server, with a page and a model that are made up


class Model:
    """In place of the API's session: keeps the arms still and remembers the pictures."""

    config = {"views": ["top", "left", "right"], "fps": 30, "image_lead": 4, "block_hz": 15, "chunk_size": 16}
    seen, stop_after = [], 3

    def __init__(self, views, arm_order):
        assert tuple(views) == YAM.views and list(arm_order) == ["left", "right"]
        self.next_step = 0
        Model.seen = []

    def step(self, instruction, images, state):
        Model.seen.append((instruction, images))
        self.next_step += 1
        row = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0] * 2
        stop = self.next_step >= Model.stop_after
        return {"step": self.next_step, "stop": stop, "moving": [False, False], "relative_actions": [row] * 16}

    def close(self):
        pass


def with_page(monkeypatch, talk, origin=None, key="none"):
    """Runs the server and talk(studio, socket) in one event loop."""
    monkeypatch.setenv("LIGHT_API_BASE", "http://127.0.0.1:9")
    monkeypatch.setenv("LIGHT_API_KEY", key)
    if not key:
        monkeypatch.delenv("LIGHT_API_KEY")
    monkeypatch.setattr(client, "Session", Model)
    monkeypatch.setattr(server, "PATIENCE", 0.5)

    async def main():
        studio = server.Studio()
        async with TestClient(TestServer(application(studio))) as page:
            url = str(page.make_url("/")).rstrip("/")
            async with page.ws_connect("/socket", headers={"Origin": origin or url}, max_msg_size=2**24) as socket:
                await asyncio.wait_for(talk(studio, socket), 20)

    asyncio.run(main())


async def until(socket, wanted, answer=lambda data: None):
    """Reads messages up to a text message that is wanted. answer gets the binary ones."""
    while True:
        message = await socket.receive()
        if isinstance(message.data, bytes):
            if reply := answer(message.data):
                await reply
        elif message.data is None:
            raise AssertionError("The server has closed the connection")
        elif wanted(found := json.loads(message.data)):
            return found


START = {"do": "start", "instruction": "Put it away.", "max_steps": 5, "time_scale": 1}


def test_the_model_gets_the_pages_pictures(monkeypatch):
    async def talk(studio, socket):
        scene = await until(socket, lambda m: m["type"] == "scene")
        assert scene["task"] == "tray" and set(scene["tasks"]) == set(TASKS)

        def develop(data):
            kind, shot = struct.unpack_from("<2f", data)
            if kind == server.SHOOT:
                return socket.send_bytes(struct.pack("<4I", int(shot), 3, 4, 5) + b"TOP" + b"LEFT" + b"RIGHT")

        await socket.send_json(START)
        plan = await until(socket, lambda m: m["type"] == "plan", develop)
        assert np.shape(plan["arms"]) == (2, 16, 3)
        end = await until(socket, lambda m: m["type"] == "run" and m["state"] == "ended", develop)
        assert end["step"] == 3 and end["fallbacks"] == 0 and not end["failed"]
        assert end["reason"] == "the model says that it is done"

    with_page(monkeypatch, talk)
    assert Model.seen[0] == ("Put it away.", [b"TOP", b"LEFT", b"RIGHT"])


@pytest.mark.draws
def test_mujoco_draws_when_the_page_does_not_answer(monkeypatch):
    async def talk(studio, socket):
        await socket.send_json({**START, "max_steps": 1})
        end = await until(socket, lambda m: m["type"] == "run" and m["state"] == "ended")
        assert end["fallbacks"] == 1

    with_page(monkeypatch, talk)
    assert all(image[:2] == b"\xff\xd8" for image in Model.seen[0][1])


def test_another_page_takes_over_when_the_first_does_not_answer(monkeypatch):
    monkeypatch.setattr(Stage, "_photograph", lambda self, views, qpos: [b"MUJOCO"] * 3)

    async def talk(studio, silent):
        while not studio.pages:
            await asyncio.sleep(0.01)

        class Page:  # the second one
            async def send_bytes(self, data):
                kind, shot = struct.unpack_from("<2f", data)
                if kind == server.SHOOT:
                    studio.received(struct.pack("<4I", int(shot), 4, 4, 4) + b"PAGE" * 3)

            async def send_str(self, text):
                pass

            async def close(self):
                pass

        studio.pages.append(Page())
        await silent.send_json(START)
        end = await until(silent, lambda m: m["type"] == "run" and m["state"] == "ended")
        assert end["fallbacks"] == 1 and not studio.shots

    with_page(monkeypatch, talk)
    assert [images[0] for _, images in Model.seen] == [b"MUJOCO", b"PAGE", b"PAGE"]


def test_a_run_ends_with_the_reason_when_nothing_can_draw(monkeypatch):
    def fail(*_):
        raise ImportError("no OpenGL")

    monkeypatch.setattr(Stage, "_photograph", fail)

    async def talk(studio, socket):
        await socket.send_json({**START, "max_steps": 1})
        end = await until(socket, lambda m: m["type"] == "run" and m["state"] == "ended")
        assert end["failed"] and "no OpenGL" in end["reason"]

    with_page(monkeypatch, talk)


def test_the_page_sets_the_key_and_never_gets_it_back(monkeypatch, capfd):
    class Checked(Model):
        def __init__(self, *layout):
            super().__init__(*layout)
            if os.environ["LIGHT_API_KEY"] != "right-key":
                raise RuntimeError("HTTP 401 X-Request-Id: 7")

    async def talk(studio, socket):
        monkeypatch.setattr(client, "Session", Checked)
        said = []

        async def give(key):
            await socket.send_json({"do": "key", "key": key})
            said.append(await until(socket, lambda m: m["type"] == "key"))
            return said[-1]

        scene = await until(socket, lambda m: m["type"] == "scene")
        assert scene["key"] is False and scene["api"] == "127.0.0.1"  # the page says where to get a key for it
        await socket.send_json(START)
        assert "API key" in (await until(socket, lambda m: m["type"] == "note"))["text"]
        for bad in ("", "two words", "schlüssel", "a\nb"):
            assert not (await give(bad))["set"]
        answer = await give("wrong-key")
        assert not answer["set"] and "does not accept this key" in answer["problem"]
        assert await give(" right-key ") == {"type": "key", "set": True, "problem": None}
        answer = await give("wrong-key")  # the one before stays
        assert answer["set"] and answer["problem"] and os.environ["LIGHT_API_KEY"] == "right-key"
        assert studio.scene()["key"] is True
        assert "-key" not in json.dumps([said, studio.scene()])

    with_page(monkeypatch, talk, key="")
    assert "right-key" not in "".join(capfd.readouterr())


def test_files_have_the_types_that_browsers_insist_on(monkeypatch):
    async def main():
        async with TestClient(TestServer(application(server.Studio()))) as page:
            kinds = {"/": "text/html", "/studio.js": "text/javascript", "/style.css": "text/css"}
            for path, kind in {**kinds, "/oak/color.webp": "image/webp"}.items():
                async with page.get(path) as response:
                    assert response.status == 200 and response.content_type == kind

    asyncio.run(main())


def test_stop_reset_and_bad_orders(monkeypatch):
    monkeypatch.setattr(Model, "stop_after", 1000)

    async def talk(studio, socket):
        await socket.send_json({**START, "max_steps": 400})
        await until(socket, lambda m: m["type"] == "run" and m["state"] == "running")
        await socket.send_json({"do": "reset", "robot": "yam", "task": "sort", "seed": 1})
        assert "running" in (await until(socket, lambda m: m["type"] == "note"))["text"]
        await socket.send_json({"do": "stop"})
        end = await until(socket, lambda m: m["type"] == "run" and m["state"] == "ended")
        assert end["reason"] == "stopped by you"
        studio.runner.join()
        await socket.send_json({"do": "reset", "robot": "yam", "task": "sort", "seed": 1})
        assert (await until(socket, lambda m: m["type"] == "scene"))["task"] == "sort"
        for bad in (
            {"do": "start"},
            {**START, "max_steps": 0},
            {**START, "time_scale": 3},
            {"do": "reset", "robot": "yam", "task": "sort", "seed": -1},
            {"do": "reset", "robot": "os", "task": "sort", "seed": 1},
            5,
        ):
            await socket.send_json(bad)
            await until(socket, lambda m: m["type"] == "note")
        assert not studio.runner.is_alive()

    with_page(monkeypatch, talk)


def test_buttons_lead_from_the_relay_to_each_robot_and_only_what_is_looked_at_runs(monkeypatch):
    monkeypatch.setattr(site, "LINGER", 0.2)
    monkeypatch.delenv("LIGHT_API_KEY", raising=False)

    async def main():
        relay, studio = Visited(Show), Visited(server.Studio)
        async with TestClient(TestServer(application(relay, studio=studio))) as page:
            for path, script in (("/", "relay.js"), ("/studio/?robot=g1", "studio.js")):
                assert script in await (await page.get(path)).text()
            assert (await page.get("/studio/room.js")).status == 200
            assert relay.site is None and studio.site is None

            async def look(path):
                url = str(page.make_url("/")).rstrip("/")
                return await page.ws_connect(path, headers={"Origin": url}, max_msg_size=2**24)

            async with await look("/socket") as socket:
                scene = json.loads((await socket.receive()).data)
                assert scene["robot"] == "relay" and set(scene["robots"]) == set(robots.names())
            for robot in ("as2", "yam"):
                async with await look(f"/studio/socket?robot={robot}") as socket:
                    scene = json.loads((await socket.receive()).data)
                    assert (scene["robot"], scene["task"]) == (robot, "tray") and "stack" in scene["tasks"]
                    assert (await page.get("/studio/meshes.bin")).status == 200
            async with asyncio.timeout(10):
                while relay.site or studio.site:
                    await asyncio.sleep(0.05)

    asyncio.run(main())


def test_a_run_ends_before_its_robot_makes_room_for_another(monkeypatch):
    monkeypatch.setattr(Model, "stop_after", 1000)

    async def talk(studio, socket):
        await socket.send_json({**START, "max_steps": 400})
        await until(socket, lambda m: m["type"] == "run" and m["state"] == "running")
        await studio.enter({"robot": "as2"})  # somebody else, who does not take the robot away from this page
        assert studio.chosen["robot"] == "yam" and studio.running()
        await socket.close()
        async with asyncio.timeout(5):
            while studio.pages:
                await asyncio.sleep(0.01)
        await studio.enter({"robot": "as2"})
        assert studio.chosen["robot"] == "as2" and not studio.running()

    with_page(monkeypatch, talk)


def test_no_more_requests_when_the_last_page_is_closed(monkeypatch):
    monkeypatch.setattr(Model, "stop_after", 1000)

    async def talk(studio, socket):
        await socket.send_json({**START, "max_steps": 400})
        await until(socket, lambda m: m["type"] == "run" and m["state"] == "running")
        await socket.close()
        await asyncio.to_thread(studio.runner.join, 5)
        assert not studio.runner.is_alive()

    with_page(monkeypatch, talk)


def test_another_site_cannot_connect(monkeypatch):
    async def talk(studio, socket):
        raise AssertionError("connected")

    with pytest.raises(WSServerHandshakeError, match="403"):
        with_page(monkeypatch, talk, origin="https://example.com")


def with_browser(monkeypatch, talk):
    """In place of the browser that the command line opens. talk(socket) is what its page does."""
    monkeypatch.setenv("LIGHT_API_KEY", "none")
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(client, "Session", Model)

    async def browse(address):
        origin = {"Origin": address}
        async with ClientSession() as browser, browser.ws_connect(f"{address}/socket", headers=origin) as socket:
            await asyncio.wait_for(talk(socket), 20)

    def start(address):
        threading.Thread(target=asyncio.run, args=(browse(address),), daemon=True).start()

    monkeypatch.setattr(site.webbrowser, "open", start)


def test_a_run_from_the_command_line_happens_in_the_browser_and_is_filmed_there(monkeypatch, tmp_path, capfd):
    said = []

    async def talk(socket):
        def develop(data):
            kind, shot = struct.unpack_from("<2f", data)
            if kind == server.SHOOT:
                return socket.send_bytes(struct.pack("<4I", int(shot), 3, 4, 5) + b"TOP" + b"LEFT" + b"RIGHT")

        scene = await until(socket, lambda m: m["type"] == "scene")
        assert scene["film"] and scene["task"] == "stack" and scene["job"]["max_steps"] == 5
        await socket.send_json({"do": "ready", "film": "webm"})
        await socket.send_bytes(bytes(4) + b"first piece, ")
        said.append(await until(socket, lambda m: m["type"] == "run" and m["state"] == "ended", develop))
        await socket.send_bytes(bytes(4) + b"last piece")
        await socket.send_json({"do": "filmed"})
        said.append(await until(socket, lambda m: m["type"] == "over"))

    with_browser(monkeypatch, talk)
    out = tmp_path / "run"
    with pytest.raises(SystemExit) as end:
        run.main(["--task", "stack", "--max-steps", "5", "--out", str(out)])
    assert end.value.code == 0 and said[0]["step"] == 3 and str(out) in said[1]["text"]
    assert (out / "run.webm").read_bytes() == b"first piece, last piece"
    result = json.loads((out / "result.json").read_text())
    assert result["steps"] == 3 and result["stop"] and not result["error"]
    assert result["drawn_by"] == "browser" and result["fallbacks"] == 0
    assert result["row_interval_ms"] and str(out) in capfd.readouterr().out
    assert Model.seen[0][1] == [b"TOP", b"LEFT", b"RIGHT"]


def test_a_run_from_the_command_line_ends_when_its_page_is_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(Model, "stop_after", 1000)

    async def talk(socket):
        await socket.send_json({"do": "ready", "film": None})
        await until(socket, lambda m: m["type"] == "run" and m["state"] == "running")

    with_browser(monkeypatch, talk)
    with pytest.raises(SystemExit) as end:
        run.main(["--out", str(tmp_path)])
    assert end.value.code == 0
    assert json.loads((tmp_path / "result.json").read_text())["steps"] < 10
    assert [file.name for file in tmp_path.iterdir()] == ["result.json"]


def test_without_a_browser_the_command_line_says_what_to_do(monkeypatch, tmp_path):
    with_browser(monkeypatch, None)
    monkeypatch.setattr(site.webbrowser, "open", lambda address: False)
    monkeypatch.setattr(run, "PATIENCE", 0.3)
    with pytest.raises(SystemExit, match="--headless"):
        run.main(["--out", str(tmp_path / "run")])
    assert not (tmp_path / "run").exists()


def test_a_port_that_is_taken_is_named(monkeypatch):
    with site.socket.create_server(("127.0.0.1", 0)) as other:
        with pytest.raises(SystemExit, match="--port"):
            pages.studio(["--no-open", "--port", str(other.getsockname()[1])])
