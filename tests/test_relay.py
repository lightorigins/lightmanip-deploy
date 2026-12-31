"""Two arms, a humanoid and a dog in one world, and the loop that passes a bar on. No API key is needed."""

import asyncio
import itertools
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer

from lightmanip import client
from lightmanip.__main__ import main
from lightmanip.hands import apart
from lightmanip.simulation import pages, relay, show, trials
from lightmanip.simulation.relay import BAR, HIGH, LOW, RUNNERS, TEXT, Relay
from lightmanip.simulation.site import application
from lightmanip.simulation.team import level, quaternion, swing


@pytest.fixture(scope="module")
def still():
    """The robots at the start, in a world that only moves when it is told to."""
    made = Relay(realtime=False)
    made.until = np.inf
    yield made
    made.world.close()


@pytest.fixture
def put(still, monkeypatch):
    """Sees the bar somewhere else, without moving it."""
    model = still.world.model
    start = model.jnt_qposadr[model.body("bar").jntadr[0]]

    def put(at, turned=None):
        qpos = still.world.snapshot()
        qpos[start : start + 3] = at
        if turned is not None:
            qpos[start + 3 : start + 7] = quaternion(turned)
        monkeypatch.setattr(still.world, "snapshot", lambda: qpos)

    yield put
    monkeypatch.undo()


# The hands of the sessions


def test_every_robot_sees_only_through_its_own_cameras(still):
    layouts = {
        "left": {"left"},
        "right": {"left"},
        "g1": {"top", "left"},
        "as2": {"left"},
    }  # all of these exist for a single arm
    assert {name: set(hand.views) for name, hand in still.hands.items()} == layouts
    seen = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(still.world, "pictures", lambda cameras, qpos: seen.extend(cameras))
        for hand in still.hands.values():
            _, state = hand.observe(hand.views)
            assert hand.arm_order == ("single",) and len(state) == 10
    assert seen == ["left/left", "right/left", "g1/top", "g1/right", "as2/left"]
    assert {still.world.model.camera(i).name.split("/")[0] for i in range(still.world.model.ncam)} == set(RUNNERS)


def test_a_session_moves_one_hand_and_the_other_one_stays(still):
    hand, world, member = still.hands["g1"], still.world, still.world.crew["g1"]
    before, start, plans = member.hands()[:, :3, 3], np.array(hand.measure()), []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hand, "on_plan", plans.append)
        rows = (start + np.linspace(0, 1, 46)[1:, None] * [0, 0, 0.06, *[0] * 7]).tolist()
        for i, row in enumerate(rows):
            hand.move_to(row, rows[i + 1 :], 1 / 30)
            world.wait(world.time + 1 / 30)
    hand.hold()
    world.advance(1)
    assert np.allclose(member.hands()[:, :3, 3] - before, [[0, 0, 0], [0, 0, 0.06]], atol=0.03)
    (plan,) = plans  # one for the whole chunk, for the page
    assert np.allclose(plan[-1] - plan[0], [0, 0, 0.06 * 44 / 45], atol=1e-3)


# Where the bar is


def test_where_the_bar_is(still, put, monkeypatch):
    assert still.where() == "bench" and still.height() == pytest.approx(0, abs=1e-3)
    for at, place in (([0.4, -0.3, LOW + 0.02], "bench"), ([0, 0, 0.02], "floor")):
        put(at, np.eye(3))
        assert still.where() == place
    put([0.4, -0.3, LOW + 0.12], np.eye(3))
    assert still.height() == pytest.approx(0.10)
    put([0.4, 0.3, HIGH + 0.23], np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]]))  # upright
    assert still.height() == pytest.approx(0.10)
    grips = {name: still.world.crew[name].tips[runner.arm] for name, runner in RUNNERS.items()}
    assert [len(tips) for tips in grips.values()] == [2, 2, 2, 2]
    monkeypatch.setattr(still.world, "touching", lambda thing: grips["right"] | set(list(grips["g1"])[:1]))
    assert still.holders() == ["right"]  # one finger is not enough
    monkeypatch.setattr(still.world, "touching", lambda thing: grips["right"] | grips["g1"])
    assert still.holders() == ["right", "g1"] and still.where() == "g1"


def test_where_the_bar_is_decides_whose_turn_it_is(still, put):
    names = list(RUNNERS)
    assert [still._turn(name) for name in names[:-1]] == [(a, b, 0) for a, b in zip(names, names[1:])]
    near = {  # where the bar lies at the start, and where it falls from the hands that hold it out
        (0.62, 1.19, HIGH): ("left", 0),
        (0.70, 0.78, HIGH): ("right", 0),
        (0.30, 0.15, HIGH): ("right", -90),
        (0.36, -0.30, LOW): ("as2", 0),
    }
    for (x, y, z), (taker, aside) in near.items():
        put([x, y, z + 0.02])
        assert still._turn(still.where()) == (None, taker, aside)


def test_an_arm_reaches_the_bar_wherever_it_lies_on_the_high_step(still, put):
    """A bar that nobody could take would be the end of the relay."""
    for x, y in itertools.product(np.arange(0.4, 0.85, 0.1), np.arange(0.05, 1.45, 0.1)):
        put([x, y, HIGH + 0.02])
        _, taker, _ = still._turn("bench")
        member = still.world.crew[taker]
        away = np.array([x, y, 0]) - member.place[:3, 3] * [1, 1, 0]
        down = away / np.linalg.norm(away) - [0, 0, 1.3]
        hand = np.linalg.inv(member.bases[0]) @ relay.facing(down, np.cross([0, 0, 1], away), [x, y, HIGH + 0.03])
        row = np.concatenate([hand[:3, 3], hand[:3, 0], hand[:3, 1]])
        _, far, _ = member.ik.solve(0, member.ik.home[member.ik.qpos][0], row)
        assert far < 0.05, (x, y, taker)  # it need not grip the bar in the middle, which has 13 cm on each side


# How a robot holds it out


@pytest.mark.parametrize("name", RUNNERS)
@pytest.mark.parametrize("far", [-0.09, 0.02, 0.09])
def test_the_free_end_is_always_at_the_same_place(still, put, name, far):
    """The next robot sees the same picture, wherever this one has gripped the bar."""
    runner = RUNNERS[name]
    hand = still.world.crew[name].hands()[runner.arm]
    tilt = relay.facing([0.1, 0.2, 1], [0.1, 1, 0])  # the bar is not quite square in the hand
    put(hand[:3, 3] + hand[:3, :3] @ tilt[:3, 0] * far, hand[:3, :3] @ tilt[:3, :3])
    goal = still._offer(name)
    bar = (
        goal
        @ np.linalg.inv(hand)
        @ relay.pose(hand[:3, :3] @ tilt[:3, :3], hand[:3, 3] + hand[:3, :3] @ tilt[:3, 0] * far)
    )
    ends = [bar[:3, 3] + side * BAR[0] * bar[:3, 0] for side in (1, -1)]
    free = max(ends, key=lambda end: np.linalg.norm(end - goal[:3, 3]))
    at, end, fingers = runner.offer
    assert np.allclose(free, at, atol=1e-6)
    assert np.allclose((free - bar[:3, 3]) / BAR[0], np.divide(end, np.linalg.norm(end)), atol=1e-6)
    assert goal[:3, 0] @ fingers > 0.7 * np.linalg.norm(fingers)


def test_a_hand_swings_past_the_front_and_stays_level():
    """Even if it turns by more than half a circle, for which the back would be the shorter way."""
    start, goal = (np.array([level(0.4, side * 0.3, side * 100)]) for side in (1, -1))
    way = swing(start, goal, np.linspace(0, 1, 21))
    assert np.allclose(way[0], start) and np.allclose(way[-1], goal) and np.allclose(way[:, 0, 2, 2], 1)
    assert np.allclose(way[10, 0], level(0.4, 0, 0)) and np.allclose(np.degrees(apart(way[1:], way[:-1])[1]), 10)


def test_a_robot_that_has_the_bar_holds_it_out_and_the_next_one_gets_ready():
    """With all of the physics: the grip holds while the arm moves, and nobody falls or bumps into another."""
    made = Relay(realtime=False)
    world, arm = made.world, made.world.crew["right"]
    model, data = world.model, world.data
    try:
        joint = model.body("bar").jntadr[0]
        at, move = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
        hand = arm.hands()[0]
        bar = hand[:3, :3] @ relay.facing([0.57, 0, 0.82], [0, 1, 0])[:3, :3]  # about as the model grips it
        arm.shut[:] = 1
        for _ in range(60):  # it stays in the air until the fingers have closed
            data.qpos[at : at + 3] = hand[:3, 3] + 0.05 * bar[:, 0]
            data.qpos[at + 3 : at + 7], data.qvel[move : move + 6] = quaternion(bar), 0
            world.advance(0.01)
        assert made.where() == "right"
        made._line_up("right", "g1")
        assert made.holders() == ["right"]
        body = world.pose().body("bar")
        x = body.xmat.reshape(3, 3)[:, 0]
        ends = [body.xpos + side * BAR[0] * x for side in (1, -1)]
        assert min(np.linalg.norm(end - RUNNERS["right"].offer[0]) for end in ends) < 0.03
        far, turn = apart(world.crew["g1"].hands()[1], RUNNERS["g1"].ready)
        assert far < 0.05 and turn < np.radians(8)
        world.crew["right"].let_go(0)
        world.advance(1.5)
        assert made.where() == "bench" and arm.shut[0] == 0
        assert made._turn("bench") == (None, "right", -90)  # nobody else could reach it there
        made._line_up(None, "right", -90)
        hand, fallen = arm.hands()[0], world.pose().body("bar").xpos
        ahead = hand[:3, 0] @ (fallen - hand[:3, 3]) / np.linalg.norm(fallen - hand[:3, 3])
        assert ahead > np.cos(np.radians(35))  # it looks at the bar
        assert all(world.pose().body(name).xmat[8] > 0.95 for name in ("as2/base_link", "g1/pelvis"))  # upright
    finally:
        world.close()


# One robot takes the bar


@pytest.fixture
def replies(monkeypatch):
    """In place of the API: the hands of whoever asks rest where they are."""
    config = {"views": [], "fps": 30, "image_lead": 4, "block_hz": 15, "chunk_size": 16}
    asked = []

    def begin(session, views, arm_order):
        session.config, session.count, session.arms = config, 0, len(arm_order)

    def step(session, instruction, images, state):
        asked.append(instruction)
        session.count += 1
        rows = [[0, 0, 0, 1, 0, 0, 0, 1, 0, 0] * session.arms] * 16
        return {"step": session.count, "stop": False, "moving": [False] * session.arms, "relative_actions": rows}

    monkeypatch.setattr(client.Session, "__init__", begin)
    monkeypatch.setattr(client.Session, "step", step)
    monkeypatch.setattr(client.Session, "close", lambda session: None)
    return asked


@pytest.fixture
def act(still, monkeypatch, replies):
    """Plays what happens during a session: after each reply who has the bar, and how high it is."""
    heard, dropped = [], []
    monkeypatch.setattr(still, "tell", heard.append)
    monkeypatch.setattr(still, "tries", [])
    for name, member in still.world.crew.items():
        monkeypatch.setattr(member, "let_go", lambda arm, name=name: dropped.append((name, arm, len(replies))))

    def act(giver, taker, *course):
        def now():
            return course[min(len(replies), len(course)) - 1]

        monkeypatch.setattr(still, "holders", lambda: now()[0])
        monkeypatch.setattr(still, "height", lambda: now()[1])
        still._take(giver, taker)
        return still.tries[-1], len(replies), dropped, [message["kind"] for message in heard]

    return act


def test_the_giver_lets_go_when_the_taker_has_it_too(act):
    both = (["g1", "as2"], 0.3)
    course = [(["g1"], 0.3), both, (["g1"], 0.3), both, both, both, (["as2"], 0.3)]  # the first touch is no grip
    tried, requests, dropped, heard = act("g1", "as2", *course)
    assert tried == ("as2", "g1", True) and dropped == [("g1", 1, 5)] and requests >= 7
    assert heard[0] == "turn" and heard[-1] == "took" and heard.count("reply") == requests


def test_the_taker_may_get_the_bar_with_the_last_reply(act, monkeypatch):
    monkeypatch.setattr(relay, "STEPS", 2)
    tried, requests, dropped, heard = act("g1", "as2", (["g1"], 0.3), (["g1", "as2"], 0.3))
    assert tried == ("as2", "g1", True) and requests == 2 and not dropped and heard[-1] == "took"


def test_a_bar_that_falls_ends_the_try(act):
    tried, requests, dropped, heard = act("right", "g1", (["right"], 0.2), ([], 0.0))
    assert tried == ("g1", "right", False) and requests == 2 and not dropped and heard[-1] == "missed"


def test_nobody_has_to_let_go_of_a_bar_on_the_bench(act):
    tried, requests, dropped, _ = act(None, "left", ([], 0), (["left"], 0), (["left"], 0.02), (["left"], 0.09))
    assert tried == ("left", None, True) and requests == 4 and not dropped


def test_all_of_them_get_the_same_words_and_a_try_has_an_end(act, replies, monkeypatch):
    monkeypatch.setattr(relay, "STEPS", 3)
    tried, _, dropped, _ = act("g1", "as2", (["g1"], 0.3))
    assert not tried[-1] and not dropped and replies == [TEXT] * 3


def test_a_service_that_is_out_of_order_is_asked_again_later(still, monkeypatch):
    def refuse(session, views, arm_order):
        raise client.Busy("HTTP 429")

    heard, pauses = [], []
    monkeypatch.setattr(client.Session, "__init__", refuse)
    monkeypatch.setattr(relay, "FAULTS", 3)
    monkeypatch.setattr(still, "tell", heard.append)
    monkeypatch.setattr(relay.time, "sleep", pauses.append)
    for _ in range(2):
        still._take(None, "left")
    assert [message["kind"] for message in heard] == ["turn", "fault"] * 2 and pauses == [2, 4]
    with pytest.raises(client.Busy):
        still._take(None, "left")
    still.faults = 0


def test_a_request_that_came_too_early_is_sent_again(monkeypatch):
    """The API answers 429 while another request of the key is out, also one of another program."""
    layout = {"views": ["left"], "arm_order": ["single"], "pose_frame": "tcp"}
    answers = []

    class Service(BaseHTTPRequestHandler):
        def do_GET(self):
            status, body = answers.pop(0), json.dumps({"layouts": [layout]}).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Service)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("LIGHT_API_BASE", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("LIGHT_API_KEY", "none")
    monkeypatch.setattr("lightorigins.manipulation.PAUSES", (0.01, 0.01))
    try:
        answers[:] = [429, 429, 200]
        client.Session(("left",), ("single",)).close()
        assert not answers
        answers[:] = [429] * 4
        with pytest.raises(RuntimeError, match="429"):
            client.Session(("left",), ("single",))
        assert len(answers) == 1
    finally:
        server.shutdown()


# The loop


class Imagined(Relay):
    """The loop with a bar that is put where it should be. ends: that after each try, if not the taker's hand."""

    PLACES = {"start": (0.62, 1.19, HIGH), "beside": (0.30, 0.15, HIGH), "low": (0.36, -0.30, LOW)}

    def __init__(self, ends=(), seed=0, tell=lambda message: None):
        super().__init__(seed, realtime=False, tell=tell)
        self.ends, self.place, self.log = list(ends), "bench", []

    def where(self):
        return self.place

    def _line_up(self, giver, taker=None, aside=0):
        self.log.append((giver, taker))

    def _take(self, giver, taker):
        self.place = self.ends.pop(0) if self.ends else taker
        if self.place in self.PLACES:
            joint = self.world.model.body("bar").jntadr[0]
            self.world.data.qpos[self.world.model.jnt_qposadr[joint] :][:3] = self.PLACES[self.place] + np.array(
                [0, 0, 0.02]
            )
            self.place = "bench"
        self.tries.append((taker, giver, self.place == taker))
        self.world.advance(0.1)


FIRST, SECOND, THIRD, LAST = (None, "left"), ("left", "right"), ("right", "g1"), ("g1", "as2")
SHOWN = ("as2", None)


@pytest.mark.parametrize(
    "ends, passed, log",
    [
        ([], True, [FIRST, SECOND, THIRD, LAST, SHOWN]),
        (["start", "left", "left"], True, [FIRST] * 2 + [SECOND] * 2 + [THIRD, LAST, SHOWN]),
        (["left", "right", "beside"], True, [FIRST, SECOND, THIRD, (None, "right"), THIRD, LAST, SHOWN]),
        (["left", "right", "low"], True, [FIRST, SECOND, THIRD, (None, "as2"), SHOWN]),
        (["left", "floor"], False, [FIRST, SECOND, (None, None)]),
    ],
    ids=["at once", "again", "dropped beside the second arm", "dropped on the low step", "lost"],
)
def test_the_bar_goes_from_hand_to_hand(ends, passed, log):
    made = Imagined(ends)
    try:
        assert made.run() == passed and made.log == log
    finally:
        made.world.close()


def test_the_last_one_takes_the_bar_again_if_it_slips_while_it_shows_it():
    made = Imagined()
    line_up, slips = made._line_up, ["low"]

    def slip(giver, taker=None, aside=0):
        line_up(giver, taker, aside)
        if giver == "as2" and slips:
            made.ends.append(slips.pop())
            made._take("as2", None)

    made._line_up = slip
    try:
        assert made.run() and made.log == [FIRST, SECOND, THIRD, LAST, SHOWN, (None, "as2"), SHOWN]
    finally:
        made.world.close()


def test_a_relay_ends_after_some_time():
    made = Imagined(["start"] * 99)
    try:
        assert not made.run(seconds=0.95) and len(made.tries) == 10 and made.problem is None
    finally:
        made.world.close()


# The page and the trials


def test_the_relay_is_what_you_get_without_a_command(monkeypatch):
    got = []
    monkeypatch.setattr(pages, "relay", got.append)
    monkeypatch.setattr("sys.argv", ["lightmanip"])
    main()
    assert got == [[]]


def test_the_page_gets_everything_and_starts_nothing_without_a_key(monkeypatch):
    monkeypatch.delenv("LIGHT_API_KEY", raising=False)
    monkeypatch.setattr(Relay, "run", lambda self: pytest.fail("It has started"))

    async def main():
        site = show.Show()
        async with TestClient(TestServer(application(site))) as page:
            assert "relay.js" in await (await page.get("/")).text()
            for part in ("/brand.js", "/light.svg"):
                assert (await page.get(part)).status == 200
            url = str(page.make_url("/")).rstrip("/")
            async with page.ws_connect("/socket", headers={"Origin": url}, max_msg_size=2**24) as socket:
                scene = json.loads((await socket.receive()).data)
                assert scene["arms"] == ["left/left", "right/left", "g1/left", "g1/right", "as2/single"]
                assert scene["joints"] == {"left": 6, "right": 6, "g1": 29, "as2": 18} and set(scene["cameras"]) == set(
                    RUNNERS
                )
                assert len(scene["bench"]["corners"]) == 6 and scene["bench"]["apron"] > 0
                assert {"as2/payload", "g1/torso_link", "left/left_link2", "right/left_link2"} <= set(scene["bodies"])
                assert scene["text"] == TEXT and scene["key"] is False
                frame = np.frombuffer((await socket.receive()).data, "<f4")
                assert len(frame) == 2 + 3 * 5 + 7 * len(scene["bodies"])
                await socket.send_str('{"do": "start"}')
                while isinstance(data := (await socket.receive()).data, bytes):
                    pass
                assert json.loads(data) == {"type": "note", "text": "Enter your API key first."}

    asyncio.run(asyncio.wait_for(main(), 40))


def test_trials_count_what_worked(monkeypatch, tmp_path, capsys):
    ends = ([], ["left", "left"], ["left", "floor"])
    monkeypatch.setattr(trials, "Relay", lambda seed, tell: Imagined(ends[seed], seed, tell))
    trials.trials(range(3), tmp_path / "new" / "relay.json")
    result = json.loads((tmp_path / "new" / "relay.json").read_text())
    assert (result["passed"], result["at_once"]) == (2, 1) and [run["bar"] for run in result["runs"]] == [
        "as2",
        "as2",
        "floor",
    ]
    out = capsys.readouterr().out
    assert "layout 1: passed on, after" in out and "layout 2: NOT passed on" in out
    assert "2 of 3 times passed on to the last robot, 1 times without a second try" in out
    assert "2 of   4  right from left" in out
