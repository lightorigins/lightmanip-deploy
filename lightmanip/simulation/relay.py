"""Two arms, a humanoid and a dog pass a bar on, from hand to hand.

Three bodies, one model, one instruction: each hand gets the same words in a session of its own, and sees nothing but
the pictures of the cameras on its own body. The first one takes the bar from the bench, and each of the others takes it
out of the hand of the one before.

A hand-over has one rule: who has the bar holds it still, and lets go when the next one has it too. The loop in run asks
one thing: where is the bar? That decides whose turn it is, so a bar that has fallen is simply taken again.
"""

import time
from http.client import HTTPException
from typing import NamedTuple

import mujoco
import numpy as np

from .. import client
from ..hands import pose
from ..robots import Robot, as2, g1, yam
from .station import surroundings
from .tasks import Look, Scene
from .team import Hand, World, level

TEXT = "Take the orange bar."
BAR, ORANGE = (0.13, 0.02, 0.02), (0.95, 0.33, 0.04, 1)  # half its size in meters
HIGH, LOW = 0.68, 0.40
# The bench is one board, folded into two steps: the corners of its upper side as (Y, Z), its two edges along X, and
# how thick it is. An apron hangs under the front of the high step, where no robot sees it, for the company's name.
BENCH = ((1.55, 0), (1.55, HIGH), (-0.05, HIGH), (-0.05, LOW), (-0.67, LOW), (-0.67, 0))
EDGES, THICK, APRON = (0.15, 0.95), 0.03, 0.09
STEPS = 32  # requests for one try, about 17 seconds
FAULTS = 5  # sessions in a row that the service ends before the robots give up


def facing(x, y, at=(0, 0, 0)):
    """A frame at a place, with X in one direction and Y in another, as far as X allows."""
    x = np.divide(x, np.linalg.norm(x))
    y = y - x * (x @ y)
    y /= np.linalg.norm(y)
    return pose(np.column_stack([x, y, np.cross(x, y)]), at)


class Runner(NamedTuple):
    robot: Robot
    place: np.ndarray  # where it stands
    arm: int  # the hand that it takes the bar with
    cameras: dict  # its own ones, for each of the API's views
    ready: np.ndarray | None  # where its hand waits for the bar, if not where it always is
    offer: tuple  # how it holds the bar for the next one: where the free end is, where that points, and the fingers


RUNNERS = {  # in the order in which they get the bar
    "left": Runner(  # the arms of a station with two of them, side by side
        yam.ARM,
        level(0.28, 1.19, 0, HIGH),
        arm=0,
        cameras={"left": "left"},
        ready=None,
        offer=((0.60, 0.70, 0.85), (-0.77, -0.64, 0), (0.64, -0.77, 0)),
    ),
    "right": Runner(
        yam.ARM,
        level(0.28, 0.58, 0, HIGH),
        arm=0,
        cameras={"left": "left"},
        ready=facing([0.47, 0.40, -0.79], [-0.64, 0.77, 0], [0.57, 0.68, 0.98]),
        offer=((0.30, 0.02, 0.83), (-0.1, -1, 0), (0, 0, -1)),
    ),
    "g1": Runner(
        g1.ROBOT,
        level(-0.20, 0),
        arm=1,
        cameras={"top": "top", "left": "right"},  # its head's and its wrist's
        ready=facing([0.08, 0.83, -0.55], [-1, 0.1, 0], [0.29, -0.14, 0.93]),
        offer=((0.36, -0.43, 0.69), (0, -1, 0), (0, 0, -1)),
    ),
    "as2": Runner(
        as2.ROBOT,
        level(0.36, -1.06, 90),
        arm=0,
        cameras={"left": "left"},
        ready=facing([0, 0.5, -0.87], [-1, 0, 0], [0.36, -0.64, 0.81]),
        offer=((0.36, -0.46, 0.95), (0, 1, 0.2), (0, 0.5, -0.87)),  # nobody comes after it: it shows the bar
    ),
}
LAST = list(RUNNERS)[-1]
# Where a robot looks for the bar on the bench, as (X, Y), and how many degrees its hand turns to the side for that. The
# one whose spot is the nearest takes it, so wherever the bar slips out of a hand, there is a robot that can reach it.
SPOTS = (("left", (0.62, 1.19), 0), ("right", (0.62, 0.58), 0), ("right", (0.28, 0.20), -90), ("as2", (0.36, -0.33), 0))
# The humanoid's hands beside its body, where they are when it has nothing to do.
ASIDE = np.array([facing([0.35, 0, -0.94], [0, 1, 0], [0.02, side * 0.34, 0.66]) for side in (1, -1)])


class Try(client.Session):
    """The session in which one robot takes the bar. After each reply it looks who has it."""

    def __init__(self, relay, taker, giver):
        super().__init__(relay.hands[taker].views, relay.hands[taker].arm_order)
        self.relay, self.taker, self.giver = relay, taker, giver
        self.seen, self.passed = 0, None  # replies in a row with the bar in its hand, and when the giver let go

    def tell(self, *text):
        """The relay tells what happens."""

    def step(self, *request):
        relay, sent = self.relay, time.monotonic()
        reply = super().step(*request)
        relay.requests, relay.faults = relay.requests + 1, 0
        relay.say(kind="reply", ms=round(1000 * (time.monotonic() - sent)))
        self.seen = self.seen + 1 if self.taker in relay.holders() else 0
        if self.giver and self.passed is None and self.seen > 1:
            self.passed = relay.world.time
            relay.world.crew[self.giver].let_go(RUNNERS[self.giver].arm)
        return reply

    def over(self):
        """Whether the taker has the bar for itself, or nobody has it any more."""
        relay = self.relay
        if self.giver is None:
            return self.seen > 1 and relay.height() > 0.08
        if self.passed is None:
            return relay.height() < 0.01
        return relay.world.time > self.passed + 1 and self.giver not in relay.holders()


class Relay:
    """tell(message) hears of everything that happens: whose turn it is, and the model's plans."""

    def __init__(self, seed=0, realtime=True, tell=lambda message: None):
        self.seed, self.tell, self.scene = seed, tell, Scene(None, seed, (0, 0, HIGH))
        crew = {name: (runner.robot, runner.place) for name, runner in RUNNERS.items()}
        self.world = World(crew, self._furnish, realtime)
        self.hands = {
            name: Hand(self.world.crew[name], runner.arm, runner.cameras, lambda way, name=name: self._plan(name, way))
            for name, runner in RUNNERS.items()
        }
        self.home = {name: member.hands() for name, member in self.world.crew.items()} | {"g1": ASIDE}
        self.requests, self.faults, self.tries = 0, 0, []
        self.stopped, self.problem, self.until = False, None, 0

    def _furnish(self, spec):
        surroundings(spec, (0, 0, 0.5), 3)
        world, box = spec.worldbody, mujoco.mjtGeom.mjGEOM_BOX
        world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[6, 6, 0.1], rgba=[0.42, 0.42, 0.43, 1])
        for number, (a, b) in enumerate(zip(BENCH, BENCH[1:])):
            (y, z), along = np.add(a, b) / 2, np.subtract(b, a)
            inner = THICK / 2 * np.array([-along[1], along[0]]) / np.linalg.norm(along)  # the board is on its left
            half = np.abs(along) / 2 + np.abs(inner)
            look = {"rgba": [0.83, 0.80, 0.75, 1], "friction": [1, 0.01, 0.001]}
            at, size = [sum(EDGES) / 2, y + inner[0], z + inner[1]], [(EDGES[1] - EDGES[0]) / 2, *half]
            world.add_geom(name=f"bench/{number}", type=box, size=size, pos=at, **look)
        (right, top), (left, _) = BENCH[1:3]
        at = [EDGES[1] - THICK / 2, (left + right) / 2, top - THICK - APRON / 2]
        world.add_geom(
            name="bench/apron", type=box, size=[THICK / 2, (right - left) / 2 - THICK, APRON / 2], pos=at, **look
        )
        rng = np.random.default_rng(self.seed)
        self.scene.world = world
        self.scene.block("bar", [0.62, 1.19] + rng.uniform(-0.03, 0.03, 2), rng.uniform(-0.4, 0.4), ORANGE, BAR)
        self.scene.looks["bar"] = Look("bar", BAR, ORANGE)  # the page draws it without a gloss
        del self.scene.world

    # Where the bar is

    def height(self):
        """Meters from the step under the bar to its lowest point."""
        bar = self.world.pose().body("bar")
        step = HIGH if bar.xpos[1] > BENCH[2][0] else LOW
        return bar.xpos[2] - np.abs(bar.xmat[6:]) @ BAR - step

    def holders(self):
        """The robots that have it between their fingers."""
        touching = self.world.touching("bar")
        return [name for name, runner in RUNNERS.items() if self.world.crew[name].tips[runner.arm] <= touching]

    def where(self):
        """The robot that has it, or the "bench" or the "floor" on which it lies."""
        if holders := self.holders():
            return holders[-1]
        return "floor" if self.world.pose().body("bar").xpos[2] < LOW - 0.05 else "bench"

    # Who does what

    def run(self, seconds=600):
        """Whether the last one has the bar in the end."""
        self.until = self.world.time + seconds
        try:
            while (place := self.where()) != "floor" and not self.over():
                if place == LAST:
                    self._line_up(LAST)  # it shows the bar
                    if self.where() == LAST:
                        break
                    continue
                giver, taker, aside = self._turn(place)
                self._line_up(giver, taker, aside)
                self._take(giver, taker)
            else:
                self._line_up(place if place in RUNNERS else None)
        except (OSError, HTTPException, RuntimeError, ValueError, SystemExit) as problem:
            self.problem = str(problem) or repr(problem)
        self.say(kind="turn", name=None)
        return self.where() == LAST

    def over(self):
        return self.stopped or self.world.time > self.until

    def _turn(self, place):
        """Who gives, who takes, and how far to the side it looks for the bar."""
        if place in RUNNERS:
            names = list(RUNNERS)
            return place, names[names.index(place) + 1], 0
        bar = self.world.pose().body("bar").xpos[:2]
        taker, _, aside = min(SPOTS, key=lambda spot: np.linalg.norm(bar - spot[1]))
        return None, taker, aside

    def _line_up(self, giver, taker=None, aside=0):
        """All move at once: who has the bar holds it out, the next one gets ready, and the others go home."""
        goals = {name: hands.copy() for name, hands in self.home.items()}
        for name, member in self.world.crew.items():
            if name != giver:
                member.shut = np.zeros_like(member.shut)
        if giver:
            goals[giver][RUNNERS[giver].arm] = self._offer(giver)
            if taker:
                goals[taker][RUNNERS[taker].arm] = RUNNERS[taker].ready
        elif aside:
            place = RUNNERS[taker].place
            goals[taker] = place @ level(0, 0, aside) @ np.linalg.inv(place) @ goals[taker]
        self.world.play(goals)

    def _offer(self, name):
        """The pose of a hand that holds the bar out as its runner should, however it has gripped it."""
        runner, qpos = RUNNERS[name], self.world.snapshot()
        bar, hand = self.world.pose(qpos).body("bar"), self.world.crew[name].hands(qpos)[runner.arm]
        inside = np.linalg.inv(hand) @ pose(bar.xmat.reshape(3, 3), bar.xpos)
        along, middle = inside[:3, 0], inside[:3, 3]
        at, end, fingers = runner.offer
        # The free end is the longer one, or if they are about the same, the one that points away from the arm.
        held = facing(along if along @ (middle + [0.05, 0, 0]) > 0 else -along, [1, 0, 0])
        goal = facing(end, fingers) @ np.linalg.inv(held)
        goal[:3, 3] = at - BAR[0] * facing(end, fingers)[:3, 0] - goal[:3, :3] @ middle
        return goal

    def _take(self, giver, taker):
        self.say(kind="turn", name=taker, giver=giver, text=TEXT)
        hand = self.hands[taker]
        try:
            attempt = Try(self, taker, giver)
            hand.finished = lambda _: self.over() or attempt.over()
            client.run(hand, [TEXT], STEPS, attempt)
        except (OSError, HTTPException, RuntimeError) as problem:
            self._pause(problem)
        else:
            self.world.wait(self.world.time + 0.3)
            worked = self.where() == taker
            self.tries.append((taker, giver, worked))
            self.say(kind="took" if worked else "missed", name=taker, giver=giver)

    def _pause(self, problem):
        """The service is busy or out of order. The next session begins later, and later still if that happens again."""
        self.faults += 1
        self.say(kind="fault", text=str(problem) or repr(problem))
        if self.faults >= FAULTS:
            raise problem
        time.sleep(min(2**self.faults, 30))

    # What the page and the terminal hear

    def _plan(self, name, way):
        self.say(kind="plan", name=name, points=way.round(4).tolist())

    def say(self, **message):
        self.tell({"time": round(self.world.time, 3), **message})
