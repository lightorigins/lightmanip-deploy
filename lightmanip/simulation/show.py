"""Two arms, a humanoid and a dog pass a bar on, in the browser. The page starts them."""

import os
import threading
import time

import mujoco
import numpy as np

from .. import client, robots
from .drawing import describe, meshes
from .relay import APRON, BENCH, EDGES, RUNNERS, TEXT, THICK, Relay
from .site import KEY, Site

HINGE = mujoco.mjtJoint.mjJNT_HINGE  # the grippers' fingers and the soles of the feet slide
# What each robot sees itself: the picture that shows more of the scene, if it has two.
VIEWS = {name: f"{name}/{next(iter(runner.cameras.values()))}" for name, runner in RUNNERS.items()}


class Show(Site):
    page = "relay.html"

    def __init__(self, seed=0):
        super().__init__()
        self.relay = self.runner = None
        self.reset(seed)

    def reset(self, seed):
        if self.relay:
            self.relay.world.close()
        self.relay = Relay(seed, tell=self.hear)
        self.contents, self.meshes = meshes(self.relay.world.model)
        self.news = {}  # what a page that opens later needs to know: the last message of each kind and robot
        self.state = "idle"

    def scene(self):
        world = self.relay.world
        names = [world.model.geom(i).name for i in range(world.model.ngeom)]
        return {
            "type": "scene",
            **describe(
                world.model, self.relay.scene.looks, VIEWS, hidden=[name for name in names if name.startswith("bench")]
            ),
            "robot": "relay",
            "robots": robots.titles(),
            "joints": {name: int(np.sum(member.model.jnt_type == HINGE)) for name, member in world.crew.items()},
            "arms": self.arms(),
            "bench": {"corners": BENCH, "edges": EDGES, "thick": THICK, "apron": APRON},
            "text": TEXT,
            "meshes": self.contents,
            "seed": self.relay.seed,
            "news": list(self.news.values()),
            "state": self.state,
            "key": KEY in os.environ,
            "api": client.address().hostname,
        }

    def frame(self):
        world = self.relay.world
        if not self.running() and len(world.recording) > 1000:
            with world.lock:
                del world.recording[:-1]
        return world.time, self.pose(world.snapshot())

    def pose(self, qpos):
        data = self.relay.world.pose(qpos)
        tcps = [data.site(f"{arm}_tcp").xpos for arm in self.arms()]
        return np.concatenate([*tcps, np.hstack([data.xpos, data.xquat]).ravel()])

    def arms(self):
        return [f"{name}/{arm.name}" for name, member in self.relay.world.crew.items() for arm in member.robot.arms]

    # The run

    def running(self):
        return self.runner is not None and self.runner.is_alive()

    def hear(self, message):
        if message["kind"] not in ("plan", "reply"):
            self.news[message["kind"], message.get("name")] = message
        if self.loop:
            self.tell_soon({"type": "news", **message})

    def run(self):
        relay, began = self.relay, time.monotonic()
        self.turn("running")
        passed = relay.run()
        end = "passed" if passed else "stopped" if relay.stopped and not relay.problem else "failed"
        problem = relay.problem or f"The bar did not get to the last robot. It is here: {relay.where()}."
        self.turn(end, seconds=round(time.monotonic() - began), problem=problem)

    def turn(self, state, **more):
        self.state = state
        self.hear({"time": self.relay.world.time, "kind": "state", "state": state, **more})

    async def command(self, order):
        if order["do"] == "stop":
            self.relay.stopped = True
        elif self.running():
            self.note("The robots are working. Stop them first.")
        elif order["do"] == "key":
            await self.use_key(order["key"])
        elif order["do"] == "reset":
            self.reset(max(0, int(order["seed"])))
            self.tell(self.scene())
        elif order["do"] == "start":
            if KEY not in os.environ:
                return self.note("Enter your API key first.")
            self.runner = threading.Thread(target=self.run, daemon=True)
            self.runner.start()

    def left(self):
        self.relay.stopped = True

    def close(self):
        self.relay.stopped = True
        if self.runner:
            self.runner.join(10)
        self.relay.world.close()
