"""One simulated robot in the browser. The page can start the model on it, and takes its pictures."""

import asyncio
import os
import struct
import threading
import time
from concurrent.futures import TimeoutError as Late

import numpy as np

from .. import client, robots
from .play import play
from .site import KEY, SHOOT, Site
from .stage import Stage
from .tasks import suited

PATIENCE = 1.5  # seconds for the page to take the pictures, before MuJoCo draws them
EASY = "tray"  # the task to begin with. Every robot can do it


class Studio(Site):
    """One robot with a task and the pages that look at it. The first page in the list takes the model's pictures."""

    def __init__(self, robot="yam", task=None, seed=0):
        super().__init__()
        self.shots, self.shot_id = {}, 0
        self.stage = self.runner = None
        self.last = {"type": "run", "state": "idle"}  # what a page that opens later needs to know
        self.reset(robot, task, seed)

    # The simulation

    def reset(self, robot, task=None, seed=0):
        """Without a task that this robot can do, it gets an easy one."""
        made = robots.load(robot)
        self.tasks = suited(made)
        self.chosen = {"robot": robot, "task": task if task in self.tasks else EASY, "seed": seed}
        if self.stage:
            self.stage.close()
        self.stage = Stage(made, self.tasks[self.chosen["task"]], seed, self.photograph, self.on_plan)
        self.contents, self.meshes = self.stage.meshes()
        self.layout = self.stage.views, self.stage.arm_order
        self.last = {"type": "run", "state": "idle"}

    def scene(self):
        return {
            "type": "scene",
            "robots": robots.titles(),
            "tasks": {name: task.instruction for name, task in self.tasks.items()},
            "meshes": self.contents,
            "run": self.last,
            "key": KEY in os.environ,
            "api": client.address().hostname,
            **self.chosen,
            **self.stage.describe(),
        }

    # The model. All of this runs in the runner's thread.

    def run(self, stage, instruction, max_steps, time_scale):
        began = time.monotonic()

        def progress():
            done, total = stage.progress()
            return {"done": done, "total": total, "seconds": round(time.monotonic() - began, 1)}

        def heard(reply, steps, milliseconds):
            self.tell_run("running", step=steps, latency=round(milliseconds), moving=reply["moving"], **progress())

        result = play(stage, instruction, max_steps, time_scale, heard)
        success, error = result["success"], result["error"]
        reason = (
            error
            or ("the task is done" if success else None)
            or ("stopped by you" if stage.stopped else None)
            or ("the model says that it is done" if result["stop"] else "no steps left")
        )
        end = {"success": success, "failed": bool(error), "reason": reason, "fallbacks": stage.fallbacks}
        self.tell_run("ended", step=result["steps"], **end, **progress())
        return result

    def tell_run(self, state, **news):
        self.last = {"type": "run", "state": state, **news}
        self.tell_soon(self.last)

    def on_plan(self, rows, interval):
        self.tell_soon({"type": "plan", "interval": interval, "arms": self.stage.plan(rows)})

    def photograph(self, views, qpos):
        """The model's pictures, drawn by the page from exactly this state."""
        if not self.pages:
            return None
        try:
            return asyncio.run_coroutine_threadsafe(self.shoot(views, qpos), self.loop).result(PATIENCE + 1)
        except Late:  # the server is busy or ends
            return None

    # The pages. All of this runs in the event loop.

    async def shoot(self, views, qpos):
        self.shot_id += 1
        shot, page = self.shot_id, self.pages[0]
        self.shots[shot] = self.loop.create_future()
        try:
            async with asyncio.timeout(PATIENCE):
                await page.send_bytes(self.pack(SHOOT, shot, self.stage.frame(qpos)))
                images = await self.shots[shot]
            return [images[view] for view in views]
        except (TimeoutError, ConnectionError):
            if page in self.pages:  # another page, if there is one, takes the next pictures
                self.pages.remove(page)
                self.pages.append(page)
        finally:
            del self.shots[shot]

    def received(self, data):
        """The page's answer: the shot's number, the length of each view's JPEG file, and the files."""
        views = self.stage.views
        shot, *lengths = struct.unpack_from(f"<{1 + len(views)}I", data)
        ends = np.cumsum([4 + 4 * len(views), *lengths]).tolist()
        future = self.shots.get(shot)
        if future and not future.done():
            images = [data[a:b] for a, b in zip(ends, ends[1:], strict=False)]
            future.set_result(dict(zip(views, images, strict=True)))

    def frame(self):
        if len(self.stage.recording) > 1000:
            self.stage.forget()
        return self.stage.data.time, self.stage.frame()

    def left(self):
        self.stage.stopped = True  # so no more requests

    def close(self):
        self.stage.stopped = True
        if self.runner:
            self.runner.join(10)
        self.stage.close()

    def running(self):
        return self.runner is not None and self.runner.is_alive()

    async def enter(self, wishes):
        robot = wishes.get("robot")
        if robot not in robots.names() or robot == self.chosen["robot"]:
            return
        if self.running() and not self.pages:  # the page that has just left was watching it
            await asyncio.to_thread(self.runner.join, 10)
        if not self.running():
            self.reset(robot)
            self.tell(self.scene())

    async def command(self, order):
        if order["do"] == "stop":
            self.stage.stopped = True
        elif self.running():
            self.note("The model is running. Stop it first.")
        elif order["do"] == "key":
            await self.use_key(order["key"])
        elif order["do"] == "reset":
            robot, seed = order["robot"], int(order["seed"])
            if robot not in robots.names() or seed < 0:
                raise ValueError(robot, seed)
            self.reset(robot, order["task"], seed)
            self.tell(self.scene())
        elif order["do"] == "start":
            if KEY not in os.environ:
                self.note("Enter your API key first.")
                return
            steps, scale = int(order["max_steps"]), float(order["time_scale"])
            instruction = str(order["instruction"]).strip()
            if not (instruction and 1 <= steps <= 500 and 0.1 <= scale <= 1):
                self.note("Give an instruction, 1 to 500 steps and a speed of 0.1 to 1.")
                return
            self.start(instruction, steps, scale)

    def start(self, *job):
        self.stage.stopped, self.stage.fallbacks = False, 0
        self.tell_run("starting")
        self.runner = threading.Thread(target=self.run, args=(self.stage, *job), daemon=True)
        self.runner.start()
