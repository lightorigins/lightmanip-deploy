"""Runs one task on a simulated robot with LightManip-0, and writes a video and a result file.

You watch it in the browser, on the page of the studio, which also makes the video. --headless is for computers without
a browser: MuJoCo's plain renderer then draws the model's pictures and the video.
"""

import json
import math
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from .. import robots
from .play import play, timing
from .site import KEY, options, serve
from .station import Station
from .studio import Studio
from .tasks import TASKS, suited

PATIENCE = 30  # seconds for the browser to show the page, and later for the rest of the video


class Run(Studio):
    """A studio that starts its run when the page is there, gets a video of it from the page, and ends with it."""

    def __init__(self, args):
        super().__init__(args.robot, args.task, args.seed)
        self.args, self.result, self.video = args, None, None
        self.complete, self.ending = threading.Event(), False

    def scene(self):
        job = {"instruction": self.args.instruction, "max_steps": self.args.max_steps}
        return {**super().scene(), "job": {**job, "time_scale": self.args.time_scale}, "film": self.runner is None}

    async def command(self, order):
        if order["do"] == "ready":
            if self.runner is None:
                if order["film"] in ("mp4", "webm"):  # which one depends on the browser
                    self.video = (self.args.out / f"run.{order['film']}").open("wb")
                self.start(self.args.instruction, self.args.max_steps, self.args.time_scale)
        elif order["do"] == "filmed":
            self.complete.set()
        else:
            await super().command(order)

    def received(self, data):
        if data[:4] != bytes(4):  # the number of a shot, which is never 0
            super().received(data)
        elif self.video:
            self.video.write(data[4:])

    def run(self, *job):
        self.result = super().run(*job)
        if self.video:
            self.complete.wait(PATIENCE)
        if not self.ending:
            self.tell_soon({"type": "over", "text": f"You find everything in {self.args.out}."})
            self.quit()

    def give_up(self):
        if self.runner is None and self.loop:
            self.quit()

    def left(self):
        super().left()
        self.complete.set()

    def close(self):
        self.ending = True
        self.complete.set()
        super().close()
        if self.video:
            self.video.close()


def write_video(station, path):
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    command += ["-s", "1280x720", "-r", "25", "-i", "-"]
    command += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart"]
    encoder = subprocess.Popen([*command, str(path)], stdin=subprocess.PIPE)
    try:
        station.film(encoder.stdin.write)
        encoder.stdin.close()
    except BrokenPipeError:
        pass  # ffmpeg stopped early and has printed why
    if encoder.wait():
        raise SystemExit("ffmpeg could not write the video")


def main(argv):
    parser = options("simulate", __doc__, port=0)
    parser.add_argument("--robot", choices=robots.names(), default="yam")
    parser.add_argument("--task", choices=TASKS, default="tray")
    parser.add_argument("--seed", type=int, default=0, help="where the objects lie (default: 0)")
    parser.add_argument("--instruction", help="say something else than the task's own instruction")
    parser.add_argument("--max-steps", type=int, default=80, help="each step is one API request (default: 80)")
    parser.add_argument(
        "--time-scale", type=float, default=1, help="1 moves as planned, 0.5 takes twice as long (default: 1)"
    )
    parser.add_argument("--out", type=Path, help="a new directory for the results (default: one in runs)")
    parser.add_argument("--headless", action="store_true", help="without a browser. MuJoCo draws, and ffmpeg is needed")
    args = parser.parse_args(argv)
    robot = robots.load(args.robot)
    args.out = args.out or Path("runs") / time.strftime(f"{args.robot}-{args.task}-%Y%m%d-%H%M%S")
    args.instruction = args.instruction or TASKS[args.task].instruction
    if not os.environ.get(KEY):
        parser.error(f"set {KEY} first, or enter the key in the studio: lightmanip studio")
    if args.task not in suited(robot):
        parser.error(
            f"{args.task} needs {TASKS[args.task].arms} arms. {robot.title} can do: {', '.join(suited(robot))}"
        )
    if args.headless and not shutil.which("ffmpeg"):
        parser.error("install ffmpeg first, it writes the video")
    if args.max_steps < 1:
        parser.error("--max-steps must be at least 1")
    if not 0 < args.time_scale < math.inf:
        parser.error("--time-scale must be greater than 0")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} is not empty, choose a new directory")
    args.out.mkdir(parents=True, exist_ok=True)

    if args.headless:
        station = Station(robot, TASKS[args.task], args.seed)
        try:
            result = play(station, args.instruction, args.max_steps, args.time_scale)
            station.stop()  # drawing the video takes a while, and none of that time belongs in it
            report(args, station, result, drawn_by="mujoco")
            write_video(station, args.out / "run.mp4")
        finally:
            station.close()
    else:
        site = Run(args)
        if args.open:
            timer = threading.Timer(PATIENCE, site.give_up)
            timer.daemon = True
            timer.start()
        serve(site, args)
        if not (result := site.result):
            args.out.rmdir()
            raise SystemExit("No browser has shown the page. Use --no-open and open it yourself, or use --headless.")
        report(args, site.stage, result, drawn_by="browser", fallbacks=site.stage.fallbacks)
        if not site.video:
            print("There is no video: this browser cannot record one.")
    raise SystemExit(1 if result["error"] else 0)


def report(args, station, result, **drawing):
    intervals = timing(station.row_intervals)
    if intervals:
        intervals["p95"] = round(float(np.percentile(station.row_intervals, 95)), 2)
    result = {
        "robot": args.robot,
        "task": args.task,
        "seed": args.seed,
        "instruction": args.instruction,
        "time_scale": args.time_scale,
        **drawing,
        **result,
        "row_interval_ms": intervals,
        "unreachable_targets": int(station.controller.missed),
    }
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"The results are in {args.out}")
