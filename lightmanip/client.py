"""A client for the LightManip-0 Manipulation API. Needs only the standard library."""

import base64
import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from pathlib import Path
from urllib.parse import urlsplit

MODEL = "LightManip-0"
API = "https://api.lightorigins.cn"  # for mainland China. Elsewhere set LIGHT_API_BASE to https://api.lightorigins.com
PAUSES = (0.5, 1)  # seconds before each new try when the service is busy, and up to twice as long


def address():
    """The API's address, in its parts."""
    return urlsplit(os.environ.get("LIGHT_API_BASE") or API)


class Busy(RuntimeError):
    """The service did not take the request (HTTP 429), so it can be sent again."""


def again(act):
    """Does something once more that the service was too busy for."""
    for tries, pause in enumerate(PAUSES, 1):
        time.sleep(random.uniform(pause, 2 * pause))
        try:
            return act()
        except Busy:
            if tries == len(PAUSES):
                raise


class Session:
    """One robot's session. Send the next step only after the previous reply.

    The robot's cameras and arms choose the layout. GET /v1/manipulation/config lists all of them.
    """

    def __init__(self, views, arm_order):
        base = address()
        if base.scheme == "https":
            self.http = HTTPSConnection(base.hostname, base.port, timeout=20)
        elif base.scheme == "http" and base.hostname == "127.0.0.1":
            self.http = HTTPConnection(base.hostname, base.port, timeout=20)
        else:
            raise SystemExit("Use HTTPS for the API endpoint")
        self.request_id = None
        self.id = None
        self.instruction = None
        self.next_step = 0

        def configuration():
            return self.call("GET", "/v1/manipulation/config")

        try:
            layouts = configuration()["layouts"]
        except Busy:
            layouts = again(configuration)["layouts"]
        wanted = set(views), list(arm_order), "tcp"
        fits = [item for item in layouts if (set(item["views"]), item["arm_order"], item["pose_frame"]) == wanted]
        self.config = fits[0] if fits else None
        if self.config is None:
            self.http.close()
            raise RuntimeError(f"No TCP layout for the cameras {sorted(views)} and the arms {list(arm_order)}")

    tell = staticmethod(print)  # hears of every request

    def call(self, method, path, body=None, headers=None):
        headers = {"Authorization": f"Bearer {os.environ['LIGHT_API_KEY']}", **(headers or {})}
        if body is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(body)
        try:
            self.http.request(method, path, body, headers)
            response = self.http.getresponse()
            raw = response.read()
        except (OSError, HTTPException):
            self.http.close()  # the next request opens a new connection
            raise
        self.request_id = response.getheader("X-Request-Id", "-")
        status = f"HTTP {response.status} X-Request-Id: {self.request_id}"
        self.tell(method, status)
        if method == "DELETE" and response.status == 204:
            return
        if response.status != 200:
            reason = raw.decode(errors="replace").strip()[:300]
            raise (Busy if response.status == 429 else RuntimeError)(f"{status} {reason}")
        if method == "POST" and self.id is None:
            self.id = response.getheader("X-Session-ID")
            if not self.id:
                raise RuntimeError(f"Missing X-Session-ID ({status})")
        try:
            return json.loads(raw)
        except (ValueError, UnicodeError) as problem:
            raise RuntimeError(f"Invalid JSON ({status})") from problem

    def step(self, instruction, images, state):
        if len(state) != self.config["state_dim"] or len(images) != len(self.config["views"]):
            raise ValueError("Observation does not match the selected layout")
        moving = instruction == self.instruction  # the arms are still running the previous chunk
        body = {
            "model": MODEL,
            "instruction": instruction,
            "step": self.next_step,
            "image_lead": self.config["image_lead"] if moving else 0,
            "pose_frame": "tcp",
            "state": state,
            "images": [base64.b64encode(image).decode() for image in images],
        }
        if not self.next_step:
            body["layout_id"] = self.config["layout_id"]
        reply = self.call("POST", "/v1/inference", body, {"X-Session-ID": self.id or "NEW_SESSION"})
        if not self.valid_reply(reply, body):
            raise RuntimeError(f"Invalid step {self.next_step} response. X-Request-Id: {self.request_id}")
        self.tell("step", reply["step"], "stop:", reply["stop"])
        self.next_step += 1
        self.instruction = instruction
        return reply

    def valid_reply(self, reply, body):
        if not isinstance(reply, dict):
            return False
        rows, moving = reply.get("relative_actions"), reply.get("moving")
        return (
            all(reply.get(key) == body[key] for key in ("step", "pose_frame", "image_lead"))
            and reply.get("fps") == self.config["fps"]
            and isinstance(reply.get("stop"), bool)
            and isinstance(moving, list)
            and len(moving) == len(self.config["arm_order"])
            and all(isinstance(flag, bool) for flag in moving)
            and isinstance(rows, list)
            and len(rows) == self.config["chunk_size"]
            and all(isinstance(row, list) and len(row) == self.config["action_dim"] for row in rows)
            and all(type(x) in (int, float) and math.isfinite(x) for row in rows for x in row)
        )

    def close(self):
        try:
            if self.id:
                self.call("DELETE", f"/v1/manipulation/sessions/{self.id}")
        finally:
            self.http.close()


class Robot:
    """What run needs from a robot. Write a subclass for yours.

    The measured state and a row of targets have 10 values for each arm, in the order of
    arm_order: the position of the TCP in meters (3), its X axis, which points to the
    fingertips (3), its Y axis, along which the jaw opens (3), and the gripper, from 0 for
    open to 1 for closed. Give the poses of an arm in one fixed frame, such as its base.
    """

    views = ("top", "left", "right")  # your cameras. A robot with one arm has left on its wrist, with or without top.
    arm_order = ("left", "right")  # your arms, or ("single",)

    def observe(self, views):
        """Freeze one observation now. Return (images in view order, measured state).

        Images can be a lazy iterable of JPEG or PNG bytes. Defer encoding, never the snapshot.
        """
        raise NotImplementedError

    def measure(self):
        """The measured state."""
        raise NotImplementedError

    def move_to(self, row, upcoming, interval):
        """Gives one row of targets to the controller and returns at once.

        For controllers that plan ahead, upcoming holds the rows of the chunk after it, and
        interval is the time from one row to the next in seconds.
        """
        raise NotImplementedError

    def hold(self):
        """Keeps the arms and grippers at the last target."""
        raise NotImplementedError

    def finished(self, instruction):
        """Whether the instruction is done, by your own check."""
        return False

    def time(self):
        """The robot's clock in seconds. A simulation can have one of its own."""
        return time.monotonic()

    def wait(self, moment):
        """Returns when the clock has reached a moment."""
        time.sleep(max(0, moment - self.time()))


class Recorded(Robot):
    """Replay one synchronized observation without commanding hardware."""

    def __init__(self):
        self.state = json.loads(Path("state.json").read_text())
        self.images = {view: Path(f"{view}.jpg").read_bytes() for view in self.views}

    def observe(self, views):
        return [self.images[view] for view in views], self.state

    def measure(self):
        return self.state

    def move_to(self, row, upcoming, interval):
        pass

    def hold(self):
        pass


def place(row, start):
    """One row of targets for arms that start the chunk at the poses in start. Gripper values stay."""
    target = []
    for i in range(0, len(row), 10):  # each arm
        here, x, y = start[i : i + 3], start[i + 3 : i + 6], start[i + 6 : i + 9]
        z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]]

        def turn(v, x=x, y=y, z=z):
            return [v[0] * x[k] + v[1] * y[k] + v[2] * z[k] for k in range(3)]

        target += [h + d for h, d in zip(here, turn(row[i : i + 3]))]
        target += turn(row[i + 3 : i + 6]) + turn(row[i + 6 : i + 9]) + [row[i + 9]]
    return target


def run(robot, instructions, max_steps, session=None, time_scale=1):
    """Runs the instructions one after another in one session, each for at most max_steps steps.

    time_scale is how fast the arms run the rows. At 1 they move as the service planned, at 0.5
    they take twice as long. Only the client knows it: the requests stay the same.
    """
    if not 0 < time_scale < math.inf:
        raise ValueError("time_scale must be greater than 0")
    if max_steps < 1 or not instructions:
        raise ValueError("Provide an instruction and at least one step")
    session = session or Session(robot.views, robot.arm_order)
    config = session.config
    interval = 1 / (config["fps"] * time_scale)
    lead_rows = round(config["image_lead"] * config["fps"] / config["block_hz"])
    capture_at = config["chunk_size"] - lead_rows

    def send(instruction, images, state):
        return session.step(instruction, list(images), state)

    def look_and_send(instruction):
        images, state = robot.observe(config["views"])
        return background.submit(send, instruction, images, state).result(), state

    with ThreadPoolExecutor(max_workers=1) as background:
        target = None
        try:
            for instruction in instructions:
                images, end = robot.observe(config["views"])
                if target is None:
                    target = end
                pending = background.submit(send, instruction, images, end)
                for count in range(1, max_steps + 1):
                    try:
                        reply = pending.result()
                    except Busy:  # the arms rest at the last target meanwhile
                        reply, end = again(lambda instruction=instruction: look_and_send(instruction))
                    if reply["stop"] or robot.finished(instruction):
                        break
                    start = []
                    for arm, moving in enumerate(reply["moving"]):
                        start += (end if moving else target)[10 * arm : 10 * arm + 10]
                    rows = [place(row, start) for row in reply["relative_actions"]]
                    target = rows[-1]
                    due = robot.time()
                    for i, row in enumerate(rows):
                        robot.move_to(row, rows[i + 1 :], interval)
                        due += interval
                        robot.wait(due)
                        if i + 1 == capture_at and count < max_steps:
                            pending = background.submit(send, instruction, *robot.observe(config["views"]))
                    end = robot.measure()
                else:
                    return reply
            return reply
        finally:
            try:
                robot.hold()
            finally:
                background.submit(session.close).result()


if __name__ == "__main__":
    result = run(Recorded(), ["Put the cup on the plate."], max_steps=20)
    actions = result["relative_actions"]
    print("relative_actions:", len(actions), "x", len(actions[0]))
