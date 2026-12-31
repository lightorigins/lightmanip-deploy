"""Run LightManip-0 with a local robot or a recorded observation."""

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lightorigins import Session as _Session
from lightorigins.manipulation import API, MODEL, Busy, address, again

__all__ = ["API", "MODEL", "Busy", "Recorded", "Robot", "Session", "address", "place", "run"]


class Session(_Session):
    tell = staticmethod(print)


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
