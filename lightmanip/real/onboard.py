"""Robots that balance. A program on the robot moves the whole body, and this tells it where the hands have to be.

That program has the motors, the remote and a learned controller. It gets the path of the hands from here, on a UDP port
of the same computer, and repeats where they are 50 times a second. A robot has it in its folder onboard, and a Station
in its driver.py that says how it differs from the others.
"""

import socket
import struct
import threading
import time

import numpy as np

from ..hands import Hands, pose, values
from . import station

MAX_STEP = 0.03  # meters from one row to the next
SILENCE = 0.5  # seconds without a word from the program


class Status:
    """What the program says. tool takes the link that its controller moves to the TCP, for each hand."""

    def __init__(self, packet, mark, tool):
        n = len(tool)
        magic, self.mode, self.entry, self.problem, *numbers = struct.unpack(f"<4siIi{n}f5d{24 * n}d", packet)
        if magic != mark + b"S1":
            raise ValueError("Not a status")
        self.closedness, self.time, self.base = numbers[:n], numbers[n], numbers[n + 1 : n + 5]  # x, y, floor, yaw
        links = np.tile(np.eye(4), (2, n, 1, 1))  # measured and wanted
        links[:, :, :3] = np.reshape(numbers[n + 5 :], (2, n, 3, 4))
        self.tcps, self.aim = links @ tool


class Onboard(station.Station):
    PROGRAM: str  # its name
    PORT: int  # the program's. This side has the next one.
    MARK: bytes  # two letters at the start of each message
    TOOL: np.ndarray  # hands x 4 x 4, see Status
    HANDS: int  # the program's mode in which the hands follow the path
    PROBLEMS: dict  # why that mode takes no path yet, by the program's number
    GRIPPER: str  # what to look at when a gripper is silent

    def __init__(self, config, dry_run=False):
        super().__init__(config, dry_run)
        self.used = self.hands_in_use(config)
        self.start_pose, self.rest_pose = (self.in_front(*config[name]) for name in ("start", "rest"))
        self.grip = [float("nan")] * len(self.TOOL)  # NaN leaves a gripper alone
        self.hands = self.entry = self.request = None
        self.status, self.running = None, True
        self.sending = threading.Lock()  # an old request must not follow a new one
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 2**17)  # macOS refuses packets above 9 kB without
        self.thread = threading.Thread(target=self._talk, daemon=True)
        try:
            try:
                self.socket.bind(("127.0.0.1", self.PORT + 1))
            except OSError:
                raise RuntimeError("Another program uses the robot") from None
            self.socket.settimeout(0.05)
            self._ask(active=False, times=[], tcps=np.empty((0, *self.TOOL.shape)))
            self.thread.start()
            deadline = time.monotonic() + 3
            while self.status is None:
                if time.monotonic() > deadline:
                    raise RuntimeError(f"{self.PROGRAM} does not answer. Does it run on this computer?")
                time.sleep(0.02)
            self.open_cameras(config["cameras"])
        except BaseException:
            self.close()
            raise

    # What a robot can have in its own way

    def hands_in_use(self, config):
        """Which hands the model moves, by their numbers."""
        return list(range(len(self.TOOL)))

    @staticmethod
    def in_front(*numbers):
        """The TCPs for a pose in the station.toml, as the robot stands at the origin."""
        raise NotImplementedError

    def advice(self, mode):
        """What the operator has to do for the hands mode."""
        raise NotImplementedError

    # For the command line

    def report(self):
        for name, (x, y, z, *_, shut) in zip(self.arm_order, np.reshape(self.measure(), (-1, 10))):
            print(f"{name} hand: TCP at {x:.3f}, {y:.3f}, {z:.3f} m in the frame of the odometry, gripper {shut:.2f}")

    def start(self):
        """Waits for the hands mode, opens the grippers and brings the hands in front of the robot."""
        told = None
        while (status := self._latest()).mode != self.HANDS or status.problem:
            message = self.PROBLEMS[status.problem] if status.problem else self.advice(status.mode)
            if message != told:
                print(message, flush=True)
                told = message
            time.sleep(0.05)
        self.hands, self.entry = Hands(time.monotonic(), status.aim, self.used), status.entry
        for hand in self.used:
            self.grip[hand] = 0.0
        self._go(self.start_pose)

    def leave(self):
        try:
            if self.hands:
                self._check()
                input(
                    "The robot holds its hands. Clear the way and press Enter to bring them back, or press Ctrl+C to "
                    "leave them where they are. "
                )
                self._go(self.rest_pose)
        except (EOFError, KeyboardInterrupt):
            pass
        except RuntimeError as problem:
            print(problem)
        finally:
            self.close()

    def close(self):
        """The robot goes on standing and holds its hands."""
        if self.hands and self.hands.active:
            self.hold()
        self.running = False
        if self.thread.is_alive():
            self.thread.join()
        self.socket.close()
        super().close()

    # What the client needs

    def observe(self, views):
        self._check()
        status = self._latest()
        return self.pictures(views, status.time), self._state(status.tcps, status)

    def measure(self):
        status = self._latest()
        if not self.hands:
            return self._state(status.tcps, status)
        self._check()
        return self._state(self.hands.begin(status.tcps), status)

    def _state(self, tcps, status):
        shut = np.array(status.closedness)[self.used]
        if np.isnan(shut).any():
            raise RuntimeError(f"No state from a gripper. {self.GRIPPER}")
        return np.column_stack([values(tcps[self.used]), shut]).ravel().tolist()

    def move_to(self, row, upcoming, interval):
        self._check()
        rows = [row, *upcoming]
        if self.dry_run:
            if not self.hands.knows(rows):
                self.explain(rows, self.plan)
            self.hands.coming = len(upcoming)
            return
        if not self.hands.knows(rows):
            self.plan(rows)
        targets = np.reshape(rows, (len(rows), -1, 10))
        for hand, shut in zip(self.used, targets[0, :, 9]):
            self.grip[hand] = float(np.clip(shut, 0, 1))
        self.hands.follow(time.monotonic(), targets, interval)
        self._follow()

    def plan(self, rows):
        """Refuses a chunk that jumps."""
        targets = self.refuse_nonsense(rows)[..., :3]
        steps = np.linalg.norm(np.diff(targets, axis=0), axis=-1)
        if not self.dry_run:  # or the hands are not where the last chunk ended
            starts = np.stack([self.hands.path[1][-1], self._latest().tcps])[..., :3, 3][:, self.used]
            first = np.linalg.norm(targets[0] - starts, axis=-1).min(axis=0)  # from the last target or the hand itself
            steps = np.vstack([first, steps])
        if steps.max(initial=0) > MAX_STEP:
            raise RuntimeError(f"Target refused: a step of {steps.max():.3f} m from one row to the next")

    def hold(self):
        self.hands.rest(time.monotonic())
        self._follow()

    # Between here and the program

    def _go(self, goal):
        """Brings the hands to a pose relative to the standing robot, and waits until they are there."""
        self._check()
        now, (x, y, floor, yaw) = time.monotonic(), self._latest().base
        here = pose([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]], [x, y, floor])
        ends = self.hands.at(np.array([now]))[0]
        ends[self.used] = (here @ goal)[self.used]
        duration = self.hands.glide(now, ends)
        self._follow()
        while time.monotonic() < now + duration + 1:  # the body needs a moment to settle
            self._check()
            time.sleep(0.02)
        self.hold()  # the operator may take a while

    def _latest(self):
        if time.monotonic() - self.status.time > SILENCE:
            raise RuntimeError(f"{self.PROGRAM} does not answer")
        return self.status

    def _check(self):
        """Raises an error when the robot no longer follows the path."""
        status = self._latest()
        if status.mode != self.HANDS:
            raise RuntimeError("The robot left the hands mode")
        if status.entry != self.entry:
            raise RuntimeError(f"The robot holds its hands, see the output of {self.PROGRAM}")

    def _follow(self):
        self._ask(self.hands.active, *self.hands.path)

    def _ask(self, active, times, tcps):
        hand = self.used[0] if len(self.used) == 1 else len(self.used)  # 2 is both
        numbers = self.entry or 0, hand, active, len(times), 0
        header = self.MARK + b"C1" + struct.pack(f"<Iiiii{len(self.TOOL)}f", *numbers, *self.grip)
        links = (tcps @ np.linalg.inv(self.TOOL))[:, :, :3]
        points = np.column_stack([times, links.reshape(-1, 12 * len(self.TOOL))])
        with self.sending:
            self.request = header + points.astype("<f8").tobytes()
            self._send()

    def _send(self):
        try:
            self.socket.sendto(self.request, ("127.0.0.1", self.PORT))
        except ConnectionRefusedError:
            pass  # the answer to an earlier packet: the program does not run

    def _talk(self):
        """Repeats the request 20 times a second, as a packet can get lost. Its times are absolute."""
        sent = 0
        while self.running:
            if time.monotonic() - sent > 0.05:
                sent = time.monotonic()
                with self.sending:
                    self._send()
            try:
                self.status = Status(self.socket.recv(4096), self.MARK, self.TOOL)
            except (TimeoutError, ConnectionError, struct.error, ValueError):
                pass
