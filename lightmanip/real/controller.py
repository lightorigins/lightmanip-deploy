"""The joint controller of the real arms.

200 times a second it sends each arm the next point of a smooth curve through the rows that are still to come, with a
small correction for friction and for weight that the arm does not hold by itself. It also watches the arms, and stops
all of them when one gets stuck or leaves its joint limits. Units are rad and s.
"""

import threading
import time

import numpy as np

from ..motion import Curve

RATE = 200  # cycles a second
MAX_LAG, MAX_LAG_TIME = np.radians(10), 0.5  # an arm this far behind its command for this long is stuck
MAX_OUTSIDE = np.radians(2)  # beyond a joint limit
CORRECTION_RATE, MAX_CORRECTION = 5, np.radians(2)  # how fast it grows, in rad/s for each rad of error, and how far
GRIPPER_SPEED = 2  # full strokes a second. The geared motor hits hard at full speed.
GLIDE_SPEED = 0.3
STOP_TIME = 0.1
RELEASE_TIME, SINK_TIME = 2, 2


class Controller:
    """Holds the arms where they are until it gets something to follow. Lines are arms, columns are joints.

    The last column is the opening of the gripper, from 0 for closed to 1 for open.
    """

    def __init__(self, arms, limits):
        self.arms, self.limits = arms, limits
        self.lock = threading.Lock()
        self.fault = None  # why the arms were stopped
        self.lag_time, self.correction = np.zeros(limits.shape[:2]), np.zeros(limits.shape[:2])
        measured = self.measure()
        measured[:, :-1] = np.clip(measured[:, :-1], limits[..., 0], limits[..., 1])
        self.curves = [Curve(time.monotonic(), position[None]) for position in measured]
        self.openings = measured[:, -1]
        self.running, self.thread = True, threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def measure(self):
        return np.array([arm.measure() for arm in self.arms])

    def command(self):
        """Where the arms should be now."""
        now = time.monotonic()
        with self.lock:
            return np.array([curve.at(now)[0] for curve in self.curves])

    def check(self):
        if self.fault:
            raise RuntimeError(self.fault)

    def follow(self, goals, interval):
        """Takes a new row and the rows after it, interval seconds apart."""
        now = time.monotonic()
        with self.lock:
            if self.fault:
                return
            for arm, points in enumerate(np.swapaxes(goals, 0, 1)):
                self.curves[arm] = self.curves[arm].onward(now, points, interval, joints=-1)

    def glide(self, goal):
        """Moves the arms slowly to a pose, in a straight line in joint space, and waits for them."""
        start, now = self.command(), time.monotonic()
        seconds = max(1.5 * np.abs(goal - start)[:, :-1].max() / GLIDE_SPEED, 1)
        with self.lock:
            self.curves = [Curve(now, np.array(way), 0, seconds) for way in zip(start, goal)]
        while time.monotonic() < now + seconds + 0.5:
            self.check()
            time.sleep(0.05)

    def stop(self):
        """Brings the arms to rest within STOP_TIME."""
        now = time.monotonic()
        with self.lock:
            for arm, curve in enumerate(self.curves):
                position, speed, _ = curve.at(now)
                self.curves[arm] = Curve(now, np.array([position, position + speed * STOP_TIME / 2]), speed, STOP_TIME)

    def release(self):
        """Lets the arms go: stiffness and weight support fade out, and damping slows them until they lie still."""
        self.running = False
        self.thread.join()
        for share in np.linspace(1, 0, RELEASE_TIME * RATE):
            self._hold(share)
            time.sleep(1 / RATE)
        time.sleep(SINK_TIME)

    def _hold(self, share=1):
        """Keeps every arm that still has its motors where it is, and its gripper at its target."""
        for arm, opening in zip(self.arms, self.openings):
            if arm.alive():
                position = arm.measure()[:-1]
                arm.command(np.append(position, opening), 0 * position, share)

    def _run(self):
        due = time.monotonic()
        try:
            while self.running:
                self._cycle()
                due = max(due + 1 / RATE, time.monotonic())  # a late cycle is not made up for
                time.sleep(max(0, due - time.monotonic()))
        except Exception as problem:  # such as an arm that has lost its motors
            self.fault, self.running = str(problem) or repr(problem), False
            self._hold()  # an arm that repeats its last command needs one that holds still

    def _cycle(self):
        measured, now = self.measure(), time.monotonic()
        with self.lock:
            position, velocity, _ = np.array([curve.at(now) for curve in self.curves]).swapaxes(0, 1)
            if not self.fault:
                self.fault = self._problem(measured[:, :-1], position[:, :-1])
                if self.fault:
                    position[:, :-1], velocity[:] = measured[:, :-1], 0  # the grippers keep what they hold
                    self.curves = [Curve(now, joints[None]) for joints in position]
                    self.lag_time[:] = 0
        correction = self.correction + CORRECTION_RATE / RATE * (position - measured)[:, :-1]
        self.correction = np.clip(correction, -MAX_CORRECTION, MAX_CORRECTION)
        step = GRIPPER_SPEED / RATE
        self.openings = self.openings + np.clip(position[:, -1] - self.openings, -step, step)
        for i, arm in enumerate(self.arms):
            arm.command(np.append(position[i, :-1] + self.correction[i], self.openings[i]), velocity[i, :-1])

    def _problem(self, measured, position):
        outside = np.maximum(self.limits[..., 0] - measured, measured - self.limits[..., 1]) > MAX_OUTSIDE
        self.lag_time = np.where(np.abs(position - measured) > MAX_LAG, self.lag_time + 1 / RATE, 0)
        for arm, joint in np.argwhere(outside | (self.lag_time > MAX_LAG_TIME)):
            what = "is outside its limits" if outside[arm, joint] else "is stuck"
            return f"J{joint + 1} of the {self.arms[arm].name} arm {what}"
