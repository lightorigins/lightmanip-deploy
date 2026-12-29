"""Real arms on a fixed base, each with a driver.

Every chunk is checked as a whole before its first row moves an arm. A row that fails a check raises an error, on which
the client holds the arms and ends the session.
"""

import time
from importlib import import_module

import mujoco
import numpy as np

from .. import robots
from ..kinematics import Kinematics
from ..motion import LOOK_AHEAD
from .controller import Controller
from .station import Station

NEAR = 0.2  # meters: distances between the arms are measured up to this
MAX_STEP, MAX_JOINT_STEP = 0.03, np.radians(10)  # from one row to the next, meters and radians
MAX_MISS, MAX_TURN_MISS = 0.03, np.radians(45)  # how far from a target the closest reachable pose may be
MAX_START = np.radians(70)  # the way to the start pose is only known to be clear from near the rest pose


class Body(Kinematics):
    """The robot's model, with its arms' bases where they are on yours. It also knows the space between two arms."""

    def __init__(self, robot, bases):
        spec, arms = robot.model(), robot.arms
        for arm in arms:
            if arm.name in bases:
                spec.body(arm.base).pos = bases[arm.name]
        for number, arm in enumerate(arms):  # it can touch the other arms, but not itself
            links = spec.joint(arm.joints[0]).parent.find_all("geom")
            if [other.base for other in arms].count(arm.base) == 1:
                links += spec.body(arm.base).geoms
            for geom in links:
                geom.contype, geom.conaffinity, geom.margin = 1 << number, ((1 << len(arms)) - 1) ^ (1 << number), NEAR
        super().__init__(robot, spec.compile())

    def distance(self, joints):
        """Between the convex hulls of two arms' links with open grippers, at most NEAR."""
        self.hands(joints)
        mujoco.mj_collision(self.model, self.data)
        return min(self.data.contact.dist, default=NEAR)


class Arms(Station):
    BEFORE = "The grippers may open and close once. Empty them, fold the arms and press Enter to connect. "

    def __init__(self, config, dry_run=False):
        super().__init__(config, dry_run)
        robot, driver = robots.load(config["robot"]), import_module(f"{robots.__name__}.{config['robot']}.driver")
        self.workspace = np.array([config["workspace"][axis] for axis in "xyz"]).T
        self.clearance = config["clearance"]
        self.start_pose, self.rest_pose = (np.append(np.radians(config[pose]), 1) for pose in ("start", "rest"))
        self.model = Body(robot, config.get("bases", {}))
        self.rows, self.goals = [], []
        self.arms, self.controller = [], None
        self.moved = False  # whether the arms have left the pose that they were connected in
        try:
            self.open_cameras(config["cameras"])
            for name in self.arm_order:
                self.arms.append(driver.Arm(name, config["arms"][name]))
            self.controller = Controller(self.arms, self.model.limits)
        except BaseException:
            self.close()
            raise

    def report(self):
        state = np.reshape(self.measure(), (-1, 10))
        for name, (x, y, z, *_, shut) in zip(self.arm_order, state):
            print(f"{name} arm: TCP at {x:.3f}, {y:.3f}, {z:.3f} m in its base frame, gripper {shut:.2f}")
        if len(self.arms) > 1:
            print(f"The arms are at least {self.model.distance(self.controller.measure()[:, :-1]):.2f} m apart")

    def start(self):
        """Moves the arms to the pose where a task begins and opens the grippers."""
        goal = np.tile(self.start_pose, (len(self.arms), 1))
        if np.abs(self.controller.command() - goal)[:, :-1].max() > MAX_START:
            raise RuntimeError("The arms are too far from the rest pose. Fold them by hand first.")
        self.moved = True
        self.controller.glide(goal)

    def park(self):
        """Folds the arms, by way of the start pose. The grippers stay as they are."""
        if self.controller.running:  # a stop is over once someone sends the arms home
            self.controller.fault = None
        for pose in (self.start_pose, self.rest_pose):
            goal = self.controller.command()
            goal[:, :-1] = pose[:-1]
            self.controller.glide(goal)

    def leave(self):
        """Folds the arms before it lets them go. Ctrl+C at the question lets them go where they are."""
        try:
            if self.moved and self.controller.running:
                input("The arms hold. Clear the way and press Enter to fold them, or support them and press Ctrl+C. ")
                self.park()
            else:
                input("Support the arms unless they are folded. Press Enter to let them go. ")
        except (EOFError, KeyboardInterrupt):
            pass
        except RuntimeError as problem:
            print(f"{problem}. The arms let go now.")
        finally:
            self.close()

    def close(self):
        """Lets the arms go where they are."""
        try:
            if self.controller:
                self.controller.release()
        finally:
            for device in [*self.arms, *self.cameras.values()]:
                try:
                    device.close()
                except Exception as problem:
                    print(f"Could not close {device.name}: {problem}")

    # What the client needs

    def observe(self, views):
        now, state = time.monotonic(), self.measure()
        return self.pictures(views, now), state

    def measure(self):
        self.controller.check()
        joints, state = self.controller.measure(), []
        for (position, axes), opening in zip(self.model.hands(joints[:, :-1]), joints[:, -1]):
            state += [*position, *axes[:, 0], *axes[:, 1], np.clip(1 - opening, 0, 1)]
        return [float(value) for value in state]

    def move_to(self, row, upcoming, interval):
        self.controller.check()
        rows = [row, *upcoming]
        if self.rows[-len(rows) :] != rows:  # the first row of a new chunk
            self.rows, self.goals = [], []
            if self.dry_run:
                self.explain(rows, self.plan)
            else:
                self.goals = self.plan(rows)
            self.rows = rows
        if not self.dry_run:
            self.controller.follow(self.goals[-len(rows) :][: 1 + LOOK_AHEAD], interval)

    def hold(self):
        self.controller.stop()

    # Checks

    def plan(self, rows):
        """Joint angles and gripper openings for the rows of a chunk. Raises an error if a row is not safe."""
        targets = self.refuse_nonsense(rows)
        joints = self.controller.command()[:, :-1]
        before = np.array([position for position, _ in self.model.hands(joints)])
        goals = []
        for number, target in enumerate(targets, 1):
            goal = np.empty((len(self.arms), joints.shape[1] + 1))
            for arm, name in enumerate(self.arm_order):
                here = f"row {number} of the {name} arm"
                at = target[arm, :3]
                if np.any(at < self.workspace[0]) or np.any(at > self.workspace[1]):
                    raise RuntimeError(f"Target refused: {here} leaves the workspace at {np.round(at, 3).tolist()}")
                if np.linalg.norm(at - before[arm]) > MAX_STEP:
                    raise RuntimeError(f"Target refused: {here} is {np.linalg.norm(at - before[arm]):.3f} m away")
                goal[arm, :-1], miss, turn = self.model.solve(arm, joints[arm], target[arm])
                if miss > MAX_MISS or turn > MAX_TURN_MISS:
                    off = f"{miss:.3f} m and {np.degrees(turn):.0f} degrees"
                    raise RuntimeError(f"Target refused: {here} is out of reach by {off}")
                if np.abs(goal[arm, :-1] - joints[arm]).max() > MAX_JOINT_STEP:
                    raise RuntimeError(f"Target refused: {here} turns a joint too far")
                goal[arm, -1] = 1 - np.clip(target[arm, 9], 0, 1)
            if self.model.distance(goal[:, :-1]) < self.clearance:
                raise RuntimeError(f"Target refused: row {number} brings the arms too close to each other")
            joints, before = goal[:, :-1], target[:, :3]
            goals.append(goal)
        return np.array(goals)
