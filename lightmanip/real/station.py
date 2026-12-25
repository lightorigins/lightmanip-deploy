"""What all real robots have in common: cameras, an operator, and checks of the targets."""

import select
import sys
from importlib import import_module

import numpy as np

from .. import client, robots
from .cameras import Camera


def kind(config):
    """The class for the robot of a station: the one in its driver, or Arms for a driver that only knows single arms."""
    driver = import_module(f"{robots.__name__}.{config['robot']}.driver")
    if hasattr(driver, "Station"):
        return driver.Station
    from .arms import Arms

    return Arms


class Station(client.Robot):
    """With dry_run, the model's targets are checked and printed, but the robot does not follow them.

    Besides the client's methods a kind of robot has report(), start(), leave() and close().
    """

    BEFORE = "Press Enter to connect. "  # what the operator has to do first

    def __init__(self, config, dry_run=False):
        self.views, self.arm_order = self.layout(config)
        self.dry_run, self.cameras = dry_run, {}

    @staticmethod
    def layout(config):
        """The cameras and the arms, as the API names them."""
        robot = robots.load(config["robot"])
        return robot.views, [arm.name for arm in robot.arms]

    def open_cameras(self, settings):
        for view in self.views:
            self.cameras[view] = Camera(view, **settings[view])

    def pictures(self, views, moment):
        """Frames arrive a little after they were taken. The request thread waits for the ones of this moment."""
        return (self.cameras[view].picture(moment) for view in views)

    def finished(self, instruction):
        """The operator decides, with the Enter key."""
        return bool(select.select([sys.stdin], [], [], 0)[0] and sys.stdin.readline())

    def close(self):
        for camera in self.cameras.values():
            camera.close()

    def refuse_nonsense(self, rows):
        """Gives the targets as an array of rows x arms x 10."""
        targets = np.reshape(rows, (-1, len(self.arm_order), 10))
        if not np.isfinite(targets).all():
            raise RuntimeError("Target refused: not a finite number")
        x, y = targets[..., 3:6], targets[..., 6:9]
        if np.abs([(x * x).sum(-1) - 1, (y * y).sum(-1) - 1, (x * y).sum(-1)]).max() > 0.1:
            raise RuntimeError("Target refused: its axes are not unit vectors at a right angle")
        return targets

    def explain(self, rows, check):
        """Prints what a chunk would do, and why check refuses it."""
        here, there = np.reshape(self.measure(), (-1, 10)), np.reshape(rows[-1], (-1, 10))
        for name, a, b in zip(self.arm_order, here, there):
            x, y, z = 100 * (b - a)[:3]
            print(f"  {name}: moves {x:+.1f}, {y:+.1f}, {z:+.1f} cm, gripper {a[9]:.2f} to {b[9]:.2f}")
        try:
            check(rows)
        except RuntimeError as problem:
            print(f"  {problem}")
