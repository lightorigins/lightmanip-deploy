"""The robots. Each has a folder here, whose __init__.py describes it in ROBOT.

Everything outside of these folders works with any robot that fits the description. To add one, make a folder with its
ROBOT, using yam as a pattern for arms on a fixed base, and as2 or g1 for a robot with a controller of its own. For the
real robot it also needs a station.toml, and a driver.py with a class Arm for real.arms, or with a class Station: for a
robot with a program of its own on board, that is a real.onboard.Onboard.
"""

import math
import pkgutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import import_module

import mujoco

PLAIN = (0.5, 0.5, 0.5, 1)  # MuJoCo draws a shape in its material's color only if its own color is this one


@dataclass(frozen=True)
class Arm:
    """One arm with its gripper. The names are those in the robot's model."""

    name: str  # as in the API's arm_order: left and right, or single if there is only one
    base: str  # the body in whose frame the TCP is given: X forward, Y to the left, Z up. "world" if the robot walks.
    finger: str  # a joint that shows how far the gripper is open
    opened: float  # that joint's position when it is
    closed: float = 0
    speed: float = math.inf  # the most that this joint makes in the simulation, m/s
    # For an arm that moves on its own:
    joints: tuple[str, ...] = ()  # from the shoulder to the wrist
    stiffness: tuple[float, ...] = ()  # of each joint in the simulation, N m/rad
    torque: tuple[float, ...] = ()  # the most that each joint's motor gives in the simulation, N m


@dataclass(frozen=True)
class Robot:
    title: str
    # Makes the MuJoCo model. It needs a camera for each view, and for each arm an actuator <arm>_gripper that takes the
    # finger's position, and a site <arm>_tcp where the fingertips end when they are closed, with X out of them and Y
    # along the jaw.
    model: Callable[[], mujoco.MjSpec]
    arms: tuple[Arm, ...]
    views: tuple[str, ...]  # the cameras, as in the API's layout
    home: Mapping[str, float]  # where the joints are at the start, if not at 0. Those of other actuators stay there.
    desk: tuple[float, float, float]  # a point on the table. Tasks use the space 0.27 to 0.46 m ahead of it.
    floor: float  # the floor's height
    # Where one looks at the robot from, and at what, from the desk point.
    eye: tuple[float, float, float] = (1.62, -0.82, 1.04)
    focus: tuple[float, float, float] = (0.33, 0, 0)
    # What moves the simulated robot, if not its arms alone: a class like simulation.controller.Controller.
    controller: Callable | None = None


def names():
    return [module.name for module in pkgutil.iter_modules(__path__)]


def load(name):
    return import_module(f"{__name__}.{name}").ROBOT


def titles():
    return {name: load(name).title for name in names()}
