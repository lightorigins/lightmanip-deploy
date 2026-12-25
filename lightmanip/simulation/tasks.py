"""The tasks: what lies on the table, what the robot has to do with it, and how to tell that it is done.

Places are given from the robot's desk point: X forward, Y to the left, Z up from the table, all in meters.
"""

from collections.abc import Callable
from typing import NamedTuple

import mujoco
import numpy as np

HALF = 0.02  # half the edge of a block
WALL = 0.0025  # half the thickness of a box's walls and floor
BOX = (0.085, 0.120, 0.030)  # half the size of the large box
SMALL_BOX = (0.080, 0.070, 0.030)
TRAY = (0.078, 0.103, 0.012)
# Metal and hard plastic hardly give way. A priority above the fingertips' makes these values count in every contact.
HARD = {"solref": [0.006, 1], "solimp": [0.95, 0.99, 0.001, 0.5, 2], "condim": 4, "priority": 1}
GRIP = {"friction": [1.1, 0.01, 0.002], **HARD}
RED, YELLOW, GREEN = (0.78, 0.08, 0.07, 1), (0.93, 0.75, 0.10, 1), (0.10, 0.50, 0.20, 1)
BLUE, GREY = (0.05, 0.22, 0.62, 1), (0.42, 0.45, 0.48, 1)


class Look(NamedTuple):
    """What the browser draws in place of a body's collision shapes."""

    kind: str
    size: tuple  # meters, see parts.js
    color: tuple


# Name: look, mass in kg, and how high the body's origin is above the table.
PARTS = {
    "nut": (Look("nut", (0.018, 0.010), (0.62, 0.64, 0.66, 1)), 0.07, 0.010),  # half across the flats, half the height
    "gear": (Look("gear", (0.022, 0.009), (0.90, 0.36, 0.05, 1)), 0.03, 0.009),  # radius, half the height
    "bearing": (Look("bearing", (0.021, 0.008), (0.30, 0.31, 0.33, 1)), 0.06, 0.008),
    "bolt": (Look("bolt", (0.014, 0.007, 0.009, 0.024), (0.20, 0.20, 0.22, 1)), 0.08, 0.0142),  # head, then shaft
    "bracket": (Look("bracket", (0.024, 0.015, 0.003, 0.020), (0.75, 0.05, 0.05, 1)), 0.05, 0.003),
    "housing": (Look("housing", (0.021, 0.015, 0.013), (0.06, 0.42, 0.20, 1)), 0.05, 0.013),
}


class Task(NamedTuple):
    instruction: str
    objects: Callable  # (scene, random generator) -> None
    placed: Callable  # (station, scene) -> (how many things are where they belong, how many there are)
    arms: int = 1  # how many the robot needs
    let_go: bool = True  # whether the hands have to be off everything at the end


class Scene:
    """Adds a task's objects to a world and remembers what they are."""

    def __init__(self, task, seed, desk):
        self.task, self.seed, self.desk = task, seed, desk
        self.looks, self.boxes, self.parts = {}, {}, {}  # by body name: Look, half size, kind of part

    def __call__(self, world):
        self.world = world
        self.task.objects(self, np.random.default_rng(self.seed))
        del self.world

    def _body(self, name, look, xy, height, yaw):
        turn = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        body = self.world.add_body(name=name, pos=np.add(self.desk, [*xy, height + 0.0005]), quat=turn)
        body.add_freejoint()
        self.looks[name] = look
        return body

    def block(self, name, xy, yaw, color, half=HALF):
        """A cube, or a bar if half of its size is given along each axis."""
        size = np.broadcast_to(half, 3).tolist()
        body = self._body(name, Look("block", tuple(size), color), xy, size[2], yaw)
        grip = {"friction": [1.2, 0.01, 0.001], "condim": 4}
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=size, rgba=color, mass=0.03, **grip)
        self.parts[name] = "block"

    def box(self, name, half, xy, color, yaw=0):
        """An open box. It stands loose on the table like everything else."""
        body = self._body(name, Look("box", (*half, WALL), color), xy, 0, yaw)
        x, y, z = half
        shapes = [([x, y, WALL], [0, 0, WALL])]
        for side in (-1, 1):
            shapes.append(([WALL, y, z], [side * (x - WALL), 0, z]))
            shapes.append(([x, WALL, z], [0, side * (y - WALL), z]))
        for size, pos in shapes:
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos, rgba=color, mass=0.07, **GRIP)
        self.boxes[name] = half

    def part(self, name, kind, xy, yaw):
        look, mass, height = PARTS[kind]
        body = self._body(name, look, xy, height, yaw)
        kinds, common = mujoco.mjtGeom, {"rgba": look.color, **GRIP}
        a, b, *rest = look.size
        if kind == "nut":
            self._hexagon(body, a, b, mass, common)
        elif kind == "bolt":  # lies along X, the head at the back
            radius, length = rest
            self._hexagon(body, a, b, mass / 2, {**common, "pos": [-length, 0, 0]}, axis=0)
            shaft = {"size": [radius, length, 0], "pos": [b, 0, 0], "quat": [np.sqrt(0.5), 0, np.sqrt(0.5), 0]}
            body.add_geom(type=kinds.mjGEOM_CYLINDER, mass=mass / 2, **shaft, **common)
        elif kind == "bracket":  # a foot with a plate that stands on one end
            thick, tall = rest
            body.add_geom(type=kinds.mjGEOM_BOX, size=[a, b, thick], mass=mass / 2, **common)
            at = [thick - a, 0, tall - thick]
            body.add_geom(type=kinds.mjGEOM_BOX, size=[thick, b, tall], pos=at, mass=mass / 2, **common)
        elif kind == "housing":
            body.add_geom(type=kinds.mjGEOM_BOX, size=[a, b, *rest], mass=mass, **common)
        else:
            body.add_geom(type=kinds.mjGEOM_CYLINDER, size=[a, b, 0], mass=mass, **common)
        self.parts[name] = kind

    def _hexagon(self, body, flat, half, mass, options, axis=2):
        """A hexagonal prism around an axis of the body: three crossed bars cover exactly its shape."""
        size = [half, flat, flat * np.tan(np.pi / 6)] if axis == 0 else [flat, flat * np.tan(np.pi / 6), half]
        for turn in np.arange(3) * np.pi / 3:
            quat = np.eye(4)[0] * np.cos(turn / 2) + np.eye(4)[1 + axis] * np.sin(turn / 2)
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=size, quat=quat, mass=mass / 3, **options)


def spot(rng, side, near, far):
    """A place near to far meters from the middle, on the left (1) or on the right (-1)."""
    return rng.uniform(0.33, 0.43), side * rng.uniform(near, far)


def scatter(rng, count, sides):
    """Places at least 8 cm apart, count of them on each side."""
    places = []
    for side in sides:
        for _ in range(count):
            for _ in range(1000):
                at = np.array([rng.uniform(0.27, 0.42), side * rng.uniform(0.20, 0.42)])
                if all(np.linalg.norm(at - other) > 0.08 for other in places):
                    break
            places.append(at)
    return places


def inside(station, scene, part, box):
    x, y, z = scene.boxes[box]
    at = station.position(part, box)  # the box may have been moved
    return bool(abs(at[0]) < x and abs(at[1]) < y and 0 < at[2] < 2 * z + 0.02)


def all_inside(station, scene):
    (box,) = scene.boxes
    return sum(inside(station, scene, part, box) for part in scene.parts), len(scene.parts)


# With blocks


def tray_objects(scene, rng):
    side = rng.choice([-1, 1])
    scene.box("tray", TRAY, (rng.uniform(0.39, 0.44), rng.uniform(-0.03, 0.03)), BLUE)
    scene.block("red", spot(rng, side, 0.18, 0.26), rng.uniform(-0.7, 0.7), RED)
    scene.block("yellow", spot(rng, -side, 0.18, 0.26), rng.uniform(-0.7, 0.7), YELLOW)


def in_tray(station, scene):
    return int(inside(station, scene, "red", "tray")), 1


def stack_objects(scene, rng):
    side = rng.choice([-1, 1])
    scene.block("red", spot(rng, side, 0.06, 0.12), rng.uniform(-0.7, 0.7), RED, HALF + 0.002)
    scene.block("yellow", spot(rng, side, 0.20, 0.27), rng.uniform(-0.7, 0.7), YELLOW, HALF - 0.002)
    scene.block("green", spot(rng, -side, 0.12, 0.25), rng.uniform(-0.7, 0.7), GREEN)


def stacked(station, scene):
    x, y, z = station.position("yellow") - station.position("red")  # half their edges add up to 2 * HALF
    return int(np.hypot(x, y) < HALF and abs(z - 2 * HALF) < 0.005), 1


def pair_objects(scene, rng):
    scene.block("yellow", spot(rng, 1, 0.12, 0.25), rng.uniform(-0.7, 0.7), YELLOW)
    scene.block("red", spot(rng, -1, 0.12, 0.25), rng.uniform(-0.7, 0.7), RED)


def both_up(station, scene):
    return sum(bool(station.position(part)[2] > HALF + 0.05) for part in scene.parts), len(scene.parts)


# With machine parts


def pack_objects(scene, rng):
    scene.box("box", BOX, (0.36, 0), BLUE)
    kinds = rng.permutation(list(PARTS))
    for kind, at in zip(kinds, scatter(rng, 3, (1, -1)), strict=True):
        scene.part(str(kind), str(kind), at, rng.uniform(-np.pi, np.pi))


def sort_objects(scene, rng):
    scene.box("blue box", SMALL_BOX, (0.37, 0.085), BLUE)
    scene.box("grey box", SMALL_BOX, (0.37, -0.085), GREY)
    kinds = ["gear", "gear", "nut", "nut"]  # one of each on either side, so both arms have to cross the middle
    for i, (kind, at) in enumerate(zip(np.roll(kinds, 1), scatter(rng, 2, (1, -1)), strict=True)):
        scene.part(f"{kind} {i}", str(kind), at, rng.uniform(-np.pi, np.pi))


def sorted_out(station, scene):
    home = {"gear": "blue box", "nut": "grey box"}
    return sum(inside(station, scene, part, home[kind]) for part, kind in scene.parts.items()), len(scene.parts)


def lift_objects(scene, rng):
    middle = np.array([rng.uniform(0.33, 0.37), rng.uniform(-0.03, 0.03)])
    scene.box("box", BOX, middle, BLUE)
    for i, (kind, side) in enumerate((("gear", -1), ("housing", 0), ("nut", 1))):
        scene.part(kind, kind, middle + [0.02 * (-1) ** i, 0.07 * side], rng.uniform(-0.3, 0.3))


def lifted(station, scene):
    x, y, z = BOX
    held = True
    for hand in station.hands("box"):  # each has to be at a wall or the rim
        at = np.abs(hand - [0, 0, z])
        held &= bool(np.all(at < [x + 0.03, y + 0.03, z + 0.04]) and (at[0] > x - 0.03 or at[1] > y - 0.03))
    count, total = all_inside(station, scene)
    return int(held and station.position("box")[2] > 0.06 and count == total), 1


TASKS = {
    "pack": Task("Put all the parts into the blue box.", pack_objects, all_inside, arms=2),
    "sort": Task(
        "Put the orange gears into the blue box and the silver nuts into the grey box.",
        sort_objects,
        sorted_out,
        arms=2,
    ),
    "lift": Task("Lift the blue box off the table with both hands.", lift_objects, lifted, arms=2, let_go=False),
    "tray": Task("Pick up the red block and put it into the blue tray.", tray_objects, in_tray),
    "stack": Task("Pick up the yellow block and stack it on top of the red block.", stack_objects, stacked),
    "pair": Task(
        "Pick up the yellow block with the left hand and the red block with the right hand.",
        pair_objects,
        both_up,
        arms=2,
        let_go=False,
    ),
}


def suited(robot):
    """The tasks for which the robot has enough arms."""
    return {name: task for name, task in TASKS.items() if len(robot.arms) >= task.arms}
