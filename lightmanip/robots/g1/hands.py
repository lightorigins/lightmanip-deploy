"""The hands of the G1, left, then right. The simulated and the real robot use it."""

import json
from pathlib import Path

import numpy as np

LEFT, RIGHT = 0, 1
MODEL = Path(__file__).parent / "model"
BODY = json.loads((MODEL / "g1.json").read_text())
# The TCP, at the front end of the fingertips, in the frame of the palm, which the whole-body controller moves.
TOOL = np.tile(np.eye(4), (2, 1, 1))
TOOL[:, :3, 3] = BODY["tcp_in_palm"]


def to_palms(tcps):
    return tcps @ np.linalg.inv(TOOL)


def to_tcps(palms):
    return palms @ TOOL


def in_front(x, y, z, *quaternion):
    """The TCPs for a pose of the right palm and its mirror image for the left one, as the robot stands at the origin.

    x points ahead, y to the left and z up from the floor. The quaternion is w, x, y, z.
    """
    w, a, b, c = np.array(quaternion) / np.linalg.norm(quaternion)
    palms = np.tile(np.eye(4), (2, 1, 1))
    for hand, s in (LEFT, -1), (RIGHT, 1):
        palms[hand, :3] = [
            [1 - 2 * (b * b + c * c), 2 * s * (a * b - w * c), 2 * (a * c + w * b), x],
            [2 * s * (a * b + w * c), 1 - 2 * (a * a + c * c), 2 * s * (b * c - w * a), s * y],
            [2 * (a * c - w * b), 2 * s * (b * c + w * a), 1 - 2 * (a * a + b * b), z],
        ]
    return to_tcps(palms)
