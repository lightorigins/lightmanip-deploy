"""Where the hands have to be, as one smooth path, for robots that move their whole body to follow it.

Poses are 4 x 4 matrices in a fixed, level frame. Hands are in the order of the robot's arms.
"""

import math

import numpy as np

BLEND = 0.3  # seconds until the path is on a new chunk
SLIP = 0.04, math.radians(12)  # beyond this tracking error a chunk starts at the measured hand


def pose(rotation, position):
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = rotation, position
    return result


def poses(rows):
    """From the API's values for a hand: position, X axis, Y axis."""
    x, y = rows[..., 3:6], rows[..., 6:9]
    result = np.zeros((*rows.shape[:-1], 4, 4))
    result[..., :3, :] = np.stack([x, y, np.cross(x, y), rows[..., :3]], axis=-1)
    result[..., 3, 3] = 1
    return result


def values(hands):
    """The other way round."""
    return np.concatenate([hands[..., :3, 3], hands[..., :3, 0], hands[..., :3, 1]], axis=-1)


def mix(a, b, weight):
    """Poses between a and b, for weights from 0 to 1."""
    weight = np.reshape(weight, (-1, 1, 1, 1))
    result = (1 - weight) * a + weight * b
    x = result[..., :3, 0] / np.linalg.norm(result[..., :3, 0], axis=-1, keepdims=True)
    y = result[..., :3, 1] - x * np.sum(x * result[..., :3, 1], axis=-1, keepdims=True)
    y /= np.linalg.norm(y, axis=-1, keepdims=True)
    result[..., :3, :3] = np.stack([x, y, np.cross(x, y)], axis=-1)
    return result


def ease(t):
    t = np.clip(t, 0, 1)
    return t**3 * (10 - 15 * t + 6 * t**2)


def apart(a, b):
    """How far poses are from each other, in meters and in radians."""
    turn = np.einsum("...ij,...ij->...", a[..., :3, :3], b[..., :3, :3])
    return np.linalg.norm(a[..., :3, 3] - b[..., :3, 3], axis=-1), np.arccos(np.clip((turn - 1) / 2, -1, 1))


class Hands:
    """The path has the poses of all TCPs (times x hands x 4 x 4) at some times and stays at its last pose.

    While it is active, the body moves to reach it. Otherwise the robot stands and holds its hands.
    """

    def __init__(self, now, tcps, used=None):
        self.path, self.active = (np.array([now]), np.array([tcps])), False
        self.used = list(range(len(tcps)) if used is None else used)  # the hands that the model moves
        self.coming = 0  # rows of the chunk after this one
        self.slips = 0

    def at(self, times):
        """The TCPs on the path at these times."""
        known, tcps = self.path
        i = np.clip(np.searchsorted(known, times, side="right") - 1, 0, len(known) - 1)
        j = np.minimum(i + 1, len(known) - 1)
        span = np.where(j > i, known[j] - known[i], 1)
        return mix(tcps[i], tcps[j], np.clip((times - known[i]) / span, 0, 1))

    def rest(self, now):
        now = np.array([now])
        self.path, self.active, self.coming = (now, self.at(now)), False, 0

    def begin(self, measured):
        """Where the next chunk starts.

        The body always trails its targets. Starting at the measured hand would pull every chunk back by that error, so
        a chunk continues from the last target unless the error is large.
        """
        target = self.path[1][-1].copy()
        for hand in self.used:
            distance, turn = apart(measured[hand], target[hand])
            if distance > SLIP[0] or turn > SLIP[1]:
                target[hand] = measured[hand]
                self.slips += 1
        return target

    def knows(self, rows):
        """Whether the path already goes through these rows: they are the rest of a chunk."""
        return len(rows) == self.coming

    def follow(self, now, rows, interval):
        """Takes a row of targets and those after it (rows x used hands x 10)."""
        known, self.coming = self.knows(rows), len(rows) - 1
        if known:
            return
        times = now + interval * np.arange(len(rows))
        new = self.at(times)
        here = new[0].copy()
        new[:, self.used] = poses(rows)
        # A chunk begins one row from where the path is, or farther if it starts at the measured hand. This gap closes
        # little by little, while the hands already move on with the chunk.
        gap, none = np.tile(np.eye(4), (2, len(here), 1, 1))
        gap[:, :3, :3] = here[:, :3, :3] @ new[0, :, :3, :3].swapaxes(-1, -2)
        closed = ease((times - now) / BLEND)
        new[..., :3, 3] += (1 - closed)[:, None, None] * (here - new[0])[:, :3, 3]
        new[..., :3, :3] = mix(gap, none, closed)[..., :3, :3] @ new[..., :3, :3]
        self.path, self.active = (times, new), True

    def glide(self, now, goal, speed=0.3):
        """Goes straight to other poses. Returns the seconds that this takes.

        With a hand that first goes up next to the body, the robot steps back.
        """
        start = self.at(np.array([now]))[0]
        distance, turn = apart(start, goal)
        duration = 1.875 * max(distance.max() / speed, turn.max() / 1.2, 0.05)  # ease is 1.875 times faster halfway
        steps = np.linspace(0, 1, 100)
        self.path, self.active, self.coming = (now + duration * steps, mix(start, goal, ease(steps))), True, 0
        return duration
