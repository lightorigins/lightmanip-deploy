"""The smooth path through the rows that the model plans. The simulated and the real arms follow the same one."""

import numpy as np

LOOK_AHEAD = 9  # rows, 0.3 seconds at time scale 1


class Curve:
    """Cubic pieces through points that are interval seconds apart. The arm rests at the last point."""

    def __init__(self, start, points, speed=0, interval=1):
        self.start, self.points, self.speeds, self.interval = start, points, np.zeros_like(points), interval
        self.speeds[0] = speed
        self.speeds[1:-1] = (points[2:] - points[:-2]) / (2 * interval)

    def at(self, now):
        """Position, velocity and acceleration."""
        h = self.interval
        k, s = divmod(max(now - self.start, 0) / h, 1)
        if k >= len(self.points) - 1:
            return self.points[-1], np.zeros_like(self.points[-1]), np.zeros_like(self.points[-1])
        (p, q), (u, v) = self.points[int(k) :][:2], self.speeds[int(k) :][:2] * h
        a, b = 2 * (p - q) + u + v, 3 * (q - p) - 2 * u - v
        return p + s * (u + s * (b + s * a)), (u + s * (2 * b + 3 * s * a)) / h, (2 * b + 6 * s * a) / h**2

    def onward(self, now, points, interval, joints=None):
        """The curve that goes on from here through a new row and the rows after it, interval seconds apart.

        If this curve has led the arm to the new row, the next one goes on to the row after it, to not fall behind.
        Only the first so many joints count for that.
        """
        position, speed, _ = self.at(now)
        if len(points) > 1:
            off, step = (np.abs(place - points[0])[:joints].max() for place in (position, points[1]))
            points = points[1:] if off < max(step / 2, np.radians(1)) else points
        return Curve(now, np.array([position, *points]), speed, interval)
