"""The simulated station with everything about it that the browser draws."""

import numpy as np

from .drawing import describe, meshes
from .station import TABLE, TABLE_AHEAD, Station


class Stage(Station):
    """photograph(views, qpos) gives JPEG images, or None to use MuJoCo's own renderer. on_plan gets every new chunk."""

    def __init__(self, robot, task, seed=0, photograph=lambda views, qpos: None, on_plan=lambda rows, interval: None):
        self.photograph, self.on_plan = photograph, on_plan
        self.stopped = False  # by the operator
        self.fallbacks = 0  # observations with pictures from MuJoCo
        super().__init__(robot, task, seed)

    def finished(self, instruction):
        return self.stopped or self.succeeded()

    def _images(self, views, qpos):
        images = self.photograph(views, qpos)  # in the request thread, like the rest of this generator
        if images is None:
            self.fallbacks += 1
            try:
                images = list(super()._images(views, qpos))
            except Exception as problem:  # which one depends on the system's OpenGL
                raise RuntimeError(f"the page was too slow, and MuJoCo cannot draw here: {problem}") from problem
        yield from images

    def move_to(self, row, upcoming, interval):
        if self.previous_row is None:  # the first row of a chunk
            self.on_plan([row, *upcoming], interval)
        super().move_to(row, upcoming, interval)

    # For the browser

    def frame(self, qpos=None):
        """The position of each TCP, and position and quaternion of every body."""
        data = self._pose(self.snapshot() if qpos is None else qpos)
        return np.concatenate([data.site_xpos[self.ik.site].ravel(), np.hstack([data.xpos, data.xquat]).ravel()])

    def plan(self, rows):
        """Where a chunk takes each hand: one position in the world's frame for each arm and row."""
        arms = np.reshape(rows, (len(rows), -1, 10))[..., :3].swapaxes(0, 1)
        data = self._pose(self.snapshot())
        turns = data.xmat[self.ik.base].reshape(-1, 3, 3)
        return (data.xpos[self.ik.base][:, None] + arms @ turns.swapaxes(1, 2)).round(5).tolist()

    def forget(self):
        """Drops the recorded motion, which would grow for as long as the page is open."""
        with self.lock:
            del self.recording[:-1]

    def describe(self):
        """The robot, its table and the loose objects."""
        desk = np.array(self.robot.desk)
        return {
            **describe(self.model, self.scene.looks, {view: view for view in self.views}, hidden={"table"}),
            "arms": list(self.arm_order),
            "tables": [{"at": (desk + [TABLE_AHEAD, 0, 0]).tolist(), "size": TABLE}],
            "floor": self.robot.floor,
            "desk": list(self.robot.desk),
            "reach": 1.05,
            "eye": self.robot.eye,
            "focus": self.robot.focus,
        }

    def meshes(self):
        return meshes(self.model)
