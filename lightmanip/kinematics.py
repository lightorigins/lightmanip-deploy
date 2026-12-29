"""Where a robot's hands are, and the joint angles that bring them somewhere else. Units are m and rad."""

import mujoco
import numpy as np

LIMIT_MARGIN = np.radians(2)  # inverse kinematics stays this far inside the joint limits
TURN_WEIGHT = 0.3  # meters: 1 rad counts as much as 0.3 m
LEAST_DAMPING = 1e-4


class Kinematics:
    """For a compiled MuJoCo model that has the robot in it. Arms are numbers, in the order of the description."""

    def __init__(self, robot, model):
        self.model, self.data = model, mujoco.MjData(model)
        joints = np.array([[model.joint(name).id for name in arm.joints] for arm in robot.arms], int)
        self.qpos, self.dofs = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        self.limits = model.jnt_range[joints]
        self.site = [model.site(f"{arm.name}_tcp").id for arm in robot.arms]
        self.base = [model.body(arm.base).id for arm in robot.arms]
        for name, position in robot.home.items():
            self.data.qpos[model.joint(name).qposadr] = position
        self.home = self.data.qpos.copy()

    def tcp(self, data, arm):
        """Position and axes of the TCP in the arm's base frame: X out of the fingertips, Y along the jaw."""
        base, site = self.base[arm], self.site[arm]
        turn = data.xmat[base].reshape(3, 3).T
        return turn @ (data.site_xpos[site] - data.xpos[base]), turn @ data.site_xmat[site].reshape(3, 3)

    def hands(self, joints):
        """The TCP of every arm, for joint angles with one line for each arm."""
        self.data.qpos[self.qpos] = joints
        mujoco.mj_kinematics(self.model, self.data)
        return [self.tcp(self.data, arm) for arm in range(len(self.site))]

    def solve(self, arm, joints, target):
        """One arm's joint angles for a row's TCP pose, found from the given angles with the Levenberg-Marquardt method.

        Also returns how far off they are, in meters and in radians. Out of reach, they are the closest that it found.
        """
        position, x, y = target[:3], target[3:6], target[6:9]
        x = x / np.linalg.norm(x)
        y = y - x * (x @ y)
        y = y / np.linalg.norm(y)
        wanted = np.stack([x, y, np.cross(x, y)], 1)
        # An arm that starts in the margin may stay there, but goes no closer to the limit.
        low, high = self.limits[arm].T
        low, high = np.minimum(low + LIMIT_MARGIN, joints), np.maximum(high - LIMIT_MARGIN, joints)
        error, jacobian = self._error(arm, joints, position, wanted)
        damping = LEAST_DAMPING
        for _ in range(40):
            if np.abs(error).max() < 2e-4:
                break
            step = _step(jacobian, error, damping)
            stuck = (joints <= low) & (step < 0) | (joints >= high) & (step > 0)
            if stuck.any():  # the other joints do what they can without those that are at their limit
                step = _step(jacobian * ~stuck, error, damping)
            tried = np.clip(joints + np.clip(step, -0.2, 0.2), low, high)
            if np.abs(tried - joints).max() < 1e-5:
                break
            left, turned = self._error(arm, tried, position, wanted)
            if np.linalg.norm(left) < np.linalg.norm(error):
                joints, error, jacobian, damping = tried, left, turned, max(damping / 10, LEAST_DAMPING)
            else:
                damping *= 10
        return joints, np.linalg.norm(error[:3]), np.linalg.norm(error[3:]) / TURN_WEIGHT

    def _error(self, arm, joints, position, wanted):
        """What is missing to a pose, with the turn in meters, and how the joints change the pose."""
        m, d, quat, turn, jacobian = self.model, self.data, np.zeros(4), np.zeros(3), np.zeros((6, self.model.nv))
        d.qpos[self.qpos[arm]] = joints
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        at, axes = self.tcp(d, arm)
        mujoco.mju_mat2Quat(quat, (wanted @ axes.T).ravel())
        mujoco.mju_quat2Vel(turn, quat, 1)
        mujoco.mj_jacSite(m, d, jacobian[:3], jacobian[3:], self.site[arm])
        base, dofs = d.xmat[self.base[arm]].reshape(3, 3).T, self.dofs[arm]
        jacobian = np.vstack([base @ jacobian[:3, dofs], TURN_WEIGHT * base @ jacobian[3:, dofs]])
        return np.concatenate([position - at, TURN_WEIGHT * turn]), jacobian


def _step(jacobian, error, damping):
    return jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping * np.eye(6), error)
