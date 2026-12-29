"""One real YAM arm with a LINEAR_4310 gripper, driven through the official i2rt SDK.

The SDK has a control thread for each arm. It adds the torque that holds the arm's own weight, and repeats the last
command. The motors close the loop themselves, with the SDK's gains.
"""

import fcntl
from pathlib import Path

import numpy as np
from i2rt.robots.get_robot import get_yam_robot
from i2rt.robots.motor_chain_robot import JointCommands

LOCKS = Path("/run/lock")


def claim(channel):
    """Lets one program at a time drive an arm. SocketCAN allows two, and the arm then jerks between their targets."""
    file = (LOCKS / f"robot-arm-{channel}.lock").open("a")
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        file.close()
        raise RuntimeError(f"Another program is using {channel}") from None
    return file


class Arm:
    """Connecting runs the gripper to both ends to find its travel. Meanwhile the arm sags a few degrees."""

    def __init__(self, name, channel):
        self.name, self.lock = name, claim(channel)
        try:
            self.robot = get_yam_robot(channel, zero_gravity_mode=False)  # holds the pose that it finds
        except BaseException:
            self.lock.close()
            raise
        info = self.robot.get_robot_info()
        self.kp, self.kd, self.weight = info["kp"], info["kd"], info["gravity_comp_factor"]

    def alive(self):
        return self.robot.motor_chain.running and self.robot._server_thread.is_alive()

    def measure(self):
        """Six joint angles and the opening of the gripper, from 0 for closed to 1 for open."""
        position = np.array(self.robot.get_joint_pos(), float)
        if not self.alive() or not np.isfinite(position).all():
            raise RuntimeError(f"The {self.name} arm has lost its motors. It has no brakes: support it.")
        return position

    def command(self, position, velocity, share=1):
        """Seven positions as measure gives them, and the six joints' velocities.

        share fades the stiffness and the support of the arm's weight. Below 1 the arm sinks, slowed by its damping.
        """
        command = JointCommands(
            pos=self.robot.remapper.to_robot_joint_pos_space(position),
            vel=np.append(velocity, 0),
            torques=np.zeros(7),
            kp=share * self.kp,
            kd=self.kd,
        )
        # The SDK's own command_joint_state drops all gains for a moment.
        with self.robot._command_lock:
            self.robot._commands = command
            self.robot.gravity_comp_factor = share * self.weight

    def close(self):
        self.robot.close()  # if this fails, the lock stays until the program ends
        self.lock.close()
