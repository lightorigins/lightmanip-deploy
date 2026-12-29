"""A Unitree AS2 quadruped that carries an AgileX PiPER arm with its gripper, and a camera on the wrist.

A learned controller moves the whole body: the dog walks, crouches and leans to bring the hand to its targets.
"""

from pathlib import Path

import mujoco

from .. import Arm, Robot
from .controller import Controller

TABLE = 0.30  # meters above the floor
OPEN = 0.05  # each finger's travel
LEG = {"hip": 0, "thigh": 0.8, "calf": -1.55}


def model():
    return mujoco.MjSpec.from_file(str(Path(__file__).parent / "model/as2_piper.xml"))


ROBOT = Robot(
    title="Unitree AS2 with a PiPER arm",
    model=model,
    arms=(Arm(name="single", base="world", finger="finger_1", opened=OPEN),),
    views=("left",),
    home={
        **{f"{leg}_{part}_joint": angle for leg in ("FL", "FR", "RL", "RR") for part, angle in LEG.items()},
        "piper_joint2": 1.0472,
        "piper_joint3": -1.0472,
        "piper_joint5": 0.7854,
        "finger_1": OPEN,
        "finger_2": OPEN,
    },
    desk=(0.25, 0, TABLE),
    floor=0,
    eye=(1.8, -1.3, 1.0),
    focus=(0.1, 0, 0.1),
    controller=Controller,
)
