"""Two I2RT YAM arms with LINEAR_4310 grippers on one table, with a camera on each wrist and one above the table.

ARM is one of them alone, bolted to whatever it stands on, with nothing but the camera on its wrist.
"""

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

from .. import PLAIN, Arm, Robot

SIDES = ("left", "right")
MIDDLE, TABLE, FLOOR = -0.305, -0.02, -0.77  # in the left arm's base frame, which is the world's
EGO_HEIGHT = 0.70  # meters from the table up to the ego camera, "top" for the model. The official station has 0.97.
FIELD_OF_VIEW = {"top": 58, "left": 80, "right": 80}  # vertical, degrees. The official model does not give any.
STROKE = 0.04695  # each finger's travel
HOME = (0, 0.96, 0.86, -0.81, 0, 0)  # the hands 18 cm above the table

FINISHES = {  # color, metallic, roughness
    "white": ((0.86, 0.86, 0.85, 1), 0, 0.4),
    "black": ((0.06, 0.06, 0.065, 1), 0.2, 0.5),
    "grey": ((0.35, 0.35, 0.36, 1), 0.6, 0.42),
    "rubber": ((0.05, 0.05, 0.055, 1), 0, 0.8),
    "aluminium": ((0.68, 0.70, 0.72, 1), 1, 0.5),
}
PAINT = {"link2": "white", "link3": "white", "gripper": "grey", "tip_left": "rubber", "tip_right": "rubber"}


def model():
    """The official station model with materials, cameras, gripper motors and fingertips that can touch things."""
    spec = mujoco.MjSpec.from_file(str(Path(__file__).parent / "model/station.xml"))
    _stand(spec.worldbody)
    _raise_ego_camera(spec.body("top_camera"))
    return _finish(spec, SIDES, FIELD_OF_VIEW)


def one_arm():
    """The station's left arm without the rest of it."""
    spec = mujoco.MjSpec.from_file(str(Path(__file__).parent / "model/station.xml"))
    for other in "right_base", "top_camera":
        spec.delete(spec.body(other))
    return _finish(spec, ("left",), ("left",))


def _finish(spec, sides, views):
    for name, (rgba, metallic, roughness) in FINISHES.items():
        spec.add_material(name=name, rgba=rgba, metallic=metallic, roughness=roughness)
    for geom in spec.geoms:
        geom.material, geom.contype, geom.conaffinity = PAINT.get(geom.meshname, geom.material or "black"), 0, 0
        geom.rgba = PLAIN
    for view in views:
        # The model's camera bodies are optical frames, +Z forward. MuJoCo cameras look along -Z.
        spec.body(f"{view}_camera").add_camera(name=view, fovy=FIELD_OF_VIEW[view], quat=[0, 1, 0, 0])
    for side in sides:
        tcp = spec.site(f"tcp_{side}")  # +Z out of the fingertips, -X along the jaw
        tcp.name, tcp.quat, tcp.rgba = f"{side}_tcp", [0.5, 0.5, -0.5, 0.5], [0, 0, 0, 0]
        # Flat pads on the inner faces of the fingertips. Only they touch the table and the objects.
        for tip, x, y in (("left", 0.0241, -0.0470), ("right", -0.0239, 0.0471)):
            pad = {"size": [0.018, 0.0025, 0.0125], "pos": [x, y, -0.0781], "friction": [1.5, 0.02, 0.001]}
            spec.body(f"{side}_tip_{tip}").add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX, rgba=[0, 0, 0, 0], condim=6, mass=0.001, **pad
            )
        for number in (7, 8):  # both fingers move together
            spec.joint(f"{side}_joint{number}").armature = 0.15  # kg, an estimate for the gripper's motor
        joint = mujoco.mjtTrn.mjTRN_JOINT
        motor = spec.add_actuator(name=f"{side}_gripper", target=f"{side}_joint7", trntype=joint)
        motor.set_to_position(kp=1500, kv=60)
        motor.forcelimited, motor.forcerange = True, [-60, 60]  # N, half of it for each finger
    return spec


def _stand(world):
    """What the arms and the ego camera stand on, behind the table."""

    def block(size, pos, material):
        look = {"material": material, "contype": 0, "conaffinity": 0}
        world.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=np.divide(size, 2), pos=pos, **look)

    block([0.34, 1.5, 0.04], [-0.07, MIDDLE, TABLE - 0.0215], "black")
    for side in (-0.68, 0.68):
        block([0.036, 0.036, TABLE - 0.04 - FLOOR], [-0.19, MIDDLE + side, (TABLE - 0.04 + FLOOR) / 2], "black")
    top = TABLE + EGO_HEIGHT + 0.02
    block([0.03, 0.03, top - TABLE], [-0.221, MIDDLE, (top + TABLE) / 2], "aluminium")
    block([0.05, 0.03, 0.02], [-0.201, MIDDLE, top - 0.02], "aluminium")


def _raise_ego_camera(body):
    """Puts it at EGO_HEIGHT. It stays over the same spot and points at the same place on the table."""
    body.pos[2] = TABLE + EGO_HEIGHT
    ahead, right = np.array([0.396, MIDDLE, TABLE]) - body.pos, np.array([0, -1, 0])
    ahead /= np.linalg.norm(ahead)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.column_stack([right, np.cross(ahead, right), ahead]).ravel())
    body.quat = quat


ROBOT = Robot(
    title="I2RT YAM, two arms",
    model=model,
    arms=tuple(
        Arm(
            name=side,
            base=f"{side}_base",
            joints=tuple(f"{side}_joint{number}" for number in range(1, 7)),
            stiffness=(150, 150, 150, 20, 20, 20),  # the first three joints have larger motors
            torque=(28, 28, 28, 10, 10, 10),
            finger=f"{side}_joint7",
            opened=STROKE,
        )
        for side in SIDES
    ),
    views=("top", "left", "right"),
    home={
        f"{side}_joint{number}": position
        for side in SIDES
        for number, position in enumerate((*HOME, STROKE, STROKE), 1)
    },
    desk=(0, MIDDLE, TABLE),
    floor=FLOOR,
)

ARM = replace(
    ROBOT,
    title="I2RT YAM",
    model=one_arm,
    arms=ROBOT.arms[:1],
    views=("left",),
    home={name: position for name, position in ROBOT.home.items() if name.startswith("left")},
    desk=(0, 0, 0),
)
