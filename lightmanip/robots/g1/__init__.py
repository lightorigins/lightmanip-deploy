"""A Unitree G1 with 29 joints and Dex1-1 grippers.

A learned controller moves the whole body: it bends, kneels and walks to bring the hands to their targets.
"""

import math

import mujoco

from .. import PLAIN, Arm, Robot
from .controller import Controller
from .hands import BODY, MODEL, TOOL

SIDES = ("left", "right")
TABLE = 0.68  # meters above the floor, on which the world's origin is
PELVIS = 0.7574  # its height when the feet stand on the floor
CLOSED, OPEN = -0.02, 0.0245  # finger joints, meters
FINGER_SPEED = 0.065  # m/s
LEG, ARM = (88, 139, 88, 139, 50, 50), (25, 25, 25, 25, 25, 5, 5)
TORQUE = (*LEG, *LEG, 88, 50, 50, *ARM, *ARM)  # N m

FINISHES = {  # color, metallic, roughness
    "dark": ((0.09, 0.09, 0.10, 1), 0.3, 0.45),
    "silver": ((0.72, 0.73, 0.75, 1), 0.5, 0.38),
}
SHOWN, HIDDEN = 1, 3  # groups of shapes


def model():
    """Unitree's G1 with two grippers, cameras and motors."""
    spec = mujoco.MjSpec.from_file(str(MODEL / "unitree/g1_29dof_rev_1_0.xml"))
    spec.option.noslip_iterations = 2
    _clear(spec)
    for name, (rgba, metallic, roughness) in FINISHES.items():
        spec.add_material(name=name, rgba=rgba, metallic=metallic, roughness=roughness)
    spec.body("pelvis").pos = [0, 0, PELVIS]
    # The place of the RealSense camera in Unitree's model.
    spec.body("torso_link").add_camera(
        name="top", pos=[0.0576, 0.0175, 0.4299], fovy=42, xyaxes=[0, -1, 0, 0.7384, 0, 0.6743]
    )
    for hand, side in enumerate(SIDES):
        _gripper(spec, hand, side)
    for geom in spec.geoms:
        if geom.type == mujoco.mjtGeom.mjGEOM_MESH:
            touches = geom.contype or geom.conaffinity  # Unitree has each mesh twice: to look at, and to touch things
            geom.group = HIDDEN if touches else SHOWN
            geom.material, geom.rgba = "dark" if geom.rgba[0] < 0.5 else "silver", PLAIN
    _motors(spec)
    return spec


def _clear(spec):
    """Removes the scene around Unitree's robot, its rubber hands and its motors."""
    for item in [*spec.lights, *spec.textures, *spec.materials, *spec.actuators, spec.geom("floor")]:
        spec.delete(item)
    for side in SIDES:
        for geom in list(spec.body(f"{side}_wrist_yaw_link").geoms):
            if geom.meshname == f"{side}_rubber_hand":
                spec.delete(geom)
        spec.delete(spec.mesh(f"{side}_rubber_hand"))


def _gripper(spec, hand, side):
    wrist = spec.body(f"{side}_wrist_yaw_link")
    wrist.mass, wrist.ipos, wrist.iquat = 0.0885, [0.022, 0.0005, 0.0005], [1, 0, 0, 0]  # without the rubber hand
    wrist.inertia = [4.93e-5, 5.97e-5, 3.93e-5]
    dex1 = mujoco.MjSpec.from_file(str(MODEL / "unitree/dex1.xml"))
    base = wrist.add_frame(pos=[0.0415, 0, 0]).attach_body(dex1.body("base"), f"{side}_", "")
    base.add_camera(name=side, pos=[0.042, 0, 0.07], fovy=80, xyaxes=[0, -1, 0, 0.423, 0, 0.906])
    wrist.add_site(name=f"{side}_tcp", pos=BODY["palm_in_wrist"][hand] + TOOL[hand, :3, 3], rgba=[0, 0, 0, 0])
    # Flat pads on the inner faces of the fingers. Only they grip.
    for finger, y in (1, -0.0249), (2, 0.0249):
        name = f"{side}_finger_{finger}"
        pad = {"size": [0.03, 0.002, 0.012], "pos": [0.1117, y, 0], "friction": [1.2, 0.03, 0.001]}
        spec.body(name).add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, rgba=[0, 0, 0, 0], condim=6, mass=0.001, **pad)
        spec.joint(name).armature = 0.1
    joint = {"name1": f"{side}_finger_2", "name2": f"{side}_finger_1", "objtype": mujoco.mjtObj.mjOBJ_JOINT}
    spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, data=[0, 1, *[0] * 9], **joint)  # one motor moves both


def _motors(spec):
    for name, kp, kd, limit in zip(BODY["joints"], BODY["kp"], BODY["kd"], TORQUE, strict=True):
        joint = spec.joint(name)
        joint.armature = kp / (20 * math.pi) ** 2  # the inertia of the motor
        joint.damping, joint.frictionloss = [0.1, 0, 0], 0.05
        _motor(spec, name, name, kp, kd, limit)
    for side in SIDES:
        _motor(spec, f"{side}_gripper", f"{side}_finger_1", 2000, 100, 40)


def _motor(spec, name, joint, kp, kd, limit):
    motor = spec.add_actuator(name=name, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
    motor.set_to_position(kp=kp, kv=kd)
    motor.forcelimited, motor.forcerange = True, [-limit, limit]


ROBOT = Robot(
    title="Unitree G1, whole body",
    model=model,
    arms=tuple(
        Arm(name=side, base="world", finger=f"{side}_finger_1", opened=OPEN, closed=CLOSED, speed=FINGER_SPEED)
        for side in SIDES
    ),
    views=("top", "left", "right"),
    home={
        **dict(zip(BODY["joints"], BODY["stand"], strict=True)),
        **{f"{side}_finger_{finger}": OPEN for side in SIDES for finger in (1, 2)},
    },
    desk=(0.2, 0, TABLE),
    floor=0,
    eye=(2.0, -1.3, 1.1),
    focus=(0.1, 0, 0.1),
    controller=Controller,
)
