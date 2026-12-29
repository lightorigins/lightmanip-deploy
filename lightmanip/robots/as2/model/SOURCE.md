# Models of the AS2 with a PiPER arm

- `as2_policy.onnx`: Light Origins' own whole-body controller. It takes the path of the hand and gives the targets of
  the 12 leg joints and the 6 arm joints 50 times a second.
  - License: [Apache License 2.0](../../../../LICENSE), Copyright 2026 Light Origins
- `as2_piper.xml`: the robot in the simulation, with its motors, its gripper and the wrist camera.
- `as2.json`: the gains and the stand pose that belong to the controller, and the joints and feet of the robot for the
  program on the real one. A test compares them with `as2_piper.xml`.
- `meshes/`: what the robot looks like. They touch nothing.
  - `base_link` and the legs are Unitree's AS2, as published in
    [`unitree_ros`](https://github.com/unitreerobotics/unitree_ros/tree/1e525698eb90a9dd8703b90a4203fa02d3d82efc/robots/as2_description) at commit
    `1e525698eb90a9dd8703b90a4203fa02d3d82efc`. They are reduced to 15% of the triangles. Outlines differ by less than 6 mm.
  - `piper_*`, `flange`, `gripper_base` and `finger` are AgileX's PiPER arm and its gripper, from
    [`agx_arm_urdf`](https://github.com/agilexrobotics/agx_arm_urdf) at commit
    `680fa925cd00db7e2628563d2edc5540963045de`. The arm's links are reduced, the other three are unchanged.
- `LICENSE.unitree`: Unitree's BSD 3-Clause license for the meshes of the AS2.
- `LICENSE.agilex`: AgileX's MIT license for those of the arm and the gripper.

The wrist camera sits where the one of the YAM does, seen from the fingertips. Its place on a real dog was not measured.

The `.onnx` file is in Git LFS. If it is only a few lines of text, run `git lfs install && git lfs pull`.
