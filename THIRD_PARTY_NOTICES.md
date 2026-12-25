# Third-party notices

## I2RT Robotics YAM station model

Copyright (c) I2RT Robotics

The [YAM description](lightmanip/robots/yam/) includes the station XML and its
referenced STL meshes from [I2RT Robotics' i2rt repository](https://github.com/i2rt-robotics/i2rt/tree/efd1e43186abfc5a9659d8d50823dbc900198447).
These assets retain the [upstream MIT license](lightmanip/robots/yam/model/LICENSE).

Only the mesh paths in the XML were changed. The meshes are unmodified.
See [SOURCE.md](lightmanip/robots/yam/model/SOURCE.md) for the upstream file
paths and additions made at runtime.

## Unitree G1 model

Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics")

The [G1 description](lightmanip/robots/g1/) includes the G1 body model, the Dex1-1 gripper and their
referenced STL meshes from [Unitree's unitree_ros repository](https://github.com/unitreerobotics/unitree_ros/tree/725b59b6de39a26c425632120c89f23c49a36f1e).
These assets retain the [upstream BSD 3-Clause license](lightmanip/robots/g1/model/unitree/LICENSE).

The meshes are unmodified. The gripper was converted from URDF to MJCF.
See [SOURCE.md](lightmanip/robots/g1/model/unitree/SOURCE.md) for the upstream file
paths and additions made at runtime.

## Unitree walking model

Copyright 2024 The Isaac Lab Project Developers

The [models of the G1](lightmanip/robots/g1/model/) include the velocity policy from
[Unitree's unitree_rl_mjlab repository](https://github.com/unitreerobotics/unitree_rl_mjlab/tree/867434c6092953e26945fb099616b15be455941a),
licensed under the [Apache License 2.0](LICENSE). The model is unmodified.
See [SOURCE.md](lightmanip/robots/g1/model/SOURCE.md) for the upstream file path.

## Unitree SDK example

Copyright (c) 2016-2023 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics")

The motor commands and their checksum in main.cpp of the [G1](lightmanip/robots/g1/onboard/src/main.cpp) and of the
[AS2](lightmanip/robots/as2/onboard/src/main.cpp) follow the G1 low-level example of
[Unitree's unitree_sdk2 repository](https://github.com/unitreerobotics/unitree_sdk2), licensed under the
[BSD 3-Clause license](lightmanip/robots/g1/onboard/LICENSE.unitree_sdk2).

## Unitree AS2 model

Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics")

The [AS2 description](lightmanip/robots/as2/) includes the meshes of the AS2 from
[Unitree's unitree_ros repository](https://github.com/unitreerobotics/unitree_ros/tree/1e525698eb90a9dd8703b90a4203fa02d3d82efc/robots/as2_description).
These assets retain the [upstream BSD 3-Clause license](lightmanip/robots/as2/model/LICENSE.unitree).

The meshes were reduced to fewer triangles.
See [SOURCE.md](lightmanip/robots/as2/model/SOURCE.md) for the details.

## AgileX PiPER model

Copyright (c) 2026 aalicecc

The [AS2 description](lightmanip/robots/as2/) also includes meshes of the PiPER arm and its gripper from
[AgileX's agx_arm_urdf repository](https://github.com/agilexrobotics/agx_arm_urdf/tree/680fa925cd00db7e2628563d2edc5540963045de).
These assets retain the [upstream MIT license](lightmanip/robots/as2/model/LICENSE.agilex).

The meshes of the arm were reduced to fewer triangles, those of the gripper are unmodified.
See [SOURCE.md](lightmanip/robots/as2/model/SOURCE.md) for the details.

## three.js

Copyright (c) 2010-2026 three.js authors

The [browser studio](lightmanip/simulation/web/) includes unmodified files of
[three.js](https://github.com/mrdoob/three.js) 0.188.0 in `vendor/three`.
They retain the [upstream MIT license](lightmanip/simulation/web/vendor/three/LICENSE).

The tone curve in [optics.js](lightmanip/simulation/web/optics.js) is adapted from three.js, under the same license.

## Poly Haven texture

The pictures of the studio's table in [oak](lightmanip/simulation/web/oak/) are made from
[Silver Oak Veneer 01](https://polyhaven.com/a/silver_oak_veneer_01), which Poly Haven has released under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The color was evened out, and all of them were resized
and compressed again.
