# Unitree G1 model assets

Vendored from Unitree's official [`unitree_ros`](https://github.com/unitreerobotics/unitree_ros) repository at commit:

```text
725b59b6de39a26c425632120c89f23c49a36f1e
```

Included files:

- `g1_29dof_rev_1_0.xml`: `robots/g1_description/g1_29dof_rev_1_0.xml`, unchanged. We remove its rubber
  hands, so `left_rubber_hand.STL` and `right_rubber_hand.STL` are not included.
- `dex1.xml`: the Dex1-1 gripper of `robots/g1_description/g1_29dof_mode_15_with_dex1_1.urdf`, converted to MJCF.
  Its meshes are for display only.
- `meshes/*.STL`: only the mesh files referenced by these two files, unchanged.
- `LICENSE`: the upstream BSD 3-Clause license.

[The description](../../__init__.py) adds materials, cameras, motors and flat finger pads when it loads the model.
