# YAM station model assets

This directory contains the two-arm YAM station that the simulation and the deployment code use. It is
vendored from I2RT Robotics' official [`i2rt`](https://github.com/i2rt-robotics/i2rt) repository at commit:

```text
efd1e43186abfc5a9659d8d50823dbc900198447
```

Included files:

- `station.xml`: `i2rt/robot_models/station/yam_station_linear_4310_d405/yam_station_linear_4310_d405.xml`.
  Only the mesh paths were changed, to point at `meshes/`. The other files that its header comment names are in the
  upstream repository.
- `meshes/*.stl`: only the mesh files referenced by that definition, unchanged.
- `LICENSE`: the upstream MIT license.

[The description](../__init__.py) adds materials, cameras, gripper motors and flat finger pads when it loads the model.
