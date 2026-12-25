# Models of the G1

- `g1_whole_body.onnx`: Light Origins' own whole-body controller. It takes the path of both palms and gives the targets
  of the 29 joints 50 times a second. The simulation and the real robot use it.
  - License: [Apache License 2.0](../../../../LICENSE), Copyright 2026 Light Origins
- `g1.json`: the gains, the stand pose and the dimensions that belong to it.
- `unitree/`: Unitree's model of the body and the grippers, see [its SOURCE.md](unitree/SOURCE.md).
- `walking.onnx`: Unitree's velocity policy for the 29-DoF G1, unchanged. Only the real robot walks with it. Its gains,
  stand pose and action scale are in the metadata of the file. It is from
  [`unitree_rl_mjlab`](https://github.com/unitreerobotics/unitree_rl_mjlab) at commit:

  ```text
  867434c6092953e26945fb099616b15be455941a
  ```

  - Path: `deploy/robots/g1/config/policy/velocity/v0/exported/policy.onnx`
  - SHA-256: `2a66ca6336eadb3c0b34b557763f3e06d01ff8fcf6260dd4cedbd69d6093fc28`
  - License: [Apache License 2.0](../../../../LICENSE), Copyright 2024 The Isaac Lab Project Developers

The `.onnx` files are in Git LFS. If one of them is only a few lines of text, run `git lfs install && git lfs pull`.
