# LightManip-Deploy

Simulation and robot integration examples for the LightManip-0 API. Requires Python 3.13.
The wheel includes the web interface, robot models and ONNX controllers.

Download both matching wheels into an empty directory. In a Python 3.13 environment on Linux or macOS, run

```bash
python -m pip install ./lightorigins-*.whl ./lightmanip_deploy-*.whl
# or, in a uv environment
uv pip install ./lightorigins-*.whl ./lightmanip_deploy-*.whl
lightmanip --help
```

For the standalone API client, install [lightorigins](https://pypi.org/project/lightorigins/).
See the [repository](https://github.com/lightorigins/lightmanip-deploy) for API keys,
simulation, hardware-specific setup and safety requirements. Read the robot guide before
connecting hardware. For YAM use the source checkout and the pinned i2rt revision in the guide.

## Maintainers

Keep both project versions and the root SDK requirement in sync. Run `uv lock` after changing them.
From a clean checkout with Git LFS, run

```sh
git lfs pull
git lfs fsck
uv build --out-dir dist sdk
uv build --wheel --out-dir dist .
uvx twine check --strict dist/*
python3.13 tests/check_wheels.py
```

Pull requests build and test the distributions. Verify the extracted artifact with `shasum -a 256 -c SHA256SUMS`.
Configure PyPI Trusted Publishing for project `lightorigins`, owner `lightorigins`, repository
`lightmanip-deploy`, workflow `distributions.yml`, environment `pypi`. Restrict that environment to main
and require reviewer approval.

After merge and release approval, run **Distributions** on main with **Publish** checked.
The job publishes the SDK wheel and source archive to PyPI and creates a GitHub Release with
both wheels, the SDK source archive and checksums. A merge alone never publishes.
If GitHub fails after PyPI succeeds, recover using the saved artifact and the same commit.
Do not rebuild or upload a different file under an existing version.
