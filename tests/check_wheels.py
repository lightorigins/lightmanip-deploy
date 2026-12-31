"""Check release files against the source checkout after building both wheels."""

import hashlib
import subprocess
import tomllib
from pathlib import Path
from zipfile import ZipFile

version = tomllib.loads(Path("sdk/pyproject.toml").read_text())["project"]["version"]
with ZipFile(f"dist/lightorigins-{version}-py3-none-any.whl") as sdk:
    metadata = sdk.read(f"lightorigins-{version}.dist-info/METADATA")
    assert b"\nRequires-Dist:" not in metadata
    assert all(name.startswith(("lightorigins/", "lightorigins-")) for name in sdk.namelist())

with ZipFile(f"dist/lightmanip_deploy-{version}-py3-none-any.whl") as deploy:
    assets = subprocess.check_output(["git", "lfs", "ls-files", "-l"], text=True).splitlines()
    assert assets
    for line in assets:
        digest, _, path = line.split(maxsplit=2)
        assert hashlib.sha256(deploy.read(path)).hexdigest() == digest, path
    assert any(name.startswith("lightmanip/simulation/web/") for name in deploy.namelist())
    assert any(name.endswith("/THIRD_PARTY_NOTICES.md") for name in deploy.namelist())
