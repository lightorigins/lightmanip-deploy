"""Any robot in MuJoCo, drawn in the browser."""

import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")  # MuJoCo then draws without a window, in any thread
