"""What all tests share: pictures also where MuJoCo cannot draw, as on GitHub's computers with Windows."""

import functools
import io

import pytest
from PIL import Image

from lightmanip.simulation.station import Station
from lightmanip.simulation.team import World


@functools.cache
def can_draw():
    import mujoco  # only after lightmanip.simulation, which makes it draw without a window on Linux

    try:
        with mujoco.Renderer(mujoco.MjModel.from_xml_string("<mujoco/>"), 8, 8) as renderer:
            return bool(renderer.render().size)
    except Exception:  # which one depends on the system's OpenGL
        return False


@functools.cache
def blank():
    buffer = io.BytesIO()
    Image.new("RGB", (640, 480), "gray").save(buffer, "JPEG")
    return buffer.getvalue()


@pytest.fixture(autouse=True)
def pictures(request, monkeypatch):
    """Without OpenGL the model gets gray pictures, and only the tests of the drawing itself are skipped."""
    if can_draw():
        return
    if request.node.get_closest_marker("draws"):
        pytest.skip("MuJoCo has no OpenGL here")
    for robots in (Station, World):
        monkeypatch.setattr(robots, "_photograph", lambda self, cameras, qpos: [blank()] * len(cameras))
