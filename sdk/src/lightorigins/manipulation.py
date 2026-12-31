"""A client for the LightManip-0 Manipulation API. Needs only the standard library."""

import base64
import json
import math
import os
import random
import time
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from urllib.parse import urlsplit

MODEL = "LightManip-0"
API = "https://api.lightorigins.cn"  # for mainland China. Elsewhere set LIGHT_API_BASE to https://api.lightorigins.com
PAUSES = (0.5, 1)  # seconds before each new try when the service is busy, and up to twice as long


def address():
    """The API's address, in its parts."""
    return urlsplit(os.environ.get("LIGHT_API_BASE") or API)


class Busy(RuntimeError):
    """The service did not take the request (HTTP 429), so it can be sent again."""


def again(act):
    """Does something once more that the service was too busy for."""
    for tries, pause in enumerate(PAUSES, 1):
        time.sleep(random.uniform(pause, 2 * pause))
        try:
            return act()
        except Busy:
            if tries == len(PAUSES):
                raise


class Client:
    """Configure the endpoint and API key once for multiple independent sessions."""

    def __init__(self, *, api_key=None, base_url=None):
        self._api_key = api_key
        self._base_url = base_url

    def manipulation(self, *, views, arm_order):
        return Session(views, arm_order, api_key=self._api_key, base_url=self._base_url)


class Session:
    """One robot's session. Send the next step only after the previous reply.

    The robot's cameras and arms choose the layout. GET /v1/manipulation/config lists all of them.
    """

    def __init__(self, views, arm_order, *, api_key=None, base_url=None):
        self._api_key = api_key
        base = address() if base_url is None else urlsplit(base_url)
        if not base.hostname or base.username is not None or base.path not in ("", "/") or base.query or base.fragment:
            raise ValueError("Expected an API origin without credentials, path, query or fragment")
        if base.scheme == "https":
            self.http = HTTPSConnection(base.hostname, base.port, timeout=20)
        elif base.scheme == "http" and base.hostname == "127.0.0.1":
            self.http = HTTPConnection(base.hostname, base.port, timeout=20)
        else:
            raise ValueError("Use HTTPS for the API endpoint")
        self.request_id = None
        self.id = None
        self.instruction = None
        self.next_step = 0

        def configuration():
            return self.call("GET", "/v1/manipulation/config")

        try:
            try:
                layouts = configuration()["layouts"]
            except Busy:
                layouts = again(configuration)["layouts"]
        except Exception:
            self.http.close()
            raise
        wanted = set(views), list(arm_order), "tcp"
        fits = [item for item in layouts if (set(item["views"]), item["arm_order"], item["pose_frame"]) == wanted]
        self.config = fits[0] if fits else None
        if self.config is None:
            self.http.close()
            raise RuntimeError(f"No TCP layout for the cameras {sorted(views)} and the arms {list(arm_order)}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc is None:
            self.close()
        else:
            try:
                self.close()
            except Exception as cleanup_error:
                if hasattr(exc, "add_note"):
                    exc.add_note(f"Session cleanup failed: {cleanup_error}")

    def tell(self, *text):
        """Override to report request status."""

    def call(self, method, path, body=None, headers=None):
        key = self._api_key or os.environ.get("LIGHT_API_KEY")
        if not key:
            raise ValueError("Provide api_key or set LIGHT_API_KEY")
        headers = {**(headers or {}), "Authorization": f"Bearer {key}"}
        if body is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(body)
        try:
            self.http.request(method, path, body, headers)
            response = self.http.getresponse()
            raw = response.read()
        except (OSError, HTTPException):
            self.http.close()  # the next request opens a new connection
            raise
        self.request_id = response.getheader("X-Request-Id", "-")
        status = f"HTTP {response.status} X-Request-Id: {self.request_id}"
        self.tell(method, status)
        if method == "DELETE" and response.status == 204:
            return
        if response.status != 200:
            reason = raw.decode(errors="replace").strip()[:300]
            raise (Busy if response.status == 429 else RuntimeError)(f"{status} {reason}")
        if method == "POST" and self.id is None:
            self.id = response.getheader("X-Session-ID")
            if not self.id:
                raise RuntimeError(f"Missing X-Session-ID ({status})")
        try:
            return json.loads(raw)
        except (ValueError, UnicodeError) as problem:
            raise RuntimeError(f"Invalid JSON ({status})") from problem

    def step(self, instruction, images, state):
        if len(state) != self.config["state_dim"] or len(images) != len(self.config["views"]):
            raise ValueError("Observation does not match the selected layout")
        moving = instruction == self.instruction  # the arms are still running the previous chunk
        body = {
            "model": MODEL,
            "instruction": instruction,
            "step": self.next_step,
            "image_lead": self.config["image_lead"] if moving else 0,
            "pose_frame": "tcp",
            "state": state,
            "images": [base64.b64encode(image).decode() for image in images],
        }
        if not self.next_step:
            body["layout_id"] = self.config["layout_id"]
        reply = self.call("POST", "/v1/inference", body, {"X-Session-ID": self.id or "NEW_SESSION"})
        if not self.valid_reply(reply, body):
            raise RuntimeError(f"Invalid step {self.next_step} response. X-Request-Id: {self.request_id}")
        self.tell("step", reply["step"], "stop:", reply["stop"])
        self.next_step += 1
        self.instruction = instruction
        return reply

    def valid_reply(self, reply, body):
        if not isinstance(reply, dict):
            return False
        rows, moving = reply.get("relative_actions"), reply.get("moving")
        return (
            all(reply.get(key) == body[key] for key in ("step", "pose_frame", "image_lead"))
            and reply.get("fps") == self.config["fps"]
            and isinstance(reply.get("stop"), bool)
            and isinstance(moving, list)
            and len(moving) == len(self.config["arm_order"])
            and all(isinstance(flag, bool) for flag in moving)
            and isinstance(rows, list)
            and len(rows) == self.config["chunk_size"]
            and all(isinstance(row, list) and len(row) == self.config["action_dim"] for row in rows)
            and all(type(x) in (int, float) and math.isfinite(x) for row in rows for x in row)
        )

    def close(self):
        try:
            if self.id:
                self.call("DELETE", f"/v1/manipulation/sessions/{self.id}")
        finally:
            self.http.close()
