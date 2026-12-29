"""Serves a page, streams a simulation to it, and keeps the API key. The studio and the relay are such sites."""

import argparse
import asyncio
import json
import os
import socket
import sys
import time
import webbrowser
from contextlib import asynccontextmanager
from http.client import HTTPException
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web

from .. import client
from .play import explain

WEB = Path(__file__).parent / "web"
FRAME, SHOOT = 0, 1  # what a binary message to the page is
FRAME_RATE = 60
KEY = "LIGHT_API_KEY"  # where the client looks for it
LINGER = 10  # seconds that a simulation waits for somebody to come back, for example when a page is loaded again


class Site:
    """The pages that look at a simulation. A site has its page's file, and says what follows here."""

    page = "studio.html"
    layout = (("top", "left", "right"), ("left", "right"))  # cameras and arms, to try a key with

    def __init__(self):
        self.pages, self.loop, self.meshes = [], None, b""

    def scene(self):
        """The first message to a page: everything that it needs to draw the simulation."""
        raise NotImplementedError

    def frame(self):
        """The simulation's time and what moves: the TCPs, and position and quaternion of every body."""
        raise NotImplementedError

    async def enter(self, wishes):
        """A page is about to look. wishes: what its address asks for."""

    async def command(self, order):
        """What a page asks for. order["do"] says what."""
        raise NotImplementedError

    def received(self, data):
        """A page's binary message."""

    def left(self):
        """Nobody is watching any more."""

    def close(self):
        """The server ends."""

    def quit(self):
        """Ends the server, from any thread."""

        def end():
            raise web.GracefulExit

        self.loop.call_soon_threadsafe(end)

    # The key. It stays in this process: no page gets it back, and it is not written to any file.

    async def use_key(self, key):
        key = str(key).strip()
        if not (key and key.isascii() and key.isprintable() and " " not in key):
            self.tell({"type": "key", "set": KEY in os.environ, "problem": "This is not a key."})
            return
        before = os.environ.get(KEY)
        os.environ[KEY] = key
        problem = await asyncio.to_thread(self.try_key)
        if problem and before is None:
            del os.environ[KEY]
        elif problem:
            os.environ[KEY] = before
        self.tell({"type": "key", "set": KEY in os.environ, "problem": problem})

    def try_key(self):
        """Asks the API for its configuration, which is no inference request."""
        try:
            client.Session(*self.layout).close()
        except (OSError, HTTPException, RuntimeError, ValueError, SystemExit) as problem:
            text = explain(problem)
            return text[0].upper() + text[1:]

    # The pages. All of this runs in the event loop, tell_soon from any thread.

    def tell_soon(self, message):
        self.loop.call_soon_threadsafe(self.tell, message)

    def tell(self, message):
        text = json.dumps(message)
        for page in self.pages:
            asyncio.ensure_future(self.send(page.send_str(text)))

    def note(self, text):
        self.tell({"type": "note", "text": text})

    @staticmethod
    async def send(sending):
        try:
            await sending
        except ConnectionError:
            pass  # the page has just been closed

    @staticmethod
    def pack(kind, number, frame):
        return np.concatenate([[kind, number], frame]).astype("<f4").tobytes()

    async def stream(self):
        sending = {}
        while True:
            # asyncio's own sleep only has steps of 16 ms on Windows, a thread's is precise everywhere.
            await asyncio.to_thread(time.sleep, 1 / FRAME_RATE)
            message = self.pack(FRAME, *self.frame())
            sending = {page: task for page, task in sending.items() if not task.done()}
            for page in self.pages:
                if page not in sending:  # a page that falls behind misses frames, it does not get them late
                    sending[page] = asyncio.create_task(self.send(page.send_bytes(message)))

    async def socket(self, request):
        # Another site's page must not be able to start runs with your key.
        if request.headers.get("Origin", "").split("://")[-1] != request.host:
            raise web.HTTPForbidden
        page = web.WebSocketResponse(max_msg_size=2**24, heartbeat=20)
        await page.prepare(request)
        await self.enter(request.query)
        await page.send_str(json.dumps(self.scene()))
        self.pages.append(page)
        try:
            async for message in page:
                if message.type == WSMsgType.BINARY:
                    self.received(message.data)
                elif message.type == WSMsgType.TEXT:
                    try:
                        await self.command(json.loads(message.data))
                    except (KeyError, TypeError, ValueError) as problem:
                        self.note(f"Invalid order: {problem!r}")
        finally:
            self.pages.remove(page)
            if not self.pages:
                self.left()
        return page

    async def shapes(self, request):
        return web.Response(body=self.meshes, content_type="application/octet-stream")

    async def first(self, request):
        return web.FileResponse(WEB / self.page)

    async def farewell(self, app):
        for page in list(self.pages):  # or the server waits for them
            await page.close()

    async def life(self, app):
        self.loop = asyncio.get_running_loop()
        stream = asyncio.create_task(self.stream())
        stream.add_done_callback(lambda task: task.cancelled() or task.result())  # an error must not go unseen
        yield
        stream.cancel()
        await asyncio.to_thread(self.close)


class Visited:
    """A site that is only there while somebody looks at it, so it takes no time from the one that you go to next."""

    def __init__(self, kind, *given):
        self.kind, self.given, self.site, self.stay = kind, given, None, None
        self.guests, self.since, self.door = 0, 0, asyncio.Lock()

    async def socket(self, request):
        self.guests += 1
        try:
            async with self.door:
                if not self.site:
                    site = await asyncio.to_thread(self.kind, *self.given)
                    self.stay = asynccontextmanager(site.life)(request.app)
                    await self.stay.__aenter__()
                    self.site = site
            return await self.site.socket(request)
        finally:
            self.guests, self.since = self.guests - 1, time.monotonic()

    async def shapes(self, request):
        return await self.site.shapes(request)

    async def first(self, request):
        return web.FileResponse(WEB / self.kind.page)

    async def farewell(self, app):
        if self.site:
            await self.site.farewell(app)

    async def life(self, app):
        keeper = asyncio.create_task(self.keep())
        yield
        keeper.cancel()
        await self.leave()

    async def keep(self):
        while True:
            await asyncio.sleep(min(1, LINGER))
            async with self.door:
                if not self.guests and time.monotonic() - self.since > LINGER:
                    await self.leave()

    async def leave(self):
        if self.site:
            self.site = None
            await self.stay.__aexit__(None, None, None)


@web.middleware
async def local_only(request, handler):
    if request.host.split(":")[0] not in ("127.0.0.1", "localhost"):
        raise web.HTTPForbidden  # a foreign name that points to this machine
    response = await handler(request)
    if not response.prepared:
        response.headers["Cache-Control"] = "no-cache"
    return response


def application(site, **more):
    """A site at /, and more of them at the paths with their names."""
    app = web.Application(middlewares=[local_only])
    app.cleanup_ctx.append(site.life)
    app.on_shutdown.append(site.farewell)
    app.router.add_get("/", site.first)
    app.router.add_get("/socket", site.socket)
    app.router.add_get("/meshes.bin", site.shapes)
    for name, other in more.items():
        app.add_subapp(f"/{name}/", application(other))
    app.router.add_static("/", WEB)
    return app


def options(name, about, port=8000):
    """The options that every site has. A site adds its own, and gives them to serve."""
    formatter = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(prog=f"lightmanip {name}", description=about, formatter_class=formatter)
    parser.add_argument("--port", type=int, default=port, help=f"of the page (default: {port or 'a free one'})")
    parser.add_argument("--no-open", dest="open", action="store_false", help="only print the page's address")
    return parser


def serve(site, args, place="", **more):
    """Runs the server until Ctrl+C. The browser opens it at the place, see application for the rest."""
    if not os.environ.get(KEY):
        os.environ.pop(KEY, None)
    try:
        door = socket.create_server(("127.0.0.1", args.port))
    except OSError as problem:
        raise SystemExit(f"Port {args.port} is taken, choose another one with --port ({problem})") from None
    address = f"http://127.0.0.1:{door.getsockname()[1]}{place}"
    print(f"Open {address}", flush=True)
    # Without a display, Linux would open a browser for text in this terminal.
    if args.open and (not sys.platform.startswith("linux") or {"DISPLAY", "WAYLAND_DISPLAY"} & set(os.environ)):
        webbrowser.open(address)  # it can knock already, and the server answers a moment later
    web.run_app(application(site, **more), sock=door, print=None)
