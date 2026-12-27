#!/usr/bin/env python
"""WebSocket landmark receiver plus the web pages that produce them (aiohttp).

    GET /            web/index.html: the browser producer (MediaPipe runs in the browser)
    GET /xr          web/xr.html: the Quest headset producer (WebXR hand tracking, see xr.py)
    GET /web/...     their scripts
    WS  /ws          landmark producer -> server (see wire.py), server -> status
    GET /state       status and counters as JSON, for a second terminal or a phone

With a certificate the same pages and socket are served over HTTPS (wss://), which a headset needs
for WebXR. One producer at a time: a newly connected producer replaces the previous one. The server
only keeps the latest frame; what to do with it is decided by the control loop (see teleop.py).
"""

import asyncio
import json
import logging
import math
import ssl
import threading
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

from aiohttp import web

from wire import HandSample, parse_frame, parse_pose_frame
from xr import XrConverter

logger = logging.getLogger(__name__)


class LandmarkServer:
    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8790,
        web_dir: Path | None = None,
        status_hz: float = 10.0,
        xr: XrConverter | None = None,
        tls_cert: str | None = None,
        tls_key: str | None = None,
    ):
        if tls_cert is None and tls_key is not None:
            raise ValueError("a TLS key without a certificate")
        self.host = host
        self.port = port
        self.web_dir = Path(web_dir) if web_dir else None
        self.status_hz = status_hz
        self.port_actual: int | None = None
        self.xr = xr  # turns "xr" messages (Quest) into landmarks; None refuses them
        self.tls_cert = tls_cert
        self.tls_key = tls_key

        self._lock = threading.Lock()
        self._sample: HandSample | None = None
        self._engage = False
        self._t_recv: float | None = None
        self._t_sent: float = 0.0  # producer clock of the latest frame, to drop out-of-order frames
        self._source: str | None = None
        self._estop = False
        self._status: dict = {"state": "disarmed"}
        self._counters = {"frames": 0, "malformed": 0, "out_of_order": 0, "replaced": 0, "estop": 0}
        self._stamps: deque[float] = deque()
        self._producer: str | None = None

        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._runner: web.AppRunner | None = None
        self._ws: web.WebSocketResponse | None = None
        self._ws_lock: asyncio.Lock | None = None
        self._clients = 0

    # ------------------------------------------------------------------ control-loop side

    def start(self) -> None:
        """Serve in a background thread. Raises if the port cannot be opened."""
        if self._thread is not None:
            return
        self._ready = threading.Event()
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, name="landmark-server", daemon=True)
        self._thread.start()
        if not self._ready.wait(10):
            raise RuntimeError("the landmark server did not start")
        if self._error is not None:
            self._thread = None
            raise self._error

    def stop(self) -> None:
        thread, loop = self._thread, self._loop
        if thread is None:
            return
        self._thread = None

        async def shutdown():
            if self._ws is not None and not self._ws.closed:
                await self._ws.close()
            if self._runner is not None:
                await self._runner.cleanup()

        try:
            asyncio.run_coroutine_threadsafe(shutdown(), loop).result(timeout=3)
        except Exception:  # noqa: BLE001
            logger.warning("landmark server did not shut down cleanly", exc_info=True)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(3)
        loop.close()

    def accept(self, msg: dict, source: str, now: float | None = None) -> str | None:
        """Apply one wire message. Returns a short reason if it was rejected."""
        if not isinstance(msg, dict):
            self._bump("malformed")
            return "not an object"
        kind = msg.get("type")
        if kind == "estop":
            with self._lock:
                self._estop = True
                self._engage = False
                self._counters["estop"] += 1
            return None
        if kind == "control":
            engage = msg.get("engage")
            if not isinstance(engage, bool):
                self._bump("malformed")
                return "control without a boolean engage"
            with self._lock:
                self._engage = engage
            return None
        if kind == "xr":
            return self._accept_xr(msg, source, now)
        if kind == "pose":
            return self._accept_pose(msg, source, now)
        if kind != "lm":
            self._bump("malformed")
            return f"unknown message type {kind!r}"

        sample = parse_frame(msg)
        if sample is None:
            self._bump("malformed")
            return "malformed lm frame"
        t_sent = self._t_sent_of(msg, now)
        if t_sent is None:
            self._bump("malformed")
            return "malformed timestamp"
        return self._keep(sample, bool(msg.get("engage", False)), t_sent, msg.get("src", source), source, now)

    def _accept_pose(self, msg: dict, source: str, now: float | None) -> str | None:
        """A "pose" frame (metric hands, see wire.py). The poses are stamped with the server clock,
        which is the clock the smoother and the control loop run on."""
        sample = parse_pose_frame(msg)
        if sample is None:
            self._bump("malformed")
            return "malformed pose frame"
        t_sent = self._t_sent_of(msg, now)
        if t_sent is None:
            self._bump("malformed")
            return "malformed timestamp"
        now = time.perf_counter() if now is None else now
        for hand in sample.hands:
            hand.pose = replace(hand.pose, timestamp=now)
        return self._keep(sample, bool(msg.get("engage", False)), t_sent, msg.get("src", source), source, now)

    def _t_sent_of(self, msg: dict, now: float | None):
        """The producer clock of a frame (ms), or None if it is not a finite number. Absent means "now"."""
        t_sent = msg.get("t", time.perf_counter() if now is None else now)
        if isinstance(t_sent, bool) or not isinstance(t_sent, (int, float)) or not math.isfinite(t_sent):
            return None
        return t_sent

    def _accept_xr(self, msg: dict, source: str, now: float | None) -> str | None:
        """A Quest frame. It is converted under the lock, so that only frames that are kept count for the gesture."""
        if self.xr is None:
            self._bump("malformed")
            return "malformed xr frame: no converter (run_server.py needs a quest section)"
        now = time.perf_counter() if now is None else now
        t_sent = self._t_sent_of(msg, now)
        if t_sent is None:
            self._bump("malformed")
            return "malformed timestamp"
        with self._lock:
            if source != self._source:
                self.xr.reset()  # the gesture count of the previous producer does not carry over
            if source == self._source and self._sample is not None and t_sent < self._t_sent:
                self._counters["out_of_order"] += 1
                return "frame older than the previous one"
            converted = self.xr.convert(msg)
            if converted is not None:
                self._store(*converted, t_sent, msg.get("src", source), source, now)
        if converted is None:
            self._bump("malformed")
            return "malformed xr frame"
        return None

    def _keep(self, sample: HandSample, engage: bool | None, t_sent: float, producer: str, source: str, now: float | None):
        """Make `sample` the latest frame of `source`. `engage` None leaves the dead-man switch as it is."""
        now = time.perf_counter() if now is None else now
        with self._lock:
            if source == self._source and self._sample is not None and t_sent < self._t_sent:
                self._counters["out_of_order"] += 1
                return
            self._store(sample, engage, t_sent, producer, source, now)

    def _store(self, sample: HandSample, engage: bool | None, t_sent: float, producer: str, source: str, now: float) -> None:
        """The caller holds the lock."""
        self._sample, self._t_recv, self._source = sample, now, source
        self._t_sent = t_sent
        if engage is not None:
            self._engage = engage
        self._producer = producer
        self._counters["frames"] += 1
        self._stamps.append(now)
        while self._stamps and now - self._stamps[0] > 2.0:
            self._stamps.popleft()

    def snapshot(self) -> tuple[HandSample | None, bool, float, str | None]:
        """Latest sample, dead-man switch state, when the sample arrived (perf_counter clock), producer."""
        with self._lock:
            return self._sample, self._engage, self._t_recv, self._source

    def clear(self, source: str | None) -> None:
        """Forget the latest frame, e.g. when its producer disconnects."""
        with self._lock:
            if source is None or source == self._source:
                self._sample, self._engage, self._t_recv, self._source = None, False, None, None

    def take_estop(self) -> bool:
        with self._lock:
            requested, self._estop = self._estop, False
        return requested

    def set_status(self, status: dict) -> None:
        with self._lock:
            self._status = dict(status)

    def status(self) -> dict:
        out = dict(self.status_fields())
        out["lm_fps"] = self.lm_fps()
        out["producer"] = self._producer
        return out

    def status_fields(self) -> dict:
        with self._lock:
            return dict(self._status)

    def lm_fps(self) -> int:
        """Landmark frames received over the last second."""
        now = time.perf_counter()
        with self._lock:
            return sum(1 for stamp in self._stamps if now - stamp <= 1.0)

    def stats(self) -> dict:
        with self._lock:
            return {**self._counters, "producer": self._producer, "clients": self._clients}

    def _bump(self, counter: str) -> None:
        with self._lock:
            self._counters[counter] += 1

    # ------------------------------------------------------------------ network side

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._serve())
            self._ready.set()
            self._loop.run_forever()
        except BaseException as e:  # noqa: BLE001
            self._error = e
            self._ready.set()
        finally:
            self._ready.set()

    async def _serve(self) -> None:
        for page in ("index.html", "xr.html"):
            if self.web_dir is not None and not (self.web_dir / page).is_file():
                raise RuntimeError(f"web page not found: {self.web_dir / page}")
        self._ws_lock = asyncio.Lock()  # asyncio locks belong to the loop they are first used in
        app = web.Application()
        app.router.add_get("/", self._index)
        app.router.add_get("/xr", self._xr_page)
        if self.web_dir is not None:
            app.router.add_static("/web/", self.web_dir)
        app.router.add_get("/state", self._state)
        app.router.add_get("/ws", self._websocket)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        ssl_context = None
        if self.tls_cert is not None:
            ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ssl_context.load_cert_chain(self.tls_cert, self.tls_key)
        site = web.TCPSite(self._runner, self.host, self.port, ssl_context=ssl_context)
        await site.start()
        addresses = self._runner.addresses
        self.port_actual = addresses[0][1] if addresses else self.port
        logger.info(f"landmark server listening on port {self.port_actual}")

    @property
    def scheme(self) -> str:
        return "https" if self.tls_cert is not None else "http"

    async def _page(self, name: str):
        if self.web_dir is None:
            raise web.HTTPNotFound(text="no web page configured")
        return web.FileResponse(self.web_dir / name, headers={"Cache-Control": "no-store"})

    async def _index(self, request):
        return await self._page("index.html")

    async def _xr_page(self, request):
        return await self._page("xr.html")

    async def _state(self, request):
        return web.json_response({"status": self.status(), "stats": self.stats()})

    async def _websocket(self, request):
        ws = web.WebSocketResponse(heartbeat=10, max_msg_size=4_000_000)
        await ws.prepare(request)
        async with self._ws_lock:
            previous, self._ws = self._ws, ws
            self._clients += 1
            client = f"ws{self._clients}"
        source = client
        if previous is not None and not previous.closed:
            logger.warning(f"producer {source} replaces the previous one")
            self._bump("replaced")
            await previous.close(code=4001, message=b"replaced by another producer")
        logger.info(f"producer {source} connected from {request.remote}")
        push = asyncio.create_task(self._push_status(ws))
        try:
            async for msg in ws:
                if msg.type != web.WSMsgType.TEXT:
                    continue
                try:
                    data = json.loads(msg.data)
                except json.JSONDecodeError:
                    self._bump("malformed")
                    continue
                if isinstance(data, dict) and data.get("type") == "ping":
                    await ws.send_json({"type": "pong"})
                    continue
                reason = self.accept(data, source)
                if reason and "malformed" in reason:
                    await ws.send_json({"type": "reject", "reason": reason})
        except asyncio.CancelledError:
            pass
        finally:
            push.cancel()
            self.clear(source)
            async with self._ws_lock:
                if self._ws is ws:
                    self._ws = None
            logger.info(f"producer {source} disconnected")
        return ws

    async def _push_status(self, ws) -> None:
        while not ws.closed:
            try:
                await ws.send_json({"type": "status", **self.status()})
            except (ConnectionError, RuntimeError):
                return
            await asyncio.sleep(1.0 / self.status_hz)
