#!/usr/bin/env python
"""WebSocket landmark receiver plus the web page that produces them (aiohttp).

    GET /            web/index.html: the browser producer (MediaPipe runs in the browser)
    GET /web/...     its scripts
    WS  /ws          landmark producer -> server (see wire.py), server -> status
    GET /state       status and counters as JSON, for a second terminal or a phone

One producer at a time: a newly connected producer replaces the previous one. The server only
keeps the latest frame; what to do with it is decided by the control loop (see teleop.py).
"""

import asyncio
import json
import logging
import threading
import time
from collections import deque
from pathlib import Path

from aiohttp import web

from wire import HandSample, parse_frame

logger = logging.getLogger(__name__)


class LandmarkServer:
    def __init__(self, host: str = "0.0.0.0", port: int = 8790, web_dir: Path | None = None, status_hz: float = 10.0):
        self.host = host
        self.port = port
        self.web_dir = Path(web_dir) if web_dir else None
        self.status_hz = status_hz
        self.port_actual: int | None = None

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
        if kind != "lm":
            self._bump("malformed")
            return f"unknown message type {kind!r}"

        sample = parse_frame(msg)
        if sample is None:
            self._bump("malformed")
            return "malformed lm frame"
        now = time.perf_counter() if now is None else now
        with self._lock:
            same_producer = source == self._source
            if same_producer and self._sample is not None and msg.get("t", now) < self._t_sent:
                self._counters["out_of_order"] += 1
                return "frame older than the previous one"
            self._sample, self._t_recv, self._source = sample, now, source
            self._t_sent = msg.get("t", now)
            self._engage = bool(msg.get("engage", False))
            self._producer = msg.get("src", source)
            self._counters["frames"] += 1
            self._stamps.append(now)
            while self._stamps and now - self._stamps[0] > 2.0:
                self._stamps.popleft()
        return None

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
        if self.web_dir is not None and not (self.web_dir / "index.html").is_file():
            raise RuntimeError(f"web page not found: {self.web_dir / 'index.html'}")
        self._ws_lock = asyncio.Lock()  # asyncio locks belong to the loop they are first used in
        app = web.Application()
        app.router.add_get("/", self._index)
        if self.web_dir is not None:
            app.router.add_static("/web/", self.web_dir)
        app.router.add_get("/state", self._state)
        app.router.add_get("/ws", self._websocket)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.host, self.port)
        await site.start()
        addresses = self._runner.addresses
        self.port_actual = addresses[0][1] if addresses else self.port
        logger.info(f"landmark server listening on port {self.port_actual}")

    async def _index(self, request):
        if self.web_dir is None:
            raise web.HTTPNotFound(text="no web page configured")
        return web.FileResponse(self.web_dir / "index.html", headers={"Cache-Control": "no-store"})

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
