#!/usr/bin/env python
"""Send synthetic hand landmarks to the server, to try the pipeline without a camera or MediaPipe.

The hand sweeps left/right and up/down, changes size, rotates, and the fingers close and open in
turn, so every axis of the mapping gets exercised. The server's status is printed along the way.

Usage:
    python fake_producer.py ws://127.0.0.1:8790/ws [--duration 20] [--fps 30] [--hand right|left]
        [--engage-after 1.0] [--release-at 10.0] [--pause-at 6.0 --pause-for 1.0]
        [--no-hand-at 8.0 --no-hand-for 0.5] [--garbage-at 3.0] [--estop-at 12.0]

    --pause-at T --pause-for S   send nothing between T and T+S: the server must report "stale"
    --no-hand-at ...             send frames without a hand: the server must report "no_hand"
    --garbage-at T               send a few malformed messages once (the server must ignore them)
    --estop-at T                 send an ESTOP once (the server must hold until re-armed)
"""

import argparse
import asyncio
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aiohttp import ClientConnectionError, ClientSession, WSServerHandshakeError  # noqa: E402

from mapping import FINGERS  # noqa: E402
from synth import synth_hand  # noqa: E402
from wire import make_frame  # noqa: E402

SIZE = (640, 480)


def pose(t: float):
    """Hand pose at time t: sweeping palm, pulsing size, rolling, fingers closing in turn."""
    palm = (0.5 + 0.2 * math.sin(2 * math.pi * t / 8.0), 0.5 + 0.1 * math.sin(2 * math.pi * t / 13.0))
    scale = 0.1 * (1.0 + 0.2 * math.sin(2 * math.pi * t / 17.0))
    roll = 0.4 * math.sin(2 * math.pi * t / 19.0)
    curl = {name: 0.5 - 0.5 * math.cos(2 * math.pi * (t / 6.0 - i / 4.0)) for i, name in enumerate(FINGERS)}
    return synth_hand(curl=curl, palm=palm, scale=scale, roll=roll, aspect=SIZE[0] / SIZE[1])


def between(t: float, start: float | None, length: float) -> bool:
    return start is not None and start <= t < start + length


async def connect(url: str):
    """Connect, retrying for a while so the server may still be starting up."""
    session = ClientSession()
    deadline = time.perf_counter() + 10.0
    while True:
        try:
            return session, await session.ws_connect(url, heartbeat=5, max_msg_size=4_000_000)
        except (ClientConnectionError, WSServerHandshakeError, OSError) as error:
            if time.perf_counter() > deadline:
                await session.close()
                raise SystemExit(
                    f"cannot connect to {url}: {error}\nIs run_server.py running on that host and port?"
                )
            await asyncio.sleep(0.5)


async def run(args) -> int:
    period = 1.0 / args.fps
    start = time.perf_counter()
    sent = 0
    next_report = 0.0
    done = set()
    last_status = {}

    session, ws = await connect(args.url)

    async def read_server():
        nonlocal last_status
        async for msg in ws:
            if msg.type.name != "TEXT":
                continue
            data = json.loads(msg.data)
            if data.get("type") == "status":
                last_status = data
            elif data.get("type") == "reject":
                print(f"  <- rejected by the server: {data.get('reason')}")

    reader = asyncio.create_task(read_server())
    try:
        while args.duration is None or time.perf_counter() - start < args.duration:
            tick = time.perf_counter()
            t = tick - start
            if between(t, args.pause_at, args.pause_for):
                pass  # nothing is sent: the server has to notice and hold
            elif between(t, args.no_hand_at, args.no_hand_for):
                await ws.send_json(make_frame(None, engage=t >= args.engage_after, src="fake", size=SIZE))
                sent += 1
            else:
                engage = t >= args.engage_after and (args.release_at is None or t < args.release_at)
                await ws.send_json(
                    make_frame(
                        pose(t), engage=engage, handedness="Left" if args.hand == "left" else "Right", src="fake", size=SIZE
                    )
                )
                sent += 1

            for name in ("garbage", "estop"):
                at = getattr(args, f"{name}_at")
                if at is None or t < at or name in done:
                    continue
                done.add(name)
                if name == "garbage":
                    await ws.send_str("this is not json")
                    await ws.send_json({"type": "lm", "hands": [{"h": "Right", "lm": [[0.0, 0.0, 0.0]] * 5}]})
                    await ws.send_json({"type": "banana"})
                    print(f"  sent 3 malformed messages at t={t:.1f}s")
                else:
                    await ws.send_json({"type": "estop"})
                    print(f"  sent ESTOP at t={t:.1f}s")

            if t >= next_report:
                print(
                    f"t={t:5.1f}s  sent {sent:4d} frames | server: {last_status.get('state')} "
                    f"lm {last_status.get('lm_fps')}fps  curls {last_status.get('curls')}",
                    flush=True,
                )
                next_report = t + 2.0
            await asyncio.sleep(max(period - (time.perf_counter() - tick), 0.0))
    finally:
        reader.cancel()
        await session.close()

    print(f"done: {sent} frames in {time.perf_counter() - start:.1f}s")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", nargs="?", default="ws://127.0.0.1:8790/ws")
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--hand", choices=["right", "left"], default="right")
    ap.add_argument("--engage-after", type=float, default=1.0)
    ap.add_argument("--release-at", type=float, default=None, help="release ENGAGE from this time on")
    ap.add_argument("--pause-at", type=float, default=None)
    ap.add_argument("--pause-for", type=float, default=1.0)
    ap.add_argument("--no-hand-at", type=float, default=None)
    ap.add_argument("--no-hand-for", type=float, default=0.5)
    ap.add_argument("--garbage-at", type=float, default=None)
    ap.add_argument("--estop-at", type=float, default=None)
    args = ap.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
