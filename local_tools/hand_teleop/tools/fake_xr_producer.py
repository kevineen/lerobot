#!/usr/bin/env python
"""Send synthetic WebXR hand joints to the server: the Quest pipeline without a Quest.

The followed hand sweeps left/right and up/down, changes size, rotates and closes its fingers in turn,
while the other hand makes a fist (the dead-man switch). The headset slowly turns as well: the hand
must stay where it is in the image. The server's status is printed along the way.

Usage:
    python fake_xr_producer.py ws://127.0.0.1:8790/ws [--duration 20] [--fps 30]
        [--engage-after 1.0] [--release-at 10.0] [--pause-at 6.0 --pause-for 1.0]
        [--switch-off-at 8.0 --switch-off-for 0.5] [--garbage-at 3.0] [--estop-at 12.0] [--insecure]

    --engage-after T              the other hand closes into a fist from T on
    --release-at T                it opens again from T on: the server must report "idle" at once
    --switch-off-at T --switch-off-for S   the fist hand disappears between T and T+S
    --pause-at T --pause-for S    send nothing between T and T+S: the server must report "stale"
    --garbage-at T                send a few malformed messages once (the server must ignore them)
    --estop-at T                  send an ESTOP once (the server must hold until re-armed)
    --report-every S              seconds between status lines
    --insecure                    for wss:// with a self-signed certificate

The transitions are easier to read from the server's CSV log (one row per control tick) than from
these lines. Start the server with config/quest.yaml first: it sets curl_source: world and the Quest
options.
"""

import argparse
import asyncio
import json
import math
import os
import ssl
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aiohttp import ClientConnectionError, ClientSession, WSServerHandshakeError  # noqa: E402

from mapping import FINGERS  # noqa: E402
from synth import head_pose, synth_hand, synth_xr_fist, synth_xr_joints  # noqa: E402
from xr import IMAGE_SIZE, in_floor_frame, yaw_of  # noqa: E402

HEAD = (0.0, 1.6, 0.0)  # where the headset is, metres in the floor space
SWITCH_HAND = {"palm": (0.18, 0.78), "scale": 0.08}  # the fist hand, low and to the left


def operated_hand(t: float):
    """The followed hand at time t, as WebXR joints in the head frame: same movements as fake_producer."""
    palm = (0.55 + 0.2 * math.sin(2 * math.pi * t / 8.0), 0.45 + 0.1 * math.sin(2 * math.pi * t / 13.0))
    scale = 0.1 * (1.0 + 0.2 * math.sin(2 * math.pi * t / 17.0))
    roll = 0.4 * math.sin(2 * math.pi * t / 19.0)
    curl = {name: 0.5 - 0.5 * math.cos(2 * math.pi * (t / 6.0 - i / 4.0)) for i, name in enumerate(FINGERS)}
    return synth_xr_joints(synth_hand(curl=curl, palm=palm, scale=scale, roll=roll, aspect=IMAGE_SIZE[0] / IMAGE_SIZE[1]))


def switch_hand(fist: bool):
    joints = synth_xr_joints(synth_hand(aspect=IMAGE_SIZE[0] / IMAGE_SIZE[1], **SWITCH_HAND), depth=0.55)
    return synth_xr_fist(joints) if fist else joints


def message(t: float, fist: bool | None, sent_ms: int) -> dict:
    """One "xr" message. `fist` None leaves the switch hand out of view."""
    yaw = 0.3 * math.sin(2 * math.pi * t / 15.0)  # the head turns: the hand must not move in the image
    position, orientation = head_pose(yaw, HEAD)
    turn = yaw_of(orientation)
    hands = [{"h": "right", "j": in_floor_frame(operated_hand(t), position, turn).round(6).tolist()}]
    if fist is not None:
        hands.append({"h": "left", "j": in_floor_frame(switch_hand(fist), position, turn).round(6).tolist()})
    return {
        "type": "xr",
        "t": sent_ms,
        "src": "fake_xr",
        "mode": "ar",
        "view": [*position, *orientation],
        "hands": hands,
    }


def between(t: float, start: float | None, length: float) -> bool:
    return start is not None and start <= t < start + length


async def connect(url: str, insecure: bool):
    """Connect, retrying for a while so the server may still be starting up."""
    session = ClientSession()
    tls = None
    if url.startswith("wss://"):
        if not insecure:
            raise SystemExit("wss:// needs --insecure for a self-signed certificate")
        tls = ssl.create_default_context()
        tls.check_hostname = False
        tls.verify_mode = ssl.CERT_NONE
    deadline = time.perf_counter() + 10.0
    while True:
        try:
            return session, await session.ws_connect(url, heartbeat=5, max_msg_size=4_000_000, ssl=tls)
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

    session, ws = await connect(args.url, args.insecure)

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
            if not between(t, args.pause_at, args.pause_for):
                fist = None if between(t, args.switch_off_at, args.switch_off_for) else t >= args.engage_after
                if args.release_at is not None and t >= args.release_at:
                    fist = False
                await ws.send_json(message(t, fist, time.time_ns() // 1_000_000))
                sent += 1

            for name in ("garbage", "estop"):
                at = getattr(args, f"{name}_at")
                if at is None or t < at or name in done:
                    continue
                done.add(name)
                if name == "garbage":
                    await ws.send_str("this is not json")
                    await ws.send_json({"type": "xr", "t": time.time_ns() // 1_000_000 + 1000, "view": [0, 1.6, 0, 0, 0, 0, 1], "hands": [{"h": "right", "j": [[0.0] * 3] * 5}]})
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
                next_report = t + args.report_every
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
    ap.add_argument("--engage-after", type=float, default=1.0)
    ap.add_argument("--release-at", type=float, default=None, help="open the fist from this time on")
    ap.add_argument("--pause-at", type=float, default=None)
    ap.add_argument("--pause-for", type=float, default=1.0)
    ap.add_argument("--switch-off-at", type=float, default=None, help="hide the fist hand at this time")
    ap.add_argument("--switch-off-for", type=float, default=0.5)
    ap.add_argument("--garbage-at", type=float, default=None)
    ap.add_argument("--estop-at", type=float, default=None)
    ap.add_argument("--report-every", type=float, default=2.0, help="seconds between status lines (default 2)")
    ap.add_argument("--insecure", action="store_true", help="accept any certificate (self-signed, for wss://)")
    args = ap.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
