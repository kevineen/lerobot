#!/usr/bin/env python
"""Re-send a recorded landmark stream to the server: JSON lines written by `producer_py.py --dump`.

Runs on the Pi with the fork venv (aiohttp only, no MediaPipe). Typical use: a video shot with the
BV100 glasses is processed once on a PC, the landmark file is copied here and replayed as often as
needed.

Usage:
    python replay_landmarks.py landmarks.jsonl ws://127.0.0.1:8790/ws [--speed 1] [--loop]
        [--start 0] [--engage key|always]

`--engage key` (default): the stream plays, but the robot only follows after you press Enter in
this terminal (Enter again = hold). `--engage always`: follows from the first frame.
"""

import argparse
import asyncio
import json
import os
import select
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aiohttp import ClientConnectionError, ClientSession, WSServerHandshakeError  # noqa: E402


def load(path: str) -> list[dict]:
    try:
        with open(path) as file:
            frames = [json.loads(line) for line in file if line.strip()]
    except OSError as error:
        raise SystemExit(f"cannot read {path}: {error}") from None
    except json.JSONDecodeError as error:
        raise SystemExit(f"{path} is not a JSON-lines landmark file: {error}") from None
    frames = [frame for frame in frames if isinstance(frame, dict) and frame.get("type") == "lm"]
    if not frames:
        raise SystemExit(f"no landmark frames in {path}")
    return frames


def engage_toggled() -> bool:
    """True once for every Enter pressed in this terminal."""
    if not select.select([sys.stdin], [], [], 0)[0]:
        return False
    return sys.stdin.readline() != ""


async def connect(url: str):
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
    frames = load(args.file)
    base = frames[0].get("t", 0)
    skip_ms = args.start * 1000.0
    session, ws = await connect(args.url)
    last_status = {}

    async def read_server():
        nonlocal last_status
        async for msg in ws:
            if msg.type.name == "TEXT":
                data = json.loads(msg.data)
                if data.get("type") == "status":
                    last_status = data

    reader = asyncio.create_task(read_server())
    engaged = args.engage == "always"
    if not engaged:
        print("Enter = 追従開始 / もう一度 Enter = 保持、Ctrl+C = 終了")
    sent = 0
    next_report = 0.0
    try:
        start = time.perf_counter()
        while True:
            for frame in frames:
                offset = (frame.get("t", base) - base - skip_ms) / 1000.0
                if offset < 0:
                    continue
                if engage_toggled():
                    engaged = not engaged
                    print("追従中" if engaged else "保持")
                await asyncio.sleep(max(start + offset / args.speed - time.perf_counter(), 0.0))
                # Fresh timestamps: the server drops frames older than the previous one, and a loop
                # would replay the same clock.
                frame = {**frame, "type": "lm", "engage": engaged, "src": "replay"}
                frame["t"] = int(time.perf_counter() * 1000)
                await ws.send_json(frame)
                sent += 1
                now = time.perf_counter()
                if now >= next_report:
                    print(
                        f"{offset:6.1f}s  sent {sent} frames | server: {last_status.get('state')} "
                        f"{'追従中' if engaged else '保持'}",
                        flush=True,
                    )
                    next_report = now + 2.0
            if not args.loop:
                break
            start = time.perf_counter()
    except KeyboardInterrupt:
        pass
    finally:
        await ws.send_json({"type": "control", "engage": False})
        reader.cancel()
        await session.close()
    print(f"done: {sent} frames")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", help="JSON lines written by producer_py.py --dump")
    ap.add_argument("url", nargs="?", default="ws://127.0.0.1:8790/ws")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--start", type=float, default=0.0, help="skip the first seconds of the recording")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--engage", choices=["key", "always"], default="key")
    args = ap.parse_args()
    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        # Ctrl+C lands in the event loop's select(), outside `run()`. asyncio.run cancels `run()`
        # first, so its `finally` (engage off, close) has already been executed here.
        print("\n中断しました")
        return 130


if __name__ == "__main__":
    sys.exit(main())
