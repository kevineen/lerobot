#!/usr/bin/env python
"""Log AmazingHand servo positions for a while and find the stably held pose (``hand_middle_pos``).

Start this first, then put the fingers in the hand's "Middle" pose and hold still for a few
seconds. The log is written as CSV and the most stable stretch where the hand is away from its
initial pose is reported as the measured middle positions.

Read-only for the servos: nothing is written to the hand.

Usage:
    python hand_pose_logger.py PORT [--duration 60] [--hz 10] [--out pose_log.csv]
"""

import argparse
import csv
import sys
import time

import numpy as np
from rustypot import Sts3215PyController

SERVO_IDS = list(range(1, 9))
FINGERS = ["index", "middle", "ring", "thumb"]  # IDs (1,2) (3,4) (5,6) (7,8)
WINDOW_S = 3.0  # length of the stretch a pose has to be held in
STABLE_DEG = 1.0  # max movement of a servo inside the stretch
MOVED_DEG = 2.0  # min movement from the initial pose to count a servo as posed


def find_stable_windows(deg, times):
    """Return (start, end, mean) of every window in which all servos stay within `STABLE_DEG`."""
    n = len(deg)
    span = max(2, int(WINDOW_S * (n / max(times[-1] - times[0], 1e-6))))
    windows = []
    for start in range(0, n - span + 1):
        chunk = deg[start : start + span]
        if np.ptp(chunk, axis=0).max() > STABLE_DEG:
            continue
        if windows and start <= windows[-1][1]:  # merge with the previous window
            windows[-1] = (windows[-1][0], start + span, np.vstack([windows[-1][2], chunk]))
        else:
            windows.append((start, start + span, chunk))
    return [(s, e, c.mean(axis=0)) for s, e, c in windows]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("port")
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--out", default="pose_log.csv")
    args = ap.parse_args()

    c = Sts3215PyController(serial_port=args.port, baudrate=1_000_000, timeout=0.5)
    times, rows = [], []
    try:
        print(f"Logging for {args.duration:.0f} s: put the fingers in the Middle pose and hold still...", flush=True)
        start = time.perf_counter()
        while time.perf_counter() - start < args.duration:
            tick = time.perf_counter()
            times.append(tick - start)
            rows.append(np.rad2deg(np.asarray(c.sync_read_present_position(SERVO_IDS), dtype=float)))
            time.sleep(max(1.0 / args.hz - (time.perf_counter() - tick), 0.0))
    finally:
        c.close()

    times = np.asarray(times)
    deg = np.asarray(rows)
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t_s", *[f"servo{i}" for i in SERVO_IDS]])
        writer.writerows([[f"{t:.2f}", *[f"{v:.2f}" for v in row]] for t, row in zip(times, deg)])
    print(f"Saved {len(times)} samples to {args.out}\n")

    rest = deg[0]
    moved = np.abs(deg - rest).max(axis=0) > MOVED_DEG
    windows = find_stable_windows(deg, times)

    print(" servo | finger         | rest [deg] | min | max | end | moved from rest")
    for i, sid in enumerate(SERVO_IDS):
        name = f"{FINGERS[i // 2]}_{i % 2 + 1}"
        print(
            f"   {sid}   | {name:<14} | {rest[i]:>10.1f} | {deg[:, i].min():>5.1f} | "
            f"{deg[:, i].max():>5.1f} | {deg[-1, i]:>5.1f} | {'yes' if moved[i] else 'NO'}"
        )

    if not windows:
        print("\nNo stretch where all servos stayed still: repeat and hold the pose a few seconds longer.")
        return 1

    print("\nStable stretches (start-end [s], mean position per servo):")
    best = None
    for s, e, mean in windows:
        away = np.abs(mean - rest) > MOVED_DEG
        print(f"  {times[s]:6.1f}-{times[min(e, len(times)) - 1]:6.1f}  {np.round(mean, 1).tolist()}  posed={int(away.sum())}/8")
        if away.any() and (best is None or (e - s) > (best[1] - best[0])):
            best = (s, e, mean, away)
    if best is None:
        print("\nThe hand never left its initial pose during the log: the Middle pose was not captured.")
        return 1

    s, e, mean, away = best
    print(f"\nLongest stable stretch away from the rest pose: {times[s]:.1f}-{times[min(e, len(times)) - 1]:.1f} s")
    print("Servos that did not move from rest (not posed, value unreliable):", [SERVO_IDS[i] for i in range(8) if not away[i]])
    print("hand_middle_pos = [" + ", ".join(f"{v:.1f}" for v in mean) + "]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
