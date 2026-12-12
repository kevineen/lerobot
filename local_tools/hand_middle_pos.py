#!/usr/bin/env python
"""Measure the AmazingHand middle positions (``hand_middle_pos``) with the torque off.

Put the fingers in the hand's "Middle" pose by hand and keep them there while this runs. The mean
present position of each servo is printed in degrees, ready to paste into the robot config.

Read-only for the servos: nothing is written to the hand.

Usage:
    python hand_middle_pos.py PORT [--ids 1-8] [--countdown 0] [--samples 40]

    --ids 1-2 index, 3-4 middle, 5-6 ring, 7-8 thumb (measure one finger at a time if needed).
"""

import argparse
import sys
import time

import numpy as np
from rustypot import Sts3215PyController

FINGERS = ["index", "middle", "ring", "thumb"]  # IDs (1,2) (3,4) (5,6) (7,8), same order as the demo


def parse_ids(text):
    lo, _, hi = text.partition("-")
    ids = list(range(int(lo), int(hi or lo) + 1))
    if not ids or ids[0] < 1 or ids[-1] > 8:
        raise argparse.ArgumentTypeError("--ids must be within 1..8")
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("port")
    ap.add_argument("--ids", type=parse_ids, default=parse_ids("1-8"))
    ap.add_argument("--countdown", type=float, default=10.0, help="seconds to wait before sampling")
    ap.add_argument("--samples", type=int, default=40, help="present-position samples to average")
    ap.add_argument("--window", type=float, default=0.05, help="seconds between samples")
    args = ap.parse_args()
    ids = args.ids

    c = Sts3215PyController(serial_port=args.port, baudrate=1_000_000, timeout=0.5)
    try:
        torque = c.sync_read_torque_enable(ids)
        if any(torque):
            print(f"WARNING: torque is enabled on {[i for i, t in zip(ids, torque) if t]}; those fingers cannot be posed by hand.")

        if args.countdown > 0:
            print(f"Place the fingers in the Middle pose (you have {args.countdown:.0f} s)...")
            t_end = time.perf_counter() + args.countdown
            while time.perf_counter() < t_end:
                print(f"  {t_end - time.perf_counter():5.1f} s", end="\r", flush=True)
                time.sleep(0.1)
            print("  sampling now...    ")

        samples = []
        while len(samples) < args.samples:
            samples.append(c.sync_read_present_position(ids))
            time.sleep(args.window)
    finally:
        c.close()

    samples = np.asarray(samples, dtype=float)
    deg = np.rad2deg(samples.mean(axis=0))
    spread = np.rad2deg(np.ptp(samples, axis=0))

    print("\n servo | finger         | middle [deg] | spread [deg]")
    for i, sid in enumerate(ids):
        print(f"   {sid}   | {FINGERS[(sid - 1) // 2]:<12}_{(sid - 1) % 2 + 1} | {deg[i]:>12.1f} | {spread[i]:>12.1f}")
    if (spread > 3).any():
        print("\nWARNING: a servo moved more than 3 deg during sampling; repeat and hold still.")

    print("\nhand_middle_pos = [" + ", ".join(f"{v:.1f}" for v in deg) + "]  (IDs " + ",".join(map(str, ids)) + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
