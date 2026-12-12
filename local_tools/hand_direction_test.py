#!/usr/bin/env python
"""Move one finger (or the whole hand) between the Middle / Open / Close directions.

Used to check, with small angles first, that "open" extends the finger and "close" flexes it,
before the full angles of the robot config are applied.

Only the selected finger's servos get torque; torque is switched off before the port is closed.
A step whose servos do not reach their goal (blocked or jammed finger) aborts the sequence: the
hand goes back to the middle position and torque is turned off.

Usage:
    python hand_direction_test.py PORT --finger all --sequence middle,open,middle,close@40,close@80,middle \
        --middle=-22.2,-18.5,-10.7,-15.7,-12.5,-0.9,9.5,16.4 --thumb-angle 70 [--speed 3] [--hold 2]

    Step angles are offsets from the middle position [deg]: "open" extends (demo: 30),
    "close" flexes (demo: 80, thumb 70). `--middle` takes 8 values for --finger all, else 2.
"""

import argparse
import re
import sys
import time

import numpy as np
from rustypot import Sts3215PyController

SERVO_IDS = list(range(1, 9))
FINGERS = {"index": (0, 1), "middle": (2, 3), "ring": (4, 5), "thumb": (6, 7)}
# Per servo pair, sign of the angle used by the official AmazingHand-Enhanced demo.
STEP_SIGNS = {"open": (-1, 1), "close": (1, -1)}
STEP_RE = re.compile(r"^(?P<step>middle|open|close)(?:@(?P<angle>\d+(\.\d+)?))?$")


def parse_sequence(text):
    steps = []
    for token in text.split(","):
        match = STEP_RE.match(token.strip())
        if not match:
            raise argparse.ArgumentTypeError(f"unknown step '{token}'; use middle, open, close[@deg]")
        steps.append((match["step"], float(match["angle"]) if match["angle"] else None))
    return steps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("port")
    ap.add_argument("--finger", choices=[*FINGERS, "all"], required=True)
    ap.add_argument("--sequence", type=parse_sequence, default=[("middle", None)])
    ap.add_argument("--angle", type=float, default=20.0, help="offset from the middle position [deg]")
    ap.add_argument("--thumb-angle", type=float, help="offset used for the thumb with --finger all")
    ap.add_argument("--middle", required=True, help="comma separated middle positions [deg]")
    ap.add_argument("--speed", type=float, default=3.0)
    ap.add_argument("--hold", type=float, default=2.0, help="seconds to wait after each step")
    ap.add_argument("--max-error", type=float, default=8.0, help="abort when a servo is this far from its goal [deg]")
    ap.add_argument("--countdown", type=float, default=0.0, help="seconds to wait before torque is enabled")
    args = ap.parse_args()

    values = [float(v) for v in args.middle.split(",")]
    middle = np.zeros(8)
    if args.finger == "all":
        indices = list(range(8))
        if len(values) != 8:
            ap.error("--middle needs 8 values for --finger all")
        middle[:] = values
    else:
        indices = list(FINGERS[args.finger])
        if len(values) != 2:
            ap.error("--middle needs 2 values for a single finger")
        middle[indices] = values

    ids = [SERVO_IDS[i] for i in indices]
    count = len(ids)
    # rustypot requires real booleans for the torque enable flags.
    on, off = [True] * count, [False] * count

    def go_to(goal):
        c.sync_write_goal_position(ids, [float(v) for v in np.deg2rad(goal)])
        time.sleep(args.hold)
        present = np.rad2deg(np.asarray(c.sync_read_present_position(ids), dtype=float))
        error = np.abs(present - goal)
        label = " ".join(f"{i}:{p:+.1f}" for i, p in zip(ids, present))
        worst = int(np.argmax(error))
        print(f"    goal={[round(float(g), 1) for g in goal]} present={label} max_error={error[worst]:.1f} (ID {ids[worst]})")
        return error

    c = Sts3215PyController(serial_port=args.port, baudrate=1_000_000, timeout=0.5)
    torque_on = False
    try:
        t_end = time.perf_counter() + args.countdown
        while time.perf_counter() < t_end:
            print(f"  starting in {t_end - time.perf_counter():4.1f} s", end="\r", flush=True)
            time.sleep(0.1)
        before = np.rad2deg(np.asarray(c.sync_read_present_position(ids), dtype=float))
        print(f"torque ON for servo(s) {ids}, speed {args.speed}, countdown done")
        # Hold where the fingers are before enabling torque, so they cannot jump to a stale goal.
        c.sync_write_goal_speed(ids, [args.speed] * count)
        c.sync_write_goal_position(ids, c.sync_read_present_position(ids))
        c.sync_write_torque_enable(ids, on)
        torque_on = True
        time.sleep(0.5)
        held = np.rad2deg(np.asarray(c.sync_read_present_position(ids), dtype=float))
        print(f"  after torque ON: present={np.round(held, 1).tolist()} (moved {np.round(held - before, 1).tolist()})")

        aborted = False
        for step, step_angle in args.sequence:
            angle = step_angle if step_angle is not None else args.angle
            goal = middle[indices].copy()
            if step != "middle":
                for k, index in enumerate(indices):
                    # With the whole hand selected, the thumb stops at `--thumb-angle` (demo: 70 instead of 80).
                    limit = args.thumb_angle if args.finger == "all" and index >= 6 and args.thumb_angle is not None else angle
                    goal[k] += STEP_SIGNS[step][k % 2] * min(angle, limit)
            print(f"{step:>6}{'@' + str(angle).rstrip('0').rstrip('.') if step_angle is not None else ''}:")
            error = go_to(goal)
            if error.max() > args.max_error:
                print("  ABORT: a servo did not reach its goal (blocked finger?); going back to the middle position")
                aborted = True
                break

        # Leave the selected servos at the middle position, torque off.
        c.sync_write_goal_position(ids, [float(v) for v in np.deg2rad(middle[indices])])
        time.sleep(1.0)
    finally:
        if torque_on:
            c.sync_write_torque_enable(ids, off)
            print("torque OFF")
        c.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
