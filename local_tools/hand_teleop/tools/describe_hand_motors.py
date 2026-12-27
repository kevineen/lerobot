#!/usr/bin/env python
"""Print what each MJCF hand motor does to its fingertip, next to what the fork assumes.

retarget/units.py (HandUnits) turns MJCF motor angles into the servo angles the fork's `_move_hand`
takes, and its defaults (same sign, no offset) are provisional. This shows, for each finger, how the
fingertip moves when each motor turns, read from the FK table, and whether that matches the fork's
own convention (the first servo of a finger opens on a negative angle and closes on a positive one,
the second the other way round: what local_tools/hand_direction_test.py checks on the real hand).
The thumb is the one to look at: its module is mounted the other way round, so in the MJCF its
second motor is the one that flexes. The directions can be read off here; the zero (motor 0 = the
hand's middle position) only on the real hand.

Usage:
    python tools/describe_hand_motors.py
"""

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from retarget import sim2rl_kin  # noqa: E402
from retarget.units import THUMB_ORDER  # noqa: E402

FINGERS = ("index", "middle", "ring", "thumb")
# The fork's angles, relative to the hand's middle position, for the two servos of a finger.
FORK = {"open": (-30.0, 30.0), "close": (80.0, -80.0)}
THUMB = {"open": (-30.0, 30.0), "close": (70.0, -70.0)}
TURN = 60.0  # degrees either way, to see what a motor does


def describe(table) -> int:
    palm = table.palm_frame[:3, :3]
    order = []
    for f, name in enumerate(FINGERS):
        tip_of = lambda motors: table.tips_of(motors)[f] @ palm  # noqa: E731  -> the robot's palm frame
        moves = []
        for motor in (2 * f, 2 * f + 1):
            plus, minus = np.zeros(8), np.zeros(8)
            plus[motor], minus[motor] = TURN, -TURN
            moves.append((tip_of(plus) - tip_of(minus)) * 100.0 / 2.0)  # cm per +TURN degrees
        print(f"{name} (MJCF finger{f + 1}, fork servos {2 * f + 1} and {2 * f + 2})")
        for label, move in zip(("motor1", "motor2"), moves, strict=True):
            print(
                f"  finger{f + 1}_{label} +{TURN:.0f} deg: along the fingers {move[1]:+.1f} cm,"
                f" toward the palm {move[2]:+.1f} cm, toward the thumb {move[0]:+.1f} cm"
            )
        # Closing brings the tip toward the palm and back along the fingers.
        flexing = 0 if moves[0][2] > 0.5 and moves[0][1] < 0.0 else 1
        order += [2 * f + flexing, 2 * f + 1 - flexing]
        fork = THUMB if name == "thumb" else FORK
        print(
            f"  MJCF: + on motor{flexing + 1} flexes.   fork: close = ({fork['close'][0]:+.0f},"
            f" {fork['close'][1]:+.0f}) -> servo {2 * f + 1} should take motor{flexing + 1} of finger{f + 1}"
        )
    print()
    print(f"hand_units.order for that: {order}" + ("  (the default, THUMB_ORDER)" if tuple(order) == THUMB_ORDER else "  DIFFERS from the default THUMB_ORDER"))
    print("The zero point (MJCF 0 = the hand's middle position) is not checked here: hand_direction_test.py PORT --finger ...")
    return 0 if tuple(order) == THUMB_ORDER else 1


def main() -> int:
    table = sim2rl_kin.load("fk_lookup").load_table(HERE.parent / "assets" / "amazinghand_fk_table.npz")
    return describe(table)


if __name__ == "__main__":
    raise SystemExit(main())
