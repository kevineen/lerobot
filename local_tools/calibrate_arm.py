#!/usr/bin/env python
"""Calibrate a SO-ARM 102 arm the way `lerobot-calibrate` does, without the Enter prompts.

1. Put the arm in the middle of its range of motion and keep it still: the homing offsets are
   taken from that pose.
2. Then move every joint except the wrist roll slowly through its entire range of motion.

At the end the calibration is written to the servos and saved where LeRobot expects it for the
`so102_amazing_hand` follower (--kind follower) or the `so102_leader` leader (--kind leader).
Nothing is written when the arm was not still in step 1 or the middle pose is outside the recorded
range in step 2 (then the homing offsets of step 1 are already stored, exactly as with lerobot-calibrate).

Usage:
    python calibrate_arm.py PORT --kind follower --id amazing_hand_follower [--still 3] [--duration 90]
"""

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import draccus
import numpy as np

from lerobot.motors import MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus, OperatingMode
from lerobot.motors.so_arm102 import so102_motors
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION, ROBOTS, TELEOPERATORS

CALIBRATION_DIRS = {
    "follower": HF_LEROBOT_CALIBRATION / ROBOTS / "so102_amazing_hand",
    "leader": HF_LEROBOT_CALIBRATION / TELEOPERATORS / "so102_leader",
}
FULL_TURN_MOTOR = "wrist_roll"
MAX_STILL_SPREAD = 60  # raw counts (~5 deg) allowed while the middle pose is captured
MIN_MARGIN = 100  # raw counts the middle pose must keep away from both ends of the recorded range


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("port")
    ap.add_argument("--kind", choices=list(CALIBRATION_DIRS), required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--still", type=float, default=3.0, help="seconds the middle pose is averaged over")
    ap.add_argument("--duration", type=float, default=90.0, help="seconds to record the ranges of motion")
    ap.add_argument(
        "--record-wrist-roll",
        action="store_true",
        help="also record the wrist roll range (by default it stays a full turn, as in LeRobot)",
    )
    ap.add_argument(
        "--skip-homing",
        action="store_true",
        help="keep the homing offsets already stored in the servos and only record the ranges",
    )
    ap.add_argument(
        "--merge-ranges",
        nargs="*",
        default=[],
        metavar="JSON",
        help="range files saved by a previous run; their min/max are merged with this recording",
    )
    ap.add_argument(
        "--save-ranges",
        default=None,
        metavar="JSON",
        help="where to save the recorded ranges (default: local_tools/logs/<kind>_ranges_<time>.json)",
    )
    args = ap.parse_args()

    bus = FeetechMotorsBus(
        port=args.port,
        motors=so102_motors(MotorNormMode.DEGREES, with_gripper=args.kind == "leader"),
        calibration=None,
    )
    bus.connect()
    try:
        bus.disable_torque()
        for motor in bus.motors:
            bus.write("Operating_Mode", motor, OperatingMode.POSITION.value)

        # Step 1: middle pose.
        if args.skip_homing:
            homing_offsets = {motor: bus.read("Homing_Offset", motor, normalize=False) for motor in bus.motors}
            print(f"Using the homing offsets already stored in the servos: {homing_offsets}", flush=True)
        else:
            print(f"Capturing the middle pose over {args.still:.0f} s: keep the arm still...", flush=True)
            window = []
            start = time.perf_counter()
            while time.perf_counter() - start < args.still:
                window.append(list(bus.sync_read("Present_Position", normalize=False).values()))
                time.sleep(0.02)
            window = np.asarray(window)
            spread = np.ptp(window, axis=0)
            print(f"  spread per servo [raw]: {spread.tolist()}")
            if spread.max() > MAX_STILL_SPREAD:
                print("ABORT: the arm moved while the middle pose was captured. Nothing was written.")
                return 1
            homing_offsets = bus.set_half_turn_homings()
            print(f"  homing offsets written: {homing_offsets}")

        # Step 2: ranges of motion.
        motors = list(bus.motors) if args.record_wrist_roll else [m for m in bus.motors if m != FULL_TURN_MOTOR]
        print(f"Recording for {args.duration:.0f} s: move {motors} through their entire range of motion...", flush=True)
        first = bus.sync_read("Present_Position", motors, normalize=False)
        mins, maxes = first.copy(), first.copy()
        for path in args.merge_ranges:
            for motor, (low, high) in json.loads(Path(path).read_text()).items():
                mins[motor] = min(mins[motor], low)
                maxes[motor] = max(maxes[motor], high)
            print(f"Merged ranges from {path}", flush=True)
        start = time.perf_counter()
        missed = 0
        while time.perf_counter() - start < args.duration:
            try:
                positions = bus.sync_read("Present_Position", motors, normalize=False, num_retry=2)
            except ConnectionError as e:
                # A missed packet now and then is fine; a silent bus is not.
                missed += 1
                print(f"  read failed ({missed}): {e}", flush=True)
                if missed > 10:
                    print("ABORT: the servos stopped answering. Nothing was written to the range limits.")
                    return 1
                time.sleep(0.1)
                continue
            missed = 0
            mins = {motor: min(value, mins[motor]) for motor, value in positions.items()}
            maxes = {motor: max(value, maxes[motor]) for motor, value in positions.items()}
            time.sleep(0.02)
        if not args.record_wrist_roll:
            mins[FULL_TURN_MOTOR], maxes[FULL_TURN_MOTOR] = 0, 4095
        save_path = (
            Path(args.save_ranges)
            if args.save_ranges
            else Path(__file__).parent / "logs" / f"{args.kind}_ranges_{time.strftime('%Y%m%d_%H%M%S')}.json"
        )
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps({motor: [int(mins[motor]), int(maxes[motor])] for motor in motors}, indent=2))
        print(f"Recorded ranges saved to {save_path}")

        calibration = {
            motor: MotorCalibration(
                id=m.id,
                drive_mode=0,
                homing_offset=int(homing_offsets[motor]),
                range_min=int(mins[motor]),
                range_max=int(maxes[motor]),
            )
            for motor, m in bus.motors.items()
        }
        if args.kind == "leader":
            # The SO-ARM 102 gripper is inverted, as in the `lerobot_robot_so_arm102` plugin.
            calibration["gripper"] = replace(calibration["gripper"], drive_mode=1)

        print("\n joint          | homing_offset | range_min | range_max | margin to middle pose")
        outside = []
        for motor, cal in calibration.items():
            middle = 2047  # present position of the middle pose, by definition of the half-turn homing
            low, high = middle - cal.range_min, cal.range_max - middle
            print(f" {motor:<13} | {cal.homing_offset:>13} | {cal.range_min:>9} | {cal.range_max:>9} | {low:>6} / {high:<6}")
            if (motor != FULL_TURN_MOTOR or args.record_wrist_roll) and (low < MIN_MARGIN or high < MIN_MARGIN):
                outside.append(motor)

        if outside:
            print(f"\nABORT: the middle pose is too close to an end of the recorded range for {outside}.")
            print("Only the homing offsets were written; repeat the calibration.")
            return 1

        bus.write_calibration(calibration)
        fpath = Path(CALIBRATION_DIRS[args.kind]) / f"{args.id}.json"
        fpath.parent.mkdir(parents=True, exist_ok=True)
        with open(fpath, "w") as f, draccus.config_type("json"):
            draccus.dump(calibration, f, indent=4)
        print(f"\nCalibration written to the servos and saved to {fpath}")
        print(f"  servos calibrated: {bus.is_calibrated}")
        return 0 if bus.is_calibrated else 1
    finally:
        bus.disconnect()


if __name__ == "__main__":
    sys.exit(main())
