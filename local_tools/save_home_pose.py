#!/usr/bin/env python
"""Record the arm's present pose as the home pose (local_tools/config/home_pose.json), torque off.

The robot console's --auto-home glides there after every torque ON, tweezer_trial.py returns there, and
floor_limits.py grows the floor-safe range from it. The counts are raw, in the servos' homing frame: record
the pose again after every re-homing (calibrate_arm.py).

By hand, torque off, place the arm in the raised pose (hand in the air, fingertips well above the table),
keep it there and run this. Present_Position is averaged over about a second; only the file is written,
never the servos. The previous file is kept as local_tools/logs/home_pose_backup_<time>.json.

Usage:
    python save_home_pose.py PORT [--config local_tools/config/home_pose.json] [--note "..."] [--yes]
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
READINGS = 20
MAX_SPREAD = 60  # raw counts (~5 deg) the arm may move over the readings


def summarize(samples):
    """(mean pose, spread) per joint over the readings."""
    joints = list(samples[0])
    pose = {j: int(round(sum(s[j] for s in samples) / len(samples))) for j in joints}
    spread = {j: int(max(s[j] for s in samples) - min(s[j] for s in samples)) for j in joints}
    return pose, spread


def main():
    from lerobot.motors import MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
    from lerobot.motors.so_arm102 import so102_motors

    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("port")
    ap.add_argument("--config", default=str(here / "config" / "home_pose.json"))
    ap.add_argument("--note", default="", help="a line to keep with the pose (what the pose is for)")
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    args = ap.parse_args()

    bus = FeetechMotorsBus(
        port=args.port, motors=so102_motors(MotorNormMode.DEGREES, with_gripper=False), calibration=None
    )
    bus.connect()
    try:
        samples = []
        while len(samples) < READINGS:
            samples.append(bus.sync_read("Present_Position", normalize=False, num_retry=2))
            time.sleep(0.05)
        torque = bus.sync_read("Torque_Enable", normalize=False, num_retry=2)
        homing = {m: int(bus.read("Homing_Offset", m, normalize=False)) for m in bus.motors}
    finally:
        bus.disconnect(disable_torque=False)
    pose, spread = summarize(samples)

    print(f" {'joint':<13} | {'raw':>6} | {'spread':>6} | homing_offset")
    for joint in ARM_JOINTS:
        print(f" {joint:<13} | {pose[joint]:>6} | {spread[joint]:>6} | {homing[joint]:>13}")
    if any(torque.values()):
        print("\nABORT: torque is ON. Nothing was written.")
        return 1
    if max(spread.values()) > MAX_SPREAD:
        print(f"\nABORT: the arm moved more than {MAX_SPREAD} counts while reading. Hold it in place and run again.")
        return 1

    target = Path(args.config)
    if not args.yes and sys.stdin.isatty():
        if input("Save this as the home pose? [y/N] ").strip().lower() != "y":
            print("Not saved.")
            return 1
    if target.is_file():
        backup = here / "logs" / f"home_pose_backup_{time.strftime('%Y%m%d_%H%M%S')}.json"
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target, backup)
        print(f"Previous file kept as {backup}")
    data = {
        "comment": "Home pose, raw counts in the servos' homed frame. The console's --auto-home glides here, "
        "tweezer_trial.py returns here and floor_limits.py starts from here. Re-record after every re-homing.",
        "recorded": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source": "local_tools/save_home_pose.py",
        **pose,
        "homing_offsets": homing,
        "note": args.note,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(target)
    print(f"Home pose saved to {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
