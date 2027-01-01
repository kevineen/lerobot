#!/usr/bin/env python
"""Shift the wrist-roll's zero (its homing offset) so its usable range lies inside one turn of raw counts.

Why (2027-01-01): a Feetech servo's position loop is linear in 0..4095, so no software can move the
roll across raw 0/4095 (the console holds such targets: 「roll を遠回りで回す」). That wrap point sat
7 deg left of the console home (roll 82): the right slider had 128 deg of travel (up to the hand's
mechanical stop near raw 3050), the left slider 7 — and the level-palm pose lies to the left of the
home. Shifting the zero by `--shift` counts moves every raw reading up by that amount,
new = (old + shift) mod 4096, and the wrap point to where old raw was -shift: with it placed in the
roll's dead zone (between its two stops) the slider covers the whole usable range without a wrap.

    python local_tools/roll_zero.py --shift 1009            # the plan only: reads the servo, writes nothing
    python local_tools/roll_zero.py --shift 1009 --write    # servo EEPROM, calibration JSON, the pose files

Run with the console stopped, the arm folded on the table, torque OFF (the tool checks both). The
hand does not move when the offset is written — with the torque off only the numbers change. The
calibration file gets a backup in local_tools/logs/ first. What follows by itself: the console's
FK (the counts->angle table is moved into the calibration's homing frame when it is loaded) and the
hand teleop. What does not: every raw count of the roll written in notes, ledgers and sim2rl's
constants is in the old frame — add `shift`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import socket
import sys
import time
from pathlib import Path

LOCAL_TOOLS_DIR = Path(__file__).resolve().parent
LOG_DIR = LOCAL_TOOLS_DIR / "logs"
POSE_FILES = {
    "home": LOCAL_TOOLS_DIR / "config" / "home_pose.json",
    "park": LOCAL_TOOLS_DIR / "config" / "park_pose.json",
}
LIMITS_FILE = LOCAL_TOOLS_DIR / "config" / "joint_limits.json"
ROLL = "wrist_roll"
#: the roll's calibration range: one full turn, raw = (norm + 100) / 200 * 4095
ROLL_RANGE = (0, 4095)
#: how far inside the measured stops the soft limits go (the user's own choice on 2027-01-01: a max of
#: raw 2977 against the first contact at 3001)
STOP_MARGIN = 24
COUNTS = 4096
DEFAULT_ARM_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B91028541-if00"
#: the Feetech Homing_Offset register is a 12-bit signed value
HOMING_LIMIT = 2047


def shifted(raw: int, shift: int) -> int:
    """A raw count of the old zero in the new one: new = (old + shift) mod 4096."""
    return (int(raw) + int(shift)) % COUNTS


def new_homing(old_homing: int, shift: int) -> int:
    """Present_Position = Actual_Position - Homing_Offset: a reading that goes up by `shift` needs
    the offset down by `shift`."""
    return int(old_homing) - int(shift)


def calibration_path(calib_id: str) -> Path:
    from lerobot.utils.constants import HF_LEROBOT_CALIBRATION, ROBOTS

    return Path(HF_LEROBOT_CALIBRATION) / ROBOTS / "so102_amazing_hand" / f"{calib_id}.json"


def console_running(port: int = 8791, host: str = "127.0.0.1") -> bool:
    """True while something listens on the console's port (the console holds the arm's port)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        return probe.connect_ex((host, port)) == 0


def update_pose_file(path: Path, shift: int, homing: int) -> dict:
    """Move a console pose file (home / park) into the new zero: the roll's raw count, the recorded
    homing offsets and the ruler record's raw counts. The caller has checked that the file's
    recorded homing offset of the roll is the old one. Returns the entry to write."""
    entry = json.loads(path.read_text(encoding="utf-8"))
    entry[ROLL] = shifted(entry[ROLL], shift)
    if "homing_offsets" in entry:
        entry["homing_offsets"][ROLL] = homing
    measured = entry.get("measured") or {}
    if isinstance(measured.get("raw_counts"), dict) and ROLL in measured["raw_counts"]:
        measured["raw_counts"][ROLL] = shifted(measured["raw_counts"][ROLL], shift)
    entry["roll_zero_shift"] = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "shift": int(shift),
        "note": "local_tools/roll_zero.py: the roll's raw counts moved by shift (mod 4096)",
    }
    return entry


def raw_to_norm(raw: int) -> float:
    lo, hi = ROLL_RANGE
    return (int(raw) - lo) / (hi - lo) * 200.0 - 100.0


def norm_to_raw(value: float) -> int:
    lo, hi = ROLL_RANGE
    return int(round((float(value) + 100.0) / 200.0 * (hi - lo) + lo)) % COUNTS


def protective_limits(left_stop: int, right_stop: int, shift: int) -> dict:
    """The roll's soft limits `STOP_MARGIN` inside the measured stops, in the new zero: the slider then
    ends before the wrist mount touches the servo case's stopper on either side."""
    low, high = shifted(left_stop + STOP_MARGIN, shift), shifted(right_stop - STOP_MARGIN, shift)
    return {
        "min": round(raw_to_norm(low), 2),
        "max": round(raw_to_norm(high), 2),
        "raw_min": low,
        "raw_max": high,
    }


def shift_limits_entry(entry: dict, shift: int) -> dict:
    """An existing soft-limit entry of the roll moved into the new zero (both ends and their raw counts)."""
    out = dict(entry)
    for key, raw_key in (("min", "raw_min"), ("max", "raw_max")):
        raw = entry.get(raw_key)
        raw = norm_to_raw(entry[key]) if raw is None else int(raw)
        out[key] = round(raw_to_norm(shifted(raw, shift)), 2)
        out[raw_key] = shifted(raw, shift)
    return out


def update_limits_file(path: Path, shift: int, entry: dict) -> dict:
    """Put the roll's entry into `joint_limits.json` (the console's soft limits). Returns the payload to
    write; the other joints stay as they are."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.setdefault("limits", {})[ROLL] = entry
    payload["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    payload["roll_zero_shift"] = {
        "date": payload["updated"],
        "shift": int(shift),
        "note": "local_tools/roll_zero.py",
    }
    return payload


def describe(shift: int, marks: dict, homing_old: int, homing_new: int) -> None:
    print(
        f"\nroll zero shift: {shift:+d} counts ({shift / COUNTS * 360:+.1f} deg)   "
        f"homing offset {homing_old} -> {homing_new}"
    )
    print("  raw count                       old -> new")
    for name, raw in marks.items():
        print(f"  {name:<30} {int(raw):5d} -> {shifted(raw, shift):5d}")
    wrap = (0 - shift) % COUNTS
    print(f"  {'the wrap point (0/4095) is now at (old raw)':<30} {wrap:5d}")
    print(f"  {'slider left end,  raw 0   (old raw)':<30} {wrap:5d}")
    print(f"  {'slider right end, raw 4095 (old raw)':<30} {(wrap - 1) % COUNTS:5d}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--shift", type=int, required=True, help="counts to move every roll raw reading up by (mod 4096)"
    )
    ap.add_argument(
        "--write", action="store_true", help="write the servo EEPROM and the files (default: plan only)"
    )
    ap.add_argument("--arm-port", default=DEFAULT_ARM_PORT)
    ap.add_argument(
        "--id", default="amazing_hand_follower", help="calibration file: robots/so102_amazing_hand/<id>.json"
    )
    ap.add_argument(
        "--right-stop",
        type=int,
        default=None,
        help="old raw of the roll's stop toward increasing counts (printout)",
    )
    ap.add_argument(
        "--left-reach",
        type=int,
        default=None,
        help="old raw of the furthest point toward decreasing counts (printout)",
    )
    return ap.parse_args(argv)


def open_bus(arm_port: str):
    """The arm's bus, calibration unset: raw register access only (`calibration=None`)."""
    from lerobot.motors import MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
    from lerobot.motors.so_arm102 import so102_motors

    return FeetechMotorsBus(
        port=arm_port, motors=so102_motors(MotorNormMode.DEGREES, with_gripper=False), calibration=None
    )


def main(argv=None) -> int:
    args = parse_args(argv)
    shift = ((args.shift + COUNTS // 2) % COUNTS) - COUNTS // 2  # -2048..2047: never more than half a turn
    if args.shift != shift:
        print(f"--shift {args.shift} folded to {shift:+d}")

    calib_path = calibration_path(args.id)
    calib = json.loads(calib_path.read_text(encoding="utf-8"))
    if console_running():
        print("ABORT: the console (:8791) is running — stop it first (it holds the arm's port).")
        return 1
    bus = open_bus(args.arm_port)
    bus.connect()
    try:
        bus.disable_torque()  # torque off, EEPROM unlocked
        live = bus.read_calibration()[ROLL]
        present_before = int(bus.read("Present_Position", ROLL, normalize=False))
        homing_old = int(live.homing_offset)
        if homing_old != int(calib[ROLL]["homing_offset"]):
            print(
                f"ABORT: the servo's homing offset ({homing_old}) and the calibration file's "
                f"({calib[ROLL]['homing_offset']}) differ — fix that first."
            )
            return 1
        homing_new = new_homing(homing_old, shift)
        if abs(homing_new) > HOMING_LIMIT:
            print(
                f"ABORT: the new homing offset {homing_new} is outside +-{HOMING_LIMIT} "
                "(12-bit signed register)."
            )
            return 1
        poses = {
            name: json.loads(path.read_text(encoding="utf-8"))
            for name, path in POSE_FILES.items()
            if path.is_file()
        }
        for name, entry in poses.items():
            recorded = int(entry.get("homing_offsets", {}).get(ROLL, homing_old))
            if recorded != homing_old:
                print(
                    f"ABORT: {POSE_FILES[name].name} records homing offset {recorded} for the roll, "
                    "the servo has "
                    f"{homing_old} — re-save or fix it first."
                )
                return 1
        marks = {"present (folded, torque off)": present_before}
        marks.update({f"{name} pose ({POSE_FILES[name].name})": entry[ROLL] for name, entry in poses.items()})
        if args.right_stop is not None:
            marks["mechanical stop, increasing"] = args.right_stop
        if args.left_reach is not None:
            marks["mechanical stop, decreasing"] = args.left_reach
        describe(shift, marks, homing_old, homing_new)
        # the console's soft limits of the roll: 24 counts inside the measured stops when both are known,
        # else the existing ends moved along
        stops = (args.left_reach, args.right_stop) if None not in (args.left_reach, args.right_stop) else None
        limits_entry = None
        if LIMITS_FILE.is_file():
            current = json.loads(LIMITS_FILE.read_text(encoding="utf-8")).get("limits", {}).get(ROLL, {})
            limits_entry = protective_limits(*stops, shift) if stops else shift_limits_entry(current, shift)
        print(
            "\nsoft limits of the roll (joint_limits.json): "
            + (
                f"min {limits_entry['min']} (raw {limits_entry['raw_min']}), max {limits_entry['max']} "
                f"(raw {limits_entry['raw_max']})"
                + (
                    f"  = the measured stops +-{STOP_MARGIN} counts"
                    if stops
                    else "  = the existing ends moved"
                )
                if limits_entry is not None
                else "no joint_limits.json — set them in the console (可動域の数値編集)"
            )
        )
        if not LIMITS_FILE.is_file() and stops:
            suggested = protective_limits(*stops, shift)
            print(f"  suggested: min {suggested['min']}, max {suggested['max']}")
        if not args.write:
            print(
                "\nplan only. Add --write to apply (console stopped, arm folded on the table, torque OFF): "
                "servo EEPROM, calibration JSON, pose files"
                + (", joint_limits.json" if limits_entry is not None else "")
                + "."
            )
            return 0
        if input("\n  'YES' と入力すると書き込みます (腕は脱力したまま): ").strip() != "YES":
            print("aborted")
            return 1
        bus.write_calibration({ROLL: dataclasses.replace(live, homing_offset=homing_new)}, cache=False)
        readback = int(bus.read_calibration()[ROLL].homing_offset)
        present_after = int(bus.read("Present_Position", ROLL, normalize=False))
        moved = (present_after - shifted(present_before, shift)) % COUNTS
        moved = min(moved, COUNTS - moved)
        if readback != homing_new:
            print(
                f"FAILED: read-back homing offset {readback}, wanted {homing_new}. "
                "The files were not touched."
            )
            return 1
        print(
            f"\nservo: homing offset {readback} verified; roll raw {present_before} -> {present_after} "
            f"(expected {shifted(present_before, shift)}; the limp hand may drift a few counts: "
            f"off by {moved})"
        )
        if moved > 40:
            print(
                "ABORT: the roll moved more than 40 counts while limp — the files were NOT updated "
                "(see the docstring)."
            )
            return 1
    finally:
        bus.disconnect()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    backup = LOG_DIR / f"calibration_backup_{time.strftime('%Y%m%d_%H%M%S')}.json"
    shutil.copy2(calib_path, backup)
    calib[ROLL]["homing_offset"] = homing_new
    calib_path.write_text(json.dumps(calib, indent=4) + "\n", encoding="utf-8")
    written = []
    for name, path in POSE_FILES.items():
        if path.is_file():
            path.write_text(
                json.dumps(update_pose_file(path, shift, homing_new), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            written.append(path.name)
    if limits_entry is not None:
        LIMITS_FILE.write_text(
            json.dumps(update_limits_file(LIMITS_FILE, shift, limits_entry), indent=2, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )
        written.append(LIMITS_FILE.name)
    print(f"files: {calib_path} (backup {backup}), {', '.join(written)}")
    print(
        "next: start the console, torque ON, 「ホームへ移動」 — the roll goes to its new raw count; "
        "check the ruler readout."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
