#!/usr/bin/env python
"""Shared pieces of the servo tools: what the STS bus offers and the units its registers use.

The tools reach the servos through the same few rustypot methods (`Sts3215PyController`), and the
simulator of `arm_load_log.py` and the fakes in the tests expose exactly these as well:

    scan()                                      -> {id: model_number}
    sync_read_<register>(ids)                   -> list, one value per id
    sync_write_<register>(ids, values)
    sync_read_present_position(ids)             -> radians (signed, zero = calibrated middle)
    sync_read_present_load(ids)                 -> 0..1023, or 1024 + |load| for a negative load
    sync_write_goal_position(ids, radians)
    sync_read_torque_enable / sync_write_torque_enable(ids, flags)   flags are real bools
    close()

Positions are handled in radians everywhere, as rustypot hands them out: (raw counter - 2048)
counts, wrapped at +-180 deg. With `calibrate_arm.py` (half-turn homing) 0 is the pose the arm
was put in while it was calibrated, so the ranges are not symmetric: on this arm shoulder_pan
runs -172..+180 deg and wrist_roll -180..+180 deg, right up to the wrap.
"""

import math

#: model_number -> name (as `probe_ports.py` prints them)
MODEL_NAMES = {
    777: "sts3215",
    2825: "sts3250",
    2057: "sts3235",
    521: "sts3032",
    11272: "sm8512bl",
    1284: "scs0009",
}

#: SO-102 follower, IDs 1-6 (ID 6 is removed when a hand is fitted)
ARM_JOINTS = {
    1: "shoulder_pan",
    2: "shoulder_lift",
    3: "elbow_flex",
    4: "wrist_flex",
    5: "wrist_roll",
    6: "gripper",
}

#: |present_load| at the torque limit. The servo sends the load as a sign-magnitude: a negative
#: load reads 1024 + |load|. (Read on the real arm: 1040 with no current drawn, i.e. -16.)
#: `decode_load` puts the sign back; never take 1024 for a positive reading.
LOAD_FULL_SCALE = 1024

#: Tuning registers kept in EEPROM. `servo_register_copy.py` copies these from a reference servo.
#: ID, baud rate, position limits and homing offset are per servo and are never copied.
TUNING_REGISTERS = (
    "p_coefficient",
    "i_coefficient",
    "d_coefficient",
    "cw_dead_zone",
    "ccw_dead_zone",
    "protective_torque",
    "protection_time",
    "overload_torque",
    "protection_current",
    "over_current_protection_time",
    "max_temperature_limit",
    "max_torque_limit",
)

#: Registers `servo_snapshot.py` records, each with its display unit ("deg", "volt" = 0.1 V steps,
#: "" = as is).
SNAPSHOT_REGISTERS = (
    ("model_number", ""),
    ("firmware_major_version", ""),
    ("firmware_minor_version", ""),
    ("baud_rate", ""),
    ("operating_mode", ""),
    ("min_position_limit", "deg"),
    ("max_position_limit", "deg"),
    ("homing_offset", "deg"),
    ("torque_enable", ""),
    ("torque_limit", ""),
    ("max_torque_limit", ""),
    ("p_coefficient", ""),
    ("i_coefficient", ""),
    ("d_coefficient", ""),
    ("cw_dead_zone", ""),
    ("ccw_dead_zone", ""),
    ("minimum_startup_force", ""),
    ("protective_torque", ""),
    ("protection_time", ""),
    ("overload_torque", ""),
    ("protection_current", ""),
    ("over_current_protection_time", ""),
    ("max_temperature_limit", ""),
    ("min_voltage_limit", "volt"),
    ("max_voltage_limit", "volt"),
    ("acceleration", ""),
    ("present_position", "deg"),
    ("present_load", ""),
    ("present_current", ""),
    ("present_temperature", ""),
    ("present_voltage", "volt"),
)


def rad2deg(value: float) -> float:
    return math.degrees(float(value))


def deg2rad(value: float) -> float:
    return math.radians(float(value))


def decode_load(value: float) -> float:
    """present_load with its sign put back (a value over 1023 is 1024 + |load|). nan stays nan."""
    return 1024 - value if value > 1023 else value


def load_percent(value: float) -> float:
    return 100.0 * abs(decode_load(float(value))) / LOAD_FULL_SCALE


def open_rustypot(port: str, baudrate: int = 1_000_000):
    from rustypot import Sts3215PyController

    return Sts3215PyController(serial_port=port, baudrate=baudrate, timeout=0.5)


def read_register(controller, name: str, ids: list[int]) -> list:
    """`sync_read_<name>(ids)`. A read that fails gives {"error": ...} for every servo."""
    try:
        return list(getattr(controller, f"sync_read_{name}")(ids))
    except Exception as e:  # noqa: BLE001
        return [{"error": f"{type(e).__name__}: {e}"} for _ in ids]


def format_register(unit: str, value) -> str:
    """One register value for the tables ("deg", "volt" = 0.1 V steps, "" = as is)."""
    if value is None:
        return "-"
    if unit == "deg":
        return f"{rad2deg(value):.1f}"
    if unit == "volt":
        return f"{float(value) / 10:.1f}"
    return str(value)


def describe_servos(found: dict[int, int]) -> str:
    ids = sorted(found)
    return ", ".join(f"ID {i}: {found[i]} ({MODEL_NAMES.get(found[i], 'unknown')})" for i in ids)
