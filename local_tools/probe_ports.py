#!/usr/bin/env python
"""Read-only probe of Feetech STS bus(es) through rustypot.

Scans each serial port for servos (IDs and model numbers) and reads their identity, limits and
state. Only PING / READ instructions are sent, so it is safe on a powered, idle arm or hand.

Usage:
    python probe_ports.py PORT [PORT ...]
"""

import argparse
import sys

import numpy as np
from rustypot import Sts3215PyController

MODEL_NAMES = {
    777: "sts3215",
    2825: "sts3250",
    2057: "sts3235",
    521: "sts3032",
    11272: "sm8512bl",
    1284: "scs0009",
}

READS = [
    ("firmware", lambda c, ids: list(zip(c.sync_read_firmware_major_version(ids), c.sync_read_firmware_minor_version(ids)))),
    ("baud_idx", lambda c, ids: c.sync_read_baud_rate(ids)),
    ("torque", lambda c, ids: c.sync_read_torque_enable(ids)),
    ("homing_deg", lambda c, ids: np.round(np.rad2deg(np.asarray(c.sync_read_homing_offset(ids), dtype=float)), 1).tolist()),
    (
        "limits_deg",
        lambda c, ids: [
            (round(np.rad2deg(lo), 1), round(np.rad2deg(hi), 1))
            for lo, hi in zip(c.sync_read_min_position_limit(ids), c.sync_read_max_position_limit(ids))
        ],
    ),
    ("position_deg", lambda c, ids: np.round(np.rad2deg(np.asarray(c.sync_read_present_position(ids), dtype=float)), 1).tolist()),
    ("voltage_0.1V", lambda c, ids: c.sync_read_present_voltage(ids)),
    ("temperature_C", lambda c, ids: c.sync_read_present_temperature(ids)),
]


def probe_port(port):
    c = Sts3215PyController(serial_port=port, baudrate=1_000_000, timeout=0.5)
    try:
        found = c.scan()
        print(f"\n=== {port} ===")
        if not found:
            print("  -> no servo answered at 1000000 baud (STS protocol)")
            return
        ids = sorted(found)
        for sid in ids:
            model = found[sid]
            print(f"  ID {sid:>2}: model {model} ({MODEL_NAMES.get(model, 'unknown')})")
        print(f"  -> {len(ids)} servo(s): {ids}")
        for label, read in READS:
            try:
                print(f"  {label:<13} {read(c, ids)}")
            except Exception as e:  # noqa: BLE001
                print(f"  {label:<13} ERROR {type(e).__name__}: {e}")
    finally:
        c.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ports", nargs="+")
    args = ap.parse_args()
    status = 0
    for port in args.ports:
        try:
            probe_port(port)
        except Exception as e:  # noqa: BLE001
            print(f"\n=== {port}: ERROR {type(e).__name__}: {e} ===", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
