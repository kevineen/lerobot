#!/usr/bin/env python
"""Read-only snapshot of the settings of the Feetech STS servos on a bus.

Records identity, limits, PID, protection and the present state of every servo, as a table and
as JSON. Take one before and one after a servo swap: `--diff` shows what changed, and the
reference servo's row is what `servo_register_copy.py` copies to a new servo.

Only PING / READ instructions are sent, so it is safe on a powered, idle arm or hand. The
settings are read once; the present state (position, load, temperature, voltage) three times,
keeping the middle reading. present_load is printed with its sign: negative is the servo
pulling against the load from the other side.

Usage:
    python servo_snapshot.py PORT [PORT ...]                # print and save under local_tools/logs/
    python servo_snapshot.py PORT --ids 1 2 3 4 5           # only these servos
    python servo_snapshot.py PORT --out local_tools/logs/before.json
    python servo_snapshot.py --diff local_tools/logs/before.json local_tools/logs/after.json
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from servo_common import (
    ARM_JOINTS,
    MODEL_NAMES,
    SNAPSHOT_REGISTERS,
    decode_load,
    describe_servos,
    format_register,
    open_rustypot,
    read_register,
)

DEFAULT_LOG_DIR = Path(__file__).resolve().parent / "logs"
#: The live state of a servo. It is read three times and the middle reading is kept: the STS
#: servos now and then answer with one wildly off value (the temperature, or a load past its
#: full scale).
PRESENT_REGISTERS = ("present_position", "present_load", "present_current", "present_temperature", "present_voltage")


def median_reading(reads: list[list], ids: list[int]) -> list:
    """Per servo the middle of its numeric readings; the first reading when none of them was."""
    out = []
    for k, _ in enumerate(ids):
        got = [read[k] if k < len(read) else None for read in reads]
        numbers = [v for v in got if isinstance(v, (int, float))]
        out.append(statistics.median(numbers) if numbers else got[0])
    return out


def take_snapshot(controller, ids: list[int]) -> dict[str, dict]:
    """{register: {"unit", "values": {id: value}}}. A register a servo does not answer is {"error"}."""
    snapshot = {}
    for name, unit in SNAPSHOT_REGISTERS:
        values = read_register(controller, name, ids)
        if not isinstance(values, list) or len(values) != len(ids):
            error = values if isinstance(values, dict) else {"error": f"unexpected answer {values!r}"}
            values = [error for _ in ids]
        elif name in PRESENT_REGISTERS:
            reads = [values, read_register(controller, name, ids), read_register(controller, name, ids)]
            values = median_reading(reads, ids)
        if name == "present_load":  # shown with its sign (the servo sends 1024 + |load| when negative)
            values = [decode_load(v) if isinstance(v, (int, float)) else v for v in values]
        snapshot[name] = {"unit": unit, "values": dict(zip(ids, values, strict=True))}
    return snapshot


def render_table(snapshot: dict[str, dict], ids: list[int]) -> str:
    models = snapshot["model_number"]["values"]
    lines = [" | ".join(["register".ljust(27), *[f"ID {i} ({MODEL_NAMES.get(models[i], '?')})".ljust(18) for i in ids]])]
    for name, unit in SNAPSHOT_REGISTERS:
        cells = [format_register(unit, snapshot[name]["values"][i]) for i in ids]
        lines.append(" | ".join([name.ljust(27), *[cell.ljust(18) for cell in cells]]).rstrip())
    return "\n".join(lines)


def servo_rows(snapshot: dict[str, dict], ids: list[int]) -> dict[str, dict]:
    """Same data, one dict per servo (the JSON layout)."""
    return {
        str(i): {
            "joint": ARM_JOINTS.get(i),
            "model": MODEL_NAMES.get(snapshot["model_number"]["values"][i]),
            **{name: snapshot[name]["values"][i] for name, _ in SNAPSHOT_REGISTERS},
        }
        for i in ids
    }


def _pretty(name: str, value) -> str:
    if isinstance(value, dict):
        return value.get("error", str(value))
    return format_register(dict(SNAPSHOT_REGISTERS).get(name, ""), value)


def diff_snapshots(old: dict, new: dict) -> list[str]:
    """Registers whose value differs, per servo id present in both files."""
    lines = []
    for sid, before in old.get("servos", {}).items():
        after = new.get("servos", {}).get(sid)
        if after is None:
            lines.append(f"ID {sid}: not in the new snapshot")
            continue
        for name, value in before.items():
            if name not in after or name in ("joint", "model"):
                continue
            other = after[name]
            same = value == other or (
                isinstance(value, (int, float)) and isinstance(other, (int, float)) and abs(value - other) < 1e-6
            )
            if not same:
                lines.append(f"ID {sid} ({before.get('joint') or '-'}).{name}: {_pretty(name, value)} -> {_pretty(name, other)}")
    return lines


def snapshot_port(controller, ids: list[int] | None, port: str, path: Path | None) -> None:
    found = controller.scan()
    print(f"\n=== {port} ===")
    if not found:
        print("  -> no servo answered at 1000000 baud (STS protocol)")
        return
    print(f"  {describe_servos(found)}")
    ids = sorted(found) if ids is None else [i for i in ids if i in found]
    snapshot = take_snapshot(controller, ids)
    print(render_table(snapshot, ids))
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "port": port,
                    "taken_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "servos": servo_rows(snapshot, ids),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"  -> saved {path}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ports", nargs="*", help='serial ports to read ("none" = skip)')
    ap.add_argument("--ids", type=int, nargs="+", help="only these servo IDs")
    ap.add_argument("--out", type=Path, help="where to save the JSON (default: local_tools/logs/servo_snapshot_<port>_<time>.json)")
    ap.add_argument("--diff", nargs=2, metavar=("OLD", "NEW"), type=Path, help="compare two saved snapshots and exit")
    args = ap.parse_args(argv)

    if args.diff:
        old, new = (json.loads(p.read_text(encoding="utf-8")) for p in args.diff)
        lines = diff_snapshots(old, new)
        print("\n".join(lines) if lines else "no differences")
        return 0

    if not args.ports:
        ap.error("give at least one PORT (or use --diff)")
    if args.out is not None and sum(port != "none" for port in args.ports) > 1:
        ap.error("--out names one file: give it with one PORT only")
    status = 0
    for port in args.ports:
        if port == "none":
            continue
        try:
            controller = open_rustypot(port)
        except Exception as e:  # noqa: BLE001
            print(f"\n=== {port}: ERROR {type(e).__name__}: {e} ===", file=sys.stderr)
            status = 1
            continue
        try:
            out = args.out
            if out is None:
                out = DEFAULT_LOG_DIR / f"servo_snapshot_{Path(port).name}_{time.strftime('%Y%m%d_%H%M%S')}.json"
            snapshot_port(controller, args.ids, port, out)
        finally:
            controller.close()
    return status


if __name__ == "__main__":
    sys.exit(main())
