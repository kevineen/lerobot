#!/usr/bin/env python
"""Copy the tuning registers (PID, dead zone, protection, limits) from one servo to others.

For a servo that was just fitted: its EEPROM still holds factory values, while the reference
servo next to it carries the settings the arm was tuned with. For the SO-102 wrist swap the
reference is servo 3 (elbow, STS3250) and the targets are servos 4 and 5.

By default this only READS and prints the differences (dry run). `--write` writes the registers.

Copied: servo_common.TUNING_REGISTERS.
NOT copied: ID, baud rate, position limits and homing offset. They are per servo - calibrate
afterwards (`calibrate_arm.py`). Torque must be off. Some settings only take effect after a
power cycle: cycle the arm and confirm with
`servo_snapshot.py PORT --diff before.json after.json`.

Usage:
    python servo_register_copy.py PORT --ref 3 --targets 4 5              # dry run
    python servo_register_copy.py PORT --ref 3 --targets 4 5 --write      # writes EEPROM
    python servo_register_copy.py PORT --ref 3 --targets 4 5 --registers p_coefficient,d_coefficient
"""

import argparse
import sys

from servo_common import MODEL_NAMES, TUNING_REGISTERS, describe_servos, open_rustypot, read_register

CELL = 18


def read_settings(controller, ids: list[int], registers: list[str]) -> dict[int, dict[str, object]]:
    """{id: {register: value}} (or {"error"}) per servo."""
    return {i: {name: read_register(controller, name, [i])[0] for name in registers} for i in ids}


def plan_copy(found: dict[int, int], ref: int, targets: list[int], allow_model_mismatch: bool) -> list[str]:
    """Problems that stop the copy before anything is written."""
    problems = []
    if ref not in found:
        problems.append(f"reference servo {ref} does not answer")
    missing = [t for t in targets if t not in found]
    if missing:
        problems.append(f"target servo(s) {missing} do not answer")
    if ref in targets:
        problems.append("the reference cannot be a target")
    if ref in found and not allow_model_mismatch:
        others = [t for t in targets if t in found and found[t] != found[ref]]
        if others:
            names = ", ".join(f"{t} ({MODEL_NAMES.get(found[t], 'unknown')})" for t in others)
            problems.append(
                f"model differs from the reference {ref} ({MODEL_NAMES.get(found[ref], 'unknown')}): {names}"
                " - pass --allow-model-mismatch to copy anyway"
            )
    return problems


def render_table(registers, ref_settings, target_settings, ref: int, targets: list[int]) -> str:
    header = ["register".ljust(28), f"ref ID {ref}".ljust(CELL)]
    lines = [" | ".join([*header, *[f"ID {t}".ljust(CELL) for t in targets]])]
    for name in registers:
        differs = [target_settings[t][name] != ref_settings[name] for t in targets]
        cells = [str(target_settings[t][name]) + (" *" if d else "") for t, d in zip(targets, differs, strict=True)]
        lines.append(" | ".join([name.ljust(28), str(ref_settings[name]).ljust(CELL), *[c.ljust(CELL) for c in cells]]).rstrip())
    lines.append("(* = differs from the reference)")
    return "\n".join(lines)


def write_settings(controller, targets: list[int], registers: list[str], ref_settings) -> list[str]:
    """Write every register to every target. Returns the failures (empty when all went through)."""
    failures = []
    for target in targets:
        for name in registers:
            value = ref_settings[name]
            if isinstance(value, dict):
                failures.append(f"ID {target}.{name}: reference value unreadable, skipped")
                continue
            try:
                getattr(controller, f"sync_write_{name}")([target], [value])
            except Exception as e:  # noqa: BLE001
                failures.append(f"ID {target}.{name}: {type(e).__name__}: {e}")
    return failures


def copy_registers(controller, ref: int, targets: list[int], registers: list[str], *, write: bool, allow_model_mismatch: bool) -> int:
    """The whole job on an open controller. Returns the exit code."""
    found = controller.scan()
    print(f"  {describe_servos(found)}")
    problems = plan_copy(found, ref, targets, allow_model_mismatch)
    if problems:
        print("\n".join(problems))
        return 2
    targets = [t for t in targets if t in found]
    if any(read_register(controller, "torque_enable", [ref, *targets])):
        print("torque is on for a servo involved - switch it off first")
        return 2
    ref_settings = read_settings(controller, [ref], registers)[ref]
    target_settings = read_settings(controller, targets, registers)
    print(render_table(registers, ref_settings, target_settings, ref, targets))
    if not write:
        print("\ndry run: nothing was written. Add --write to copy the registers.")
        return 0
    failures = write_settings(controller, targets, registers, ref_settings)
    after = read_settings(controller, targets, registers)
    for target in targets:
        wrong = [name for name in registers if after[target][name] != ref_settings[name]]
        verdict = "matches the reference" if not wrong else "DIFFERS for " + ", ".join(wrong)
        print(f"ID {target}: read-back {verdict}")
    if failures:
        print("\n".join(failures))
        return 1
    print("\ncycle the power, then compare snapshots: servo_snapshot.py PORT --diff before.json after.json")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("port")
    ap.add_argument("--ref", type=int, default=3, help="servo to copy from (default: 3 = elbow, STS3250)")
    ap.add_argument("--targets", type=int, nargs="+", default=[4, 5], help="servos to copy to (default: 4 5)")
    ap.add_argument("--registers", help=f"comma separated (default: {','.join(TUNING_REGISTERS)})")
    ap.add_argument("--allow-model-mismatch", action="store_true")
    ap.add_argument("--write", action="store_true", help="write to the targets (default: dry run)")
    args = ap.parse_args(argv)

    registers = args.registers.split(",") if args.registers else list(TUNING_REGISTERS)
    if args.write and not sys.stdin.isatty():
        print("--write needs an interactive terminal")
        return 2
    if args.write:
        targets = [t for t in args.targets if t != args.ref]
        reply = input(f"write {len(registers)} registers to servo(s) {targets}? type 'yes': ")
        if reply.strip().lower() != "yes":
            print("cancelled")
            return 0
    controller = open_rustypot(args.port)
    try:
        return copy_registers(
            controller, args.ref, args.targets, registers, write=args.write, allow_model_mismatch=args.allow_model_mismatch
        )
    finally:
        controller.close()


if __name__ == "__main__":
    sys.exit(main())
