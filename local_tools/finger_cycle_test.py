#!/usr/bin/env python
"""Bean-pick rehearsal: reach forward, lower to the very bottom, raise to the very top,
cycling the fingers (open/close AND a two-finger pinch) at every pose.

The rehearsal for picking beans with the AmazingHand: the arm moves through the three
poses of a pick (reach forward, lower to the base bottom, raise as high as possible
while stretched out) and at each pose the fingers do --cycles rounds of

    open/close  all 8 servos, middle +- --open-angle / --close-angle (defaults 20/40 deg;
                the full demo angles 30/80 make the thumb hit the index finger)
    pinch       the index pair (ID 1, 2) and the thumb pair (ID 7, 8) only; closing to
                --pinch-index / --pinch-thumb deg from the middle (defaults 40/40).
                A few degrees of shortfall on the pinch step usually just means the tips
                are touching, so the pinch tolerance is looser (15 deg) than the 8 deg
                of the open/close cycles.

Poses (offsets in deg chained off the home pose of --home-file; up directions are
lift + / elbow + / wrist -). The front pose was shaped interactively with the user on
2026-12-12 (lift -163 / elbow +136 / wrist +76 reads as "reach as far forward as
possible without going too low"):
    front:  elbow += --front-elbow (136), lift += --front-lift (-163), wrist += --front-wrist (76)
    bottom: lift += --bottom-dlift (-20) from the front pose -- a shallow dip; contact stops it
    top:    lift -> its highest position (raised as high and as far back as it goes, elbow
            and wrist held at the front values)

Carry mode (--carry) skips the per-pose cycles and rehearses the pick itself --carry-cycles
times: descend front->bottom, close the pinch (index + thumb), carry up to the top with
the pinch held (sampling the grip error after every lift chunk -- a real bean would slip
if the grip opens mid-move), hold, release, and come back through home.

Every arm ramp freezes a joint that stops tracking its goal (contact with the table or
a limit) instead of pressing on. The arm sampler keeps logging load / error throughout,
so the CSV also shows how much the finger cycles wobble the arm.

Usage:
    python finger_cycle_test.py [PORT] [--home-file JSON] [--cycles 3] [--finger-pause 2.0]
                               [--front-elbow 45] [--open-angle 20] [--close-angle 40]
                               [--pinch-index 40] [--pinch-thumb 40]
    python finger_cycle_test.py --carry [--carry-cycles 2] [--carry-hold 2.0]
"""

import argparse
import csv
import json
import sys
import time

from lerobot.motors import MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus, OperatingMode
from lerobot.motors.so_arm102 import so102_motors

from arm_support_test import (
    Abort,
    CYCLE_S,
    DEFAULT_HAND_PORT,
    DEFAULT_PORT,
    HAND_CLOSE_SPEEDS,
    HAND_MAX_ERR_DEG,
    HAND_MIDDLE,
    HAND_OPEN_SPEED,
    JOINTS,
    LOG_DIR,
    RAISE_JOINTS,
    Sampler,
    Hand,
    clamp_goal,
    deg,
    deg2counts,
    rest,
)

STEP_COUNTS = 6  # per cycle -> <= ~10.6 deg/s
CONTACT_ERR = 30  # sustained tracking error while moving means the joint rests on something
CONTACT_CYCLES = 6
FINGER_FOUL_ERR = 6.0  # finger error this big while holding the middle means the hand digs
PINCH_SERVO_IDS = [1, 2, 7, 8]  # index pair + thumb pair
PINCH_MAX_ERR_DEG = 15.0  # a small shortfall on the pinch step is just the tips touching


def ramp_contact(bus, targets, goals, limits, sampler, phase):
    """Step toward targets; a joint that stops tracking is frozen where it is (contact)."""
    targets = {j: clamp_goal(j, targets[j], limits) for j in targets}
    for j, t in targets.items():
        if abs(t - goals[j]) > 1:
            print(f"  {j}: {goals[j]} -> {t} ({deg(t - goals[j]):+.1f} deg)")
    frozen = set()
    contact, prev_pos, stalls, done = {}, {}, {}, set()
    while True:
        send = {}
        for j, t in targets.items():
            if j in frozen or j in done:
                continue
            d = t - goals[j]
            if abs(d) <= 1:
                done.add(j)
                continue
            step = max(-STEP_COUNTS, min(STEP_COUNTS, d))  # never overshoot: a full step
            goals[j] += step  # past the target would oscillate forever
            send[j] = goals[j]
        if not send:
            break
        bus.sync_write("Goal_Position", send, normalize=False)
        pos, _ = sampler.cycle(phase, goals, prev_pos, True, stalls)
        for j in send:
            if abs(pos[j] - goals[j]) > CONTACT_ERR:
                contact[j] = contact.get(j, 0) + 1
                if contact[j] >= CONTACT_CYCLES:
                    frozen.add(j)
                    goals[j] = pos[j]  # hold where it is, stop pushing
                    print(f"  {j}: contact at {pos[j]}, not pushing further", flush=True)
            else:
                contact[j] = 0
        time.sleep(CYCLE_S)
    return goals


def staged_ramp(bus, targets, goals, limits, sampler, phase):
    """Big ascents climb in chunks: when the lift stalls under the extended arm's weight,
    fold the elbow a little (that brings the hand mass closer and cuts the gravity moment)
    and keep climbing. The contact freeze caps how far the hand dips while folding. If the
    height cannot be reached even fully folded, the achieved height is kept. Descents to
    the forward poses are proven safe as a direct simultaneous move and stay untouched."""
    lift_t = targets.get("shoulder_lift")
    others = {k: v for k, v in targets.items() if k != "shoulder_lift"}
    elbow_t = targets.get("elbow_flex", goals["elbow_flex"])
    if lift_t is None:
        return ramp_contact(bus, others, goals, limits, sampler, phase)
    if lift_t > goals["shoulder_lift"] + deg2counts(30):
        lift_t = clamp_goal("shoulder_lift", lift_t, limits)  # the margin cap is the ceiling
        fold_floor = min(elbow_t, goals["elbow_flex"]) - deg2counts(40)
        while goals["shoulder_lift"] < lift_t - 1:
            chunk = min(goals["shoulder_lift"] + deg2counts(45), lift_t)
            ramp_contact(bus, {"shoulder_lift": chunk}, goals, limits, sampler, phase + "_lift")
            if goals["shoulder_lift"] >= chunk - 1:
                continue  # the chunk climbed fine
            if goals["elbow_flex"] <= fold_floor + 1:
                break  # fully folded and still stuck: keep the achieved height
            nf = max(goals["elbow_flex"] - deg2counts(20), fold_floor)
            print(f"  lift stalled at {goals['shoulder_lift']} -- folding the elbow to {nf} to cut the load", flush=True)
            ramp_contact(bus, {"elbow_flex": nf}, goals, limits, sampler, phase + "_fold")
        final = dict(targets)
        if goals["shoulder_lift"] < lift_t - 1:
            final["shoulder_lift"] = goals["shoulder_lift"]  # keep the achieved height
        return ramp_contact(bus, final, goals, limits, sampler, phase)
    return ramp_contact(bus, targets, goals, limits, sampler, phase)


def finger_cycles(hand, n, pose_name, sampler, arm_goals, pause, flog, open_offs, close_offs):
    """n open/close rounds; every servo must reach its goal. Returns (ok, fail)."""
    ok = fail = 0
    for i in range(1, n + 1):
        fault = False
        for step, offs, speeds in (
            ("open", open_offs, [HAND_OPEN_SPEED] * 8),
            ("close", close_offs, HAND_CLOSE_SPEEDS),
        ):
            goals_deg = hand.go(offs, speeds)
            rest(sampler, arm_goals, pause, f"{pose_name}_{step}")
            errs = hand.errors_deg(goals_deg)
            worst = max(errs)
            flog.writerow([f"{time.perf_counter():.2f}", pose_name, i, step, f"{worst:.1f}"] + [f"{e:.1f}" for e in errs])
            if worst > HAND_MAX_ERR_DEG:
                fail += 1
                fault = True
                print(f"    cycle {i:>2} {step}: FAULT {worst:.1f} deg (ID {errs.index(worst) + 1})", flush=True)
                break
            ok += 1
            print(f"    cycle {i:>2} {step}: max err {worst:.1f} deg", flush=True)
        if fault:
            hand.go([0.0] * 8, [HAND_OPEN_SPEED] * 8)
            rest(sampler, arm_goals, 1.5, f"{pose_name}_back")
            print(f"    -> stopping this pose's cycles ({ok} OK / {fail} FAULT)", flush=True)
            break
    return ok, fail


def pinch_cycles(hand, n, pose_name, sampler, arm_goals, pause, flog, index_c, thumb_c):
    """n pinch/release rounds with the index and thumb pairs only. Returns (ok, fail)."""
    middle = [HAND_MIDDLE[i] for i in (0, 1, 6, 7)]
    pinch_goals = [middle[0] + index_c, middle[1] - index_c, middle[2] + thumb_c, middle[3] - thumb_c]
    speeds = [3.0, 3.0, 4.0, 4.0]
    ok = fail = 0
    for i in range(1, n + 1):
        fault = False
        for step, goals in (("pinch", pinch_goals), ("release", middle)):
            hand.go_servos(PINCH_SERVO_IDS, goals, speeds)
            rest(sampler, arm_goals, pause, f"{pose_name}_{step}")
            errs = hand.errors_ids(PINCH_SERVO_IDS, goals)
            worst = max(errs)
            row = [""] * 8
            for k, e in zip((0, 1, 6, 7), errs):
                row[k] = f"{e:.1f}"
            flog.writerow([f"{time.perf_counter():.2f}", pose_name, i, step, f"{worst:.1f}"] + row)
            if worst > PINCH_MAX_ERR_DEG:
                fail += 1
                fault = True
                print(f"    cycle {i:>2} {step}: FAULT {worst:.1f} deg (ID {PINCH_SERVO_IDS[errs.index(worst)]})", flush=True)
                break
            ok += 1
            print(f"    cycle {i:>2} {step}: max err {worst:.1f} deg", flush=True)
        if fault:
            hand.go_servos(PINCH_SERVO_IDS, middle, speeds)
            rest(sampler, arm_goals, 1.5, f"{pose_name}_back")
            print(f"    -> stopping this pose's pinch cycles ({ok} OK / {fail} FAULT)", flush=True)
            break
    return ok, fail


def descend_bottom_guarded(bus, pose_bottom, goals, limits, sampler, hand, fcsv, phase, finger_ref):
    """Lower toward the bottom pose in 6 deg lift steps with the elbow and wrist following
    proportionally (the proven simultaneous arc, just slower), and check the fingers after
    each step against finger_ref (the middle pose, or the tool-hold gap in --tool mode):
    they dig into the ground silently (the finger servos absorb it, so the arm joints
    never stall) and the finger error is the only signal. Stops -- and backs off one
    step -- at the first fouling, so the bottom pose ends at the lowest height where the
    fingers still clear the ground."""
    floor = clamp_goal("shoulder_lift", pose_bottom["shoulder_lift"], limits)
    joints = ("shoulder_lift", "elbow_flex", "wrist_flex")
    start = {j: goals[j] for j in joints}
    total = max(start["shoulder_lift"] - floor, 1)
    step = deg2counts(6)
    while goals["shoulder_lift"] > floor + 1:
        prev = {j: goals[j] for j in joints}
        nxt = max(goals["shoulder_lift"] - step, floor)
        ratio = (start["shoulder_lift"] - nxt) / total
        chunk = {
            "shoulder_lift": nxt,
            "elbow_flex": round(start["elbow_flex"] + ratio * (pose_bottom["elbow_flex"] - start["elbow_flex"])),
            "wrist_flex": round(start["wrist_flex"] + ratio * (pose_bottom["wrist_flex"] - start["wrist_flex"])),
        }
        ramp_contact(bus, chunk, goals, limits, sampler, phase + "_down")
        err = pinch_sample(hand, finger_ref, fcsv, phase, "clear")
        if err > FINGER_FOUL_ERR:
            print(f"  fingers fouling the ground ({err:.1f} deg) -- keeping the bottom at lift {prev['shoulder_lift']}", flush=True)
            ramp_contact(bus, prev, goals, limits, sampler, phase + "_back")
            break
    return goals


def pinch_sample(hand, pinch_goals, fcsv, pose, label):
    """Read the pinch servos, log one CSV row, return the worst error [deg]."""
    errs = hand.errors_ids(PINCH_SERVO_IDS, pinch_goals)
    row = [""] * 8
    for k, e in zip((0, 1, 6, 7), errs):
        row[k] = f"{e:.1f}"
    fcsv.writerow([f"{time.perf_counter():.2f}", pose, label, "", f"{max(errs):.1f}"] + row)
    return max(errs)


def carry_climb(bus, lift_t, goals, limits, sampler, hand, pinch_goals, fcsv, phase, fold_floor):
    """Raise lift in chunks, folding the elbow when the lift stalls, and sample the pinch
    error after every chunk (a real bean slips if the grip opens mid-move). Returns the
    worst grip error seen during the carry."""
    worst = 0.0
    while goals["shoulder_lift"] < lift_t - 1:
        chunk = min(goals["shoulder_lift"] + deg2counts(45), lift_t)
        ramp_contact(bus, {"shoulder_lift": chunk}, goals, limits, sampler, phase + "_lift")
        worst = max(worst, pinch_sample(hand, pinch_goals, fcsv, phase, "chunk"))
        if goals["shoulder_lift"] < chunk - 1:
            if goals["elbow_flex"] <= fold_floor + 1:
                break  # fully folded and still stuck: this is as high as the carry goes
            nf = max(goals["elbow_flex"] - deg2counts(20), fold_floor)
            ramp_contact(bus, {"elbow_flex": nf}, goals, limits, sampler, phase + "_fold")
    return worst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("port", nargs="?", default=DEFAULT_PORT)
    ap.add_argument("--home-file", default="local_tools/config/home_pose.json", metavar="JSON")
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--finger-pause", type=float, default=2.0, help="seconds per finger open/close step")
    ap.add_argument(
        "--open-angle",
        type=float,
        default=20.0,
        help="finger open offset from the middle [deg]; the demo 30 lets the thumb hit the index finger",
    )
    ap.add_argument(
        "--close-angle",
        type=float,
        default=40.0,
        help="finger close offset from the middle [deg]; the demo 80 lets the thumb hit the index finger",
    )
    ap.add_argument("--front-elbow", type=float, default=136.0, help="elbow deg up (extend) from home for the front pose")
    ap.add_argument(
        "--front-lift",
        type=float,
        default=-163.0,
        help="lift deg from home for the front pose (negative = forward-down tilt)",
    )
    ap.add_argument(
        "--front-wrist",
        type=float,
        default=76.0,
        help="wrist deg down from the middle for the front pose",
    )
    ap.add_argument(
        "--bottom-dlift",
        type=float,
        default=-20.0,
        help="lift deg delta from the front pose for the bottom pose (contact stops it)",
    )
    ap.add_argument(
        "--pinch-index",
        type=float,
        default=40.0,
        help="index-pair close angle from the middle [deg] used by the pinch cycles",
    )
    ap.add_argument(
        "--pinch-thumb",
        type=float,
        default=40.0,
        help="thumb-pair close angle from the middle [deg] used by the pinch cycles",
    )
    ap.add_argument("--carry", action="store_true", help="rehearse the pick: pinch at the bottom, carry up while pinched, release at the top")
    ap.add_argument("--carry-cycles", type=int, default=2)
    ap.add_argument("--carry-hold", type=float, default=2.0, help="seconds to hold the pinch at the top before releasing")
    ap.add_argument("--tool", action="store_true", help="index+thumb hold a tweezer/chopsticks; the pinch becomes the squeeze onto the tool")
    ap.add_argument(
        "--tool-hold-index",
        type=float,
        default=15.0,
        help="index-pair angle holding the tool [deg from the middle]",
    )
    ap.add_argument(
        "--tool-hold-thumb",
        type=float,
        default=15.0,
        help="thumb-pair angle holding the tool [deg from the middle]",
    )
    ap.add_argument(
        "--tool-mount",
        type=float,
        default=0.0,
        help="seconds of an open mount window at the start (insert the tool between the fingertips)",
    )
    ap.add_argument("--hand-port", default=DEFAULT_HAND_PORT)
    args = ap.parse_args()

    csv_path = LOG_DIR / f"finger_cycle_test_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    finger_csv_path = LOG_DIR / f"finger_cycles_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    bus = FeetechMotorsBus(
        port=args.port, motors=so102_motors(MotorNormMode.DEGREES, with_gripper=False), calibration=None
    )
    sampler = None
    hand = None
    flog = None
    home = start_pos = goals = limits = None
    status = 0
    results = {}
    carry_results = {}

    def lower_to_start():
        """Lower lift/elbow/wrist gently back to the start pose, freezing on contact."""
        if not (sampler and start_pos and goals and limits):
            return
        targets = {j: start_pos[j] for j in RAISE_JOINTS if abs(goals[j] - start_pos[j]) > 1}
        if not targets:
            return
        print("\nlowering to the start pose before cutting the torque ...", flush=True)
        try:
            staged_ramp(bus, targets, goals, limits, sampler, "rest")
            rest(sampler, goals, 1.0, "rest")
            print("  at the start pose -- safe to cut the torque", flush=True)
        except (Abort, ConnectionError, KeyboardInterrupt) as e:
            print(f"  lowering interrupted ({type(e).__name__}) -- dropping torque here", flush=True)

    try:
        bus.connect()
        was_torqued = any(bus.sync_read("Torque_Enable", normalize=False).values())
        pos = bus.sync_read("Present_Position", normalize=False)
        if was_torqued:
            bus.sync_write("Goal_Position", pos, normalize=False)
        bus.disable_torque()
        for motor in bus.motors:
            bus.write("Operating_Mode", motor, OperatingMode.POSITION.value)
        if was_torqued:
            pos = bus.sync_read("Present_Position", normalize=False)
            bus.sync_write("Goal_Position", pos, normalize=False)
            bus.enable_torque()
            print("torque was already on -- re-holding where the arm stands", flush=True)

        limits = {
            m: (bus.read("Min_Position_Limit", m, normalize=False), bus.read("Max_Position_Limit", m, normalize=False))
            for m in bus.motors
        }
        pos = bus.sync_read("Present_Position", normalize=False)
        print("start pose (deg): " + "  ".join(f"{j}={deg(pos[j]):+.1f}" for j in JOINTS), flush=True)
        start_pos = dict(pos)
        sampler = Sampler(bus, csv_path)
        flog = open(finger_csv_path, "w", newline="")
        fcsv = csv.writer(flog)
        fcsv.writerow(["t", "pose", "cycle", "step", "worst_deg"] + [f"err_id{i}" for i in range(1, 9)])
        print(f"logging to {csv_path} and {finger_csv_path}")

        if not was_torqued:
            print("torque ON in 3 s -- keep a hand near the arm ...", flush=True)
            for i in (3, 2, 1):
                time.sleep(1)
                print(f"  {i}", flush=True)
        goals = dict(pos)
        bus.sync_write("Goal_Position", goals, normalize=False)
        bus.enable_torque()

        # Home: the recorded good pose (absolute), so the rehearsal always starts the same way.
        with open(args.home_file) as f:
            recorded = json.load(f)
        print(f"\nhome: moving to the recorded pose in {args.home_file} ...", flush=True)
        targets = {j: int(recorded[j]) for j in RAISE_JOINTS}
        goals = staged_ramp(bus, targets, goals, limits, sampler, "home")
        rest(sampler, goals, 1.0, "home")
        home = dict(goals)
        print("home pose (deg): " + "  ".join(f"{j}={deg(home[j]):+.1f}" for j in JOINTS), flush=True)

        # Fingers hold the middle pose during the arm moves (a pick would carry them tensed).
        try:
            hand = Hand(args.hand_port)
            hand.hold_present()
            hand.go([0.0] * 8, [HAND_OPEN_SPEED] * 8)
            rest(sampler, goals, 2.0, "hand_middle")
        except (Abort, ConnectionError):
            raise
        except Exception as e:  # noqa: BLE001 -- the arm part must survive a hand failure
            hand = None
            print(f"hand setup failed ({type(e).__name__}: {e}) -- continuing with the fingers limp", flush=True)

        # Chain the pick poses off each other: home -> front -> bottom -> top(high & back).
        chained = dict(goals)
        chained["elbow_flex"] += deg2counts(args.front_elbow)
        chained["shoulder_lift"] += deg2counts(args.front_lift)
        chained["wrist_flex"] += deg2counts(args.front_wrist)
        pose_front = dict(chained)
        chained["shoulder_lift"] += deg2counts(args.bottom_dlift)
        pose_bottom = dict(chained)
        chained["shoulder_lift"] = 4096  # clamped by ramp_contact to the highest reachable
        pose_top = dict(chained)
        plan = [("front", pose_front), ("bottom", pose_bottom), ("top", pose_top)]
        open_offs = [-args.open_angle, args.open_angle] * 4
        close_offs = [args.close_angle, -args.close_angle] * 4

        if args.carry:
            if hand is None:
                print("carry mode needs the hand -- skipping", flush=True)
            else:
                speeds = [3.0, 3.0, 4.0, 4.0]
                middle = [HAND_MIDDLE[i] for i in (0, 1, 6, 7)]
                if args.tool:
                    # index+thumb hold a tweezer/chopsticks: finger_ref = the hold gap the
                    # tool rests in, squeeze closes onto it, release reopens to the hold gap
                    # (the tool itself stays held).
                    finger_ref = [
                        HAND_MIDDLE[0] + args.tool_hold_index,
                        HAND_MIDDLE[1] - args.tool_hold_index,
                        HAND_MIDDLE[6] + args.tool_hold_thumb,
                        HAND_MIDDLE[7] - args.tool_hold_thumb,
                    ]
                    squeeze_g = [
                        finger_ref[0] + args.pinch_index,
                        finger_ref[1] - args.pinch_index,
                        finger_ref[2] + args.pinch_thumb,
                        finger_ref[3] - args.pinch_thumb,
                    ]
                else:
                    finger_ref = list(middle)
                    squeeze_g = [
                        middle[0] + args.pinch_index,
                        middle[1] - args.pinch_index,
                        middle[2] + args.pinch_thumb,
                        middle[3] - args.pinch_thumb,
                    ]
                release_g = list(finger_ref)
                top_lift = clamp_goal("shoulder_lift", 4096, limits)
                fold_floor = pose_front["elbow_flex"] - deg2counts(40)
                if args.tool and args.tool_mount > 0:
                    print(
                        f"  tool mount window: {args.tool_mount:.0f} s -- slide the tweezer "
                        "between the index and thumb fingertips",
                        flush=True,
                    )
                    hand.go_servos(PINCH_SERVO_IDS, middle, [HAND_OPEN_SPEED] * 4)
                    rest(sampler, goals, args.tool_mount, "tool_mount")
                hand.go_servos(PINCH_SERVO_IDS, finger_ref, speeds)
                rest(sampler, goals, 2.0, "tool_grip" if args.tool else "pinch_ready")
                ref_err = pinch_sample(hand, finger_ref, fcsv, "setup", "ref")
                print(f"  reference pose: max finger err {ref_err:.1f} deg", flush=True)
                for c in range(1, args.carry_cycles + 1):
                    tag = f"carry{c}"
                    print(f"\n{tag}: descending to the bottom pose ...", flush=True)
                    goals = descend_bottom_guarded(
                        bus, pose_bottom, goals, limits, sampler, hand, fcsv, f"{tag}_bottom", finger_ref
                    )
                    rest(sampler, goals, 1.5, f"{tag}_settle")
                    hand.go_servos(PINCH_SERVO_IDS, squeeze_g, speeds)
                    rest(sampler, goals, 2.0, f"{tag}_pinch")
                    gb = pinch_sample(hand, squeeze_g, fcsv, tag, "pinch")
                    print(f"  grip closed at the bottom: max err {gb:.1f} deg", flush=True)
                    print("  carrying up while pinched ...", flush=True)
                    gc = carry_climb(
                        bus, top_lift, goals, limits, sampler, hand, squeeze_g, fcsv,
                        f"{tag}_carry", fold_floor,
                    )
                    print(f"  grip during the carry: max err {gc:.1f} deg", flush=True)
                    rest(sampler, goals, args.carry_hold, f"{tag}_top")
                    gt = pinch_sample(hand, squeeze_g, fcsv, tag, "top")
                    print(f"  grip at the top: max err {gt:.1f} deg", flush=True)
                    hand.go_servos(PINCH_SERVO_IDS, release_g, [HAND_OPEN_SPEED] * 4)
                    rest(sampler, goals, 1.5, f"{tag}_release")
                    carry_results[tag] = (gb, gc, gt)
                    goals = staged_ramp(bus, home, goals, limits, sampler, f"{tag}_home")
        else:
            for pose_name, targets in plan:
                print(f"\npose {pose_name}:", flush=True)
                if pose_name == "bottom" and hand is not None:
                    goals = descend_bottom_guarded(bus, pose_bottom, goals, limits, sampler, hand, fcsv, pose_name)
                else:
                    goals = staged_ramp(bus, targets, goals, limits, sampler, pose_name)
                rest(sampler, goals, 1.5, f"{pose_name}_settle")
                if hand is None:
                    print("  skipping the finger cycles (no hand)", flush=True)
                    results[pose_name] = (0, 0, 0, 0)
                    continue
                print(
                    f"  cycling the fingers {args.cycles}x (open +-{args.open_angle:.0f} / "
                    f"close +-{args.close_angle:.0f} deg) ...",
                    flush=True,
                )
                ok, fail = finger_cycles(
                    hand, args.cycles, pose_name, sampler, goals, args.finger_pause, fcsv, open_offs, close_offs
                )
                print(
                    f"  pinch cycles {args.cycles}x (index {args.pinch_index:.0f} / "
                    f"thumb {args.pinch_thumb:.0f} deg) ...",
                    flush=True,
                )
                pok, pfail = pinch_cycles(
                    hand, args.cycles, pose_name, sampler, goals, args.finger_pause, fcsv,
                    args.pinch_index, args.pinch_thumb,
                )
                results[pose_name] = (ok, fail, pok, pfail)

        print("\nreturning to the home pose ...", flush=True)
        goals = staged_ramp(bus, home, goals, limits, sampler, "return")
        rest(sampler, goals, 1.0, "settle")
        lower_to_start()
        status = 0
    except Abort as e:
        print(f"\nABORT: {e}", flush=True)
        status = 1
        lower_to_start()
    except ConnectionError as e:
        print(f"\nABORT: the bus stopped answering: {e}", flush=True)
        status = 1
        lower_to_start()
    except Exception as e:  # noqa: BLE001 -- even on a bug, put the arm down before quitting
        print(f"\nERROR: {type(e).__name__}: {e}", flush=True)
        status = 1
        lower_to_start()
    except KeyboardInterrupt:
        print("\ninterrupted -- dropping torque now", flush=True)
        return 130
    finally:
        try:
            if hand is not None:
                hand.shutdown()
        except Exception:
            pass
        try:
            bus.disable_torque()
            print("torque OFF -- the arm is limp, support it before letting go", flush=True)
            bus.disconnect()
        except Exception:
            pass
        if sampler:
            sampler.close()
        if flog is not None:
            flog.close()
        print("\nsummary:")
        for pose_name, (ok, fail, pok, pfail) in results.items():
            print(f"  {pose_name:<7} open/close: {ok} OK / {fail} FAULT   pinch: {pok} OK / {pfail} FAULT")
        for tag, (gb, gc, gt) in carry_results.items():
            print(f"  {tag:<9} grip err: bottom {gb:.1f} / carry {gc:.1f} / top {gt:.1f} deg")
    return status


if __name__ == "__main__":
    sys.exit(main())
