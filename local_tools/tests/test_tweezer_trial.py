"""Unit tests for the tweezer pick trial, without hardware.

Covers `tweezer_trial.py`, `tweezer_record.py`, `robot_node.py` and `fake_hardware.py`: the real TrialRunner
and RobotLoop on the simulated arm, hand and cameras, with the servo modules' clock replaced so a trial takes
no wall time.
Run from the fork root:

    .venv/bin/python -m unittest discover -s local_tools/tests
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # local_tools/

import arm_support_test
import fake_hardware
import robot_node
import tweezer_trial
from arm_support_test import HAND_MIDDLE, JOINTS, RAISE_JOINTS, Abort, deg
from fake_hardware import FakeArmBus, FakeCameras, FakeClock, REST_POSE, fake_hand
from tweezer_record import TrialRecorder
from robot_node import COMMANDS, IDLE_OPTIONS, JUDGE_OPTIONS, RobotLoop, decode_text
from tweezer_trial import (
    DEFAULT_HOME_FILE,
    PICK_STAGES,
    REHEARSE_STAGES,
    TrialParams,
    TrialRunner,
    parse_label,
)

HOME = json.loads(DEFAULT_HOME_FILE.read_text(encoding="utf-8"))
PINCHED = (1, 2, 7, 8)  # index pair + thumb pair
OTHERS = (3, 4, 5, 6)  # middle and ring pairs
RAISED = {j: int(HOME[j]) for j in RAISE_JOINTS}


def quiet(function, *args, **kwargs):
    """Call `function` with stdout captured. Returns (result, printed text)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = function(*args, **kwargs)
    return result, out.getvalue()


#: ramp_contact() lets a joint stop within a count of its target, so goals sit up to 0.2 deg off it.
NEAR = {"delta": 0.25}


def lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


class TrialParamsTest(unittest.TestCase):
    def test_round_trip_and_file(self):
        params = TrialParams(hover_lift=-150.5, pinch_index=35.0)
        again = TrialParams.from_dict(params.to_dict())
        self.assertEqual(again, params)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "params.json"
            params.save(path)
            self.assertEqual(TrialParams.load(path), params)

    def test_underscore_keys_are_comments_and_other_unknown_keys_are_an_error(self):
        self.assertEqual(TrialParams.from_dict({"_comment": "tuned 2026-12-12", "hold_s": 3}).hold_s, 3.0)
        with self.assertRaisesRegex(ValueError, "unknown trial parameter"):
            TrialParams.from_dict({"hover_liftt": -150.0})

    def test_values_are_checked(self):
        for bad in ({"hover_lift": float("nan")}, {"hold_s": 0.0}, {"settle_s": -1.0}, {"speed": 0.1}, {"speed": 4.0}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TrialParams.from_dict(bad)

    def test_a_config_saved_before_the_other_finger_pairs_existed_still_loads(self):
        old = {k: v for k, v in TrialParams().to_dict().items() if not k.startswith("close_")}
        params = TrialParams.from_dict(old)
        self.assertEqual((params.close_middle, params.close_ring, params.hover_lift), (0.0, 0.0, -163.0))


class TrialTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runner = fake_hardware.make_runner(TrialParams(), self.root / "sessions")
        self.arm = self.runner.make_bus()
        self.hand = self.runner.make_hand()
        self.addCleanup(quiet, self.runner.close)

    def assertAtHome(self):
        for j in RAISE_JOINTS:
            self.assertAlmostEqual(self.runner.goals[j], RAISED[j], delta=2)

    def run_pick(self, label=("success", "", "tester")):
        self.runner.label_fn = (lambda rec, reached: label) if label is not None else None
        quiet(self.runner.setup)
        return quiet(self.runner.run_trial)[0]

    def test_pick_runs_every_stage_and_records_it(self):
        record = self.run_pick()
        self.assertEqual([s["name"] for s in record["stages"]], list(PICK_STAGES))
        self.assertEqual(
            (record["outcome"], record["labeled_by"], record["reached_stage"]), ("success", "tester", "hold")
        )
        self.assertGreater(record["seconds"], 0.0)

        session = self.runner.recorder.dir
        self.assertEqual(record["session"], session.name)
        names = {p.name for p in session.iterdir()}
        for stage in PICK_STAGES:
            for cam in ("front", "wrist"):
                self.assertIn(f"trial_001_{stage}_{cam}.jpg", names)
        self.assertEqual({n for n in names if n.endswith(".mp4")}, {"trial_001_front.mp4"})

        trials = lines(session / "trials.jsonl")
        self.assertEqual(len(trials), 1)
        for key in ("schema", "session", "trial", "task", "started", "ended", "seconds", "reached_stage",
                    "outcome", "labeled_by", "params", "stages", "video", "notes"):
            self.assertIn(key, trials[0])
        self.assertEqual(trials[0]["outcome"], "success")

        events = lines(session / "events.jsonl")
        self.assertEqual(len(events), len(PICK_STAGES) + 2)
        for event in events:  # LT-Mem's event fields, positions unknown so far
            self.assertEqual(event["object"], "tweezers")
            self.assertIsNone(event["from"])
            self.assertIsNone(event["to"])
            self.assertIsNone(event["displacement_m"])
        self.assertEqual([e["event"] for e in events], ["TRIAL_START"] + ["STAGE"] * len(PICK_STAGES) + ["TRIAL_END"])
        self.assertEqual([e["stage"] for e in events[1:-1]], list(PICK_STAGES))
        self.assertEqual(events[-1]["outcome"], "success")

        meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
        self.assertTrue(meta["dry_run"])
        self.assertEqual(meta["params"], TrialParams().to_dict())

        video = cv2.VideoCapture(str(session / "trial_001_front.mp4"))
        frames = 0
        while video.read()[0]:
            frames += 1
        self.assertEqual(frames, len(PICK_STAGES))  # the fake cameras film one frame per snapshot
        shot = cv2.imread(str(session / "trial_001_hold_wrist.jpg"))
        self.assertEqual(shot.shape, (480, 640, 3))

        # the arm and finger logs of the servo tools are written too
        self.assertEqual(len(list((self.root / "sessions").glob("tweezer_*.csv"))), 2)

    def test_stage_rows_carry_the_readings(self):
        record = self.run_pick()
        by_name = {s["name"]: s for s in record["stages"]}
        hold = by_name["hold"]
        for key in ("goals_deg", "present_deg", "load_pct", "finger_goals_deg", "finger_present_deg", "finger_err_deg"):
            self.assertIn(key, hold)
        self.assertEqual(list(hold["present_deg"]), JOINTS)
        self.assertEqual(len(hold["finger_present_deg"]), 8)
        self.assertIn("grip_err_deg", hold)
        self.assertNotIn("grip_err_deg", by_name["hover"])
        for row in record["stages"]:  # the joints follow their goals within a tenth of a degree
            for j in RAISE_JOINTS:
                self.assertAlmostEqual(row["present_deg"][j], row["goals_deg"][j], delta=0.1)
        lift = deg(HOME["shoulder_lift"])
        hover_lift = by_name["hover"]["goals_deg"]["shoulder_lift"]
        self.assertAlmostEqual(by_name["home"]["goals_deg"]["shoulder_lift"], lift, **NEAR)
        self.assertAlmostEqual(hover_lift, lift - 163.0, **NEAR)
        self.assertAlmostEqual(by_name["descend"]["goals_deg"]["shoulder_lift"], hover_lift - 8.0, **NEAR)
        self.assertAlmostEqual(by_name["return"]["goals_deg"]["shoulder_lift"], lift, **NEAR)
        self.assertEqual([round(s["t"], 1) for s in record["stages"]], sorted(round(s["t"], 1) for s in record["stages"]))

    def test_only_lift_elbow_and_wrist_are_commanded(self):
        self.run_pick()
        start = self.runner.start_pos
        checked = 0
        for register, values in self.arm.writes:
            if register != "Goal_Position":
                continue
            checked += 1
            for joint in set(values) - set(RAISE_JOINTS):  # pan and roll only ever get "stay where you are"
                self.assertEqual(values[joint], start[joint])
        self.assertGreater(checked, 100)

    def test_fingers_pinch_then_let_go(self):
        record = self.run_pick()
        pinch_goals = dict(zip(PINCHED, self.runner.pinch, strict=True))
        ready_goals = dict(zip(PINCHED, self.runner.ready, strict=True))
        by_name = {s["name"]: s for s in record["stages"]}
        for stage in ("pinch", "lift", "hold", "lower"):
            for i in PINCHED:
                self.assertAlmostEqual(by_name[stage]["finger_goals_deg"][f"finger{i}"], pinch_goals[i], places=2)
        for stage in ("home", "hover", "descend", "release", "return"):
            for i in PINCHED:
                self.assertAlmostEqual(by_name[stage]["finger_goals_deg"][f"finger{i}"], ready_goals[i], places=2)
        for stage in record["stages"]:  # the middle and ring pairs rest at the middle pose all trial long
            for i in OTHERS:
                self.assertAlmostEqual(stage["finger_goals_deg"][f"finger{i}"], HAND_MIDDLE[i - 1], places=2)
        for i in PINCHED:  # nothing between the fingers in the simulation: they reach the pinch
            self.assertLess(by_name["hold"]["finger_err_deg"][f"finger{i}"], 0.5)

    def test_descent_stops_when_the_fingers_foul_the_table(self):
        runner = fake_hardware.make_runner(TrialParams(), self.root / "foul", touch_at=950)
        self.addCleanup(quiet, runner.close)
        runner.label_fn = lambda rec, reached: "no_reach"
        record, text = quiet(lambda: (runner.setup(), runner.run_trial())[1])
        by_name = {s["name"]: s for s in record["stages"]}
        self.assertIn("fingers fouling the ground", text)
        self.assertEqual(by_name["descend"]["goals_deg"]["shoulder_lift"], by_name["hover"]["goals_deg"]["shoulder_lift"])
        self.assertEqual(record["outcome"], "no_reach")
        self.assertEqual([s["name"] for s in record["stages"]], list(PICK_STAGES))  # the trial still ends at home

    def test_rehearse_visits_the_poses_without_pinching(self):
        self.runner.label_fn = lambda rec, reached: self.fail("a rehearsal takes no label")
        quiet(self.runner.setup)
        record = quiet(self.runner.run_trial, rehearse=True)[0]
        self.assertEqual([s["name"] for s in record["stages"]], list(REHEARSE_STAGES))
        pinch = dict(zip(PINCHED, self.runner.pinch, strict=True))
        for stage in record["stages"]:
            for i in PINCHED:
                self.assertNotEqual(stage["finger_goals_deg"][f"finger{i}"], pinch[i])
        self.assertEqual((record["outcome"], record["labeled_by"]), ("unlabeled", None))
        self.assertIn("rehearse", record["notes"])
        self.assertNotIn("closed", record["notes"])

    def test_other_finger_pairs_close_with_the_pinch_and_open_again(self):
        runner = fake_hardware.make_runner(TrialParams(close_middle=30, close_ring=20), self.root / "extra")
        self.addCleanup(quiet, runner.close)
        runner.label_fn = lambda rec, reached: "success"
        quiet(runner.setup)
        record = quiet(runner.run_trial)[0]
        closed = dict(
            zip(OTHERS, [HAND_MIDDLE[2] + 30, HAND_MIDDLE[3] - 30, HAND_MIDDLE[4] + 20, HAND_MIDDLE[5] - 20], strict=True)
        )
        self.assertEqual(dict(zip(OTHERS, runner.extra_closed, strict=True)), closed)
        by_name = {s["name"]: s for s in record["stages"]}
        for stage in ("pinch", "lift", "hold", "lower"):
            for i in OTHERS:
                self.assertAlmostEqual(by_name[stage]["finger_goals_deg"][f"finger{i}"], closed[i], places=2)
        for stage in ("home", "hover", "descend", "release", "return"):  # open until the pinch, open again after it
            for i in OTHERS:
                self.assertAlmostEqual(by_name[stage]["finger_goals_deg"][f"finger{i}"], HAND_MIDDLE[i - 1], places=2)
        for i, goal in zip(PINCHED, runner.pinch, strict=True):  # the pinch pairs do what they always did
            self.assertAlmostEqual(by_name["hold"]["finger_goals_deg"][f"finger{i}"], goal, places=2)
        for i in OTHERS:  # nothing in the simulated hand: the closed fingers reach their goals
            self.assertLess(by_name["hold"]["finger_err_deg"][f"finger{i}"], 0.5)

    def test_a_rehearsal_holds_the_other_finger_pairs_closed(self):
        # the simulated fingers move at their speed in deg/s: 40 deg at speed 3 needs the long settle to be over
        runner = fake_hardware.make_runner(TrialParams(close_middle=40, settle_s=15), self.root / "rehearsal")
        self.addCleanup(quiet, runner.close)
        runner.label_fn = lambda rec, reached: self.fail("a rehearsal takes no label")
        quiet(runner.setup)
        record = quiet(runner.run_trial, rehearse=True)[0]
        by_name = {s["name"]: s for s in record["stages"]}
        self.assertEqual([s["name"] for s in record["stages"]], list(REHEARSE_STAGES))
        for stage in ("hover", "descend", "return"):  # closed by the time the hover is recorded, and they stay so
            goals = by_name[stage]["finger_goals_deg"]
            self.assertAlmostEqual(goals["finger3"], HAND_MIDDLE[2] + 40, places=2)
            self.assertAlmostEqual(goals["finger4"], HAND_MIDDLE[3] - 40, places=2)
            self.assertAlmostEqual(by_name[stage]["finger_err_deg"]["finger3"], 0.0, delta=0.5)
            self.assertAlmostEqual(goals["finger5"], HAND_MIDDLE[4], places=2)  # close_ring is 0: that pair stays open
        for i in PINCHED:  # the pinch pairs are never moved in a rehearsal
            self.assertAlmostEqual(by_name["hover"]["finger_goals_deg"][f"finger{i}"], dict(zip(PINCHED, runner.ready))[i], places=2)
        self.assertIn("other two finger pairs closed", record["notes"])

    def test_speed_scales_the_ramp_step_of_every_move(self):
        self.addCleanup(tweezer_trial.set_speed, 1.0)
        lab_step = tweezer_trial.LAB_STEP_COUNTS
        fast = fake_hardware.make_runner(TrialParams(speed=2.0), self.root / "fast")
        self.addCleanup(quiet, fast.close)
        self.assertEqual(tweezer_trial.finger_cycle_test.STEP_COUNTS, lab_step)  # nothing changes before the session
        quiet(fast.setup)
        self.assertEqual(tweezer_trial.finger_cycle_test.STEP_COUNTS, 2 * lab_step)
        self.assertEqual(tweezer_trial.finger_cycle_test.CONTACT_ERR, 2 * tweezer_trial.LAB_CONTACT_ERR)
        record = quiet(fast.run_trial)[0]  # and a pick at twice the speed ends where it always does
        self.assertEqual([s["name"] for s in record["stages"]], list(PICK_STAGES))
        self.assertEqual(record["params"]["speed"], 2.0)
        for j in RAISE_JOINTS:
            self.assertAlmostEqual(fast.goals[j], RAISED[j], delta=2)

    def test_place_gate_holds_the_open_hand_at_the_pose_before_the_pinch(self):
        seen = []
        self.runner.label_fn = lambda rec, reached: "success"

        def gate(rec):
            seen.append((rec.number, self.runner.stage, dict(self.runner.finger_goals)))

        self.runner.gate_fn = gate
        quiet(self.runner.setup)
        record = quiet(self.runner.run_trial)[0]
        self.assertEqual(record["outcome"], "success")
        ((number, stage, goals),) = seen  # called once, at the pose, with the fingers still open
        self.assertEqual((number, stage), (1, "descend"))
        for i, g in zip(PINCHED, self.runner.ready, strict=True):
            self.assertAlmostEqual(goals[i], g, places=2)

    def test_stopping_at_the_place_gate_is_no_disturbance_and_puts_the_arm_home(self):
        def gate(rec):
            raise tweezer_trial.Stopped("operator ended it here")

        self.runner.gate_fn = gate
        self.runner.label_fn = lambda rec, reached: self.fail("a stopped trial asks for no label")
        quiet(self.runner.setup)
        with self.assertRaises(tweezer_trial.Stopped):
            quiet(self.runner.run_trial)
        record = self.runner.last_record
        self.assertEqual((record["outcome"], record["labeled_by"], record["reached_stage"]), ("unlabeled", None, "descend"))
        self.assertIn("stopped: operator ended it here", record["notes"])
        self.assertNotIn("pinch", [s["name"] for s in record["stages"]])
        self.assertAtHome()
        for i, g in zip(PINCHED, self.runner.ready, strict=True):  # nothing was grabbed: the fingers are open
            self.assertAlmostEqual(self.runner.finger_goals[i], g, places=2)

    def test_a_rehearsal_has_no_place_gate(self):
        self.runner.gate_fn = lambda rec: self.fail("a rehearsal takes no gate: there is no pinch")
        quiet(self.runner.setup)
        quiet(self.runner.run_trial, rehearse=True)

    def test_adjustments_at_the_gate_move_the_pose_and_stay_in_the_record(self):
        answers = iter(["4-10", "x", "3+5", ""])  # wrist up 10, a typo, elbow out 5, then go
        self.runner.gate_fn = lambda rec: next(answers)
        self.runner.label_fn = lambda rec, reached: "success"
        quiet(self.runner.setup)
        record = quiet(self.runner.run_trial)[0]
        self.assertEqual(record["params"]["hover_wrist"], TrialParams().hover_wrist - 10)
        self.assertEqual(record["params"]["hover_elbow"], TrialParams().hover_elbow + 5)
        self.assertIn("tuned at the gate: 4-10 3+5", record["notes"])
        by_name = {s["name"]: s for s in record["stages"]}
        for stage in ("pinch", "lift", "hold", "lower"):  # the elbow is adjusted from the pinch on
            self.assertAlmostEqual(
                by_name[stage]["goals_deg"]["elbow_flex"], deg(HOME["elbow_flex"]) + TrialParams().hover_elbow + 5, delta=0.1
            )
        for stage in ("pinch", "lower"):  # the wrist too, where the hand is at the tweezers (it rises in between)
            self.assertAlmostEqual(
                by_name[stage]["goals_deg"]["wrist_flex"], deg(HOME["wrist_flex"]) + TrialParams().hover_wrist - 10, delta=0.1
            )

    def test_lowering_says_so_when_a_joint_stopped_short_of_the_start_pose(self):
        quiet(self.runner.setup)
        quiet(self.runner.tune, "4+30")  # the wrist 30 deg below where the arm started
        self.arm.stall.add("wrist_flex")  # from here it no longer follows its goal: taken for contact on the way down
        _, text = quiet(self.runner.close)
        self.assertIn("NOT at the start pose (wrist_flex +30.0 deg)", text)
        self.assertIn("-- it will drop when the torque goes", text)
        self.assertIn("trying once more", text)
        self.assertNotIn("safe to cut the torque", text)
        self.assertIn("torque OFF", text)

    def test_whoever_is_there_is_asked_to_hold_the_arm_when_it_could_not_be_lowered(self):
        quiet(self.runner.setup)
        quiet(self.runner.tune, "4+30")
        self.arm.stall.add("wrist_flex")
        told = []
        self.runner.support_fn = told.append
        quiet(self.runner.close)
        self.assertEqual(len(told), 1)  # called once, with the joints that are off and by how much (counts)
        off = told[0]
        self.assertEqual(list(off), ["wrist_flex"])
        self.assertAlmostEqual(off["wrist_flex"], arm_support_test.deg2counts(30), delta=2)

    def test_the_wrist_rises_before_the_arm_leaves_the_ground_pose(self):
        raised = arm_support_test.deg2counts(76) - arm_support_test.deg2counts(60)  # from the hover wrist angle, up 60 deg
        for rehearse in (False, True):
            with self.subTest(rehearse=rehearse):
                runner = fake_hardware.make_runner(TrialParams(), self.root / f"wrist{rehearse}")
                self.addCleanup(quiet, runner.close)
                runner.label_fn = lambda rec, reached: "success"
                quiet(runner.setup)
                arm = runner.make_bus()
                first = len(arm.writes)
                record = quiet(runner.run_trial, rehearse=rehearse)[0]
                by_name = {s["name"]: s for s in record["stages"]}
                raised_deg = deg(HOME["wrist_flex"]) + deg(raised)
                if not rehearse:
                    self.assertAlmostEqual(by_name["lift"]["goals_deg"]["wrist_flex"], raised_deg, delta=0.3)
                    self.assertAlmostEqual(by_name["hold"]["goals_deg"]["wrist_flex"], raised_deg, delta=0.3)
                # the first lift upwards comes after the wrist was already written at its raised angle
                last_lift, last_wrist, ok = None, None, False
                for register, values in arm.writes[first:]:
                    if register != "Goal_Position":
                        continue
                    if "wrist_flex" in values:
                        last_wrist = values["wrist_flex"]
                    if "shoulder_lift" in values:
                        if last_lift is not None and values["shoulder_lift"] > last_lift:
                            ok = last_wrist is not None and last_wrist <= HOME["wrist_flex"] + raised + 2
                            break
                        last_lift = values["shoulder_lift"]
                self.assertTrue(ok, "the arm started rising before the wrist was up")
                self.assertAlmostEqual(by_name["return"]["goals_deg"]["wrist_flex"], deg(HOME["wrist_flex"]), delta=0.1)

    def test_no_wrist_rise_when_it_is_disabled_or_the_wrist_is_already_up(self):
        self.runner.params.retract_wrist = 0.0
        self.runner.label_fn = lambda rec, reached: "success"
        quiet(self.runner.setup)
        record = quiet(self.runner.run_trial)[0]
        by_name = {s["name"]: s for s in record["stages"]}
        hover_wrist = deg(HOME["wrist_flex"]) + 76
        self.assertAlmostEqual(by_name["lift"]["goals_deg"]["wrist_flex"], hover_wrist, delta=0.1)
        quiet(self.runner.go_home)  # from home, nothing moves at all
        self.assertAtHome()

    def test_the_last_lowering_runs_at_the_tuned_speed_after_a_fast_session(self):
        self.addCleanup(tweezer_trial.set_speed, 1.0)
        fast = fake_hardware.make_runner(TrialParams(speed=2.0), self.root / "fast2")
        self.addCleanup(quiet, fast.close)
        quiet(fast.setup)
        quiet(fast.run_trial)
        self.assertEqual(tweezer_trial.finger_cycle_test.STEP_COUNTS, 2 * tweezer_trial.LAB_STEP_COUNTS)
        quiet(fast.close)
        self.assertEqual(tweezer_trial.finger_cycle_test.STEP_COUNTS, tweezer_trial.LAB_STEP_COUNTS)
        self.assertEqual(tweezer_trial.finger_cycle_test.CONTACT_ERR, tweezer_trial.LAB_CONTACT_ERR)
        for j in RAISE_JOINTS:  # put down where it started (a ramp stops within a count of its target)
            self.assertAlmostEqual(fast.make_bus().goal[j], fast.start_pos[j], delta=2)

    def test_labels(self):
        record = self.run_pick(label=None)
        self.assertEqual((record["outcome"], record["labeled_by"]), ("unlabeled", None))
        record = self.run_pick(label="bogus")
        self.assertEqual((record["outcome"], record["labeled_by"]), ("unlabeled", None))
        self.assertIn("invalid label", record["notes"])
        record = self.run_pick(label=("slip", "fell at the fold", "jev-omni"))
        self.assertEqual((record["outcome"], record["labeled_by"], record["notes"]), ("slip", "jev-omni", "fell at the fold"))

    def test_sag_abort_is_a_disturbance_and_never_asks_for_a_label(self):
        quiet(self.runner.setup)
        self.arm.sag["elbow_flex"] = 200  # counts: over FAIL_ERR, so the sampler aborts at the first hold
        self.runner.label_fn = lambda rec, reached: self.fail("a safety abort must not ask for a label")
        with self.assertRaises(Abort):
            quiet(self.runner.run_trial)
        record = self.runner.last_record
        self.assertEqual((record["outcome"], record["labeled_by"], record["reached_stage"]), ("disturb", None, "home"))
        self.assertIn("sagging while holding", record["notes"])
        self.assertAtHome()  # the abort path still walks home
        self.assertEqual(len(lines(self.runner.recorder.dir / "trials.jsonl")), 1)

    def test_abort_request_stops_the_trial_and_puts_the_arm_down(self):
        def label(rec, reached):
            self.runner.request_abort()  # what the dora node's `abort` does
            return "success"

        self.runner.label_fn = label
        quiet(self.runner.setup)
        with self.assertRaises(Abort):
            quiet(self.runner.run_trial)
        record = self.runner.last_record
        self.assertEqual(record["outcome"], "success")  # what the operator saw stands
        self.assertIn("abort while lowering", record["notes"])
        self.assertEqual([s["name"] for s in record["stages"]], list(PICK_STAGES[:6]))  # up to the hold
        self.assertAtHome()  # walked home after the abort
        quiet(self.runner.close)
        self.assertFalse(any(self.arm.torque.values()))
        self.assertFalse(any(self.hand.c.torque))
        self.assertTrue(self.hand.c.closed)
        # ... and, once the session is closed, down at the start pose with the torque off (a ramp stops within a count)
        for j in RAISE_JOINTS:
            self.assertAlmostEqual(self.runner.goals[j], self.runner.start_pos[j], delta=2)

    def test_close_lowers_to_the_start_pose_before_the_torque_drops(self):
        record = self.run_pick()
        self.assertAtHome()
        lowered = []
        original = self.arm.disable_torque

        def disable():
            lowered.append({j: self.arm.goal[j] for j in RAISE_JOINTS})
            original()

        self.arm.disable_torque = disable
        _, text = quiet(self.runner.close)
        self.assertEqual(lowered, [{j: self.runner.start_pos[j] for j in RAISE_JOINTS}])
        self.assertIn("torque OFF -- the arm is limp", text)
        self.assertFalse(any(self.arm.torque.values()))
        self.assertFalse(self.arm.connected)
        self.assertFalse(self.runner.state_payload()["armed"])
        self.assertEqual(record["outcome"], "success")

    def test_torque_found_on_is_reheld(self):
        runner = fake_hardware.make_runner(TrialParams(), self.root / "reheld", torque_at_start=True)
        self.addCleanup(quiet, runner.close)
        arm = runner.make_bus()
        self.assertTrue(any(arm.torque.values()))
        _, text = quiet(runner.setup)
        self.assertIn("torque was already on -- re-holding where the arm stands", text)
        self.assertNotIn("torque ON in 3 s", text)
        self.assertTrue(all(arm.torque.values()))
        self.assertEqual(runner.start_pos, REST_POSE)
        for j in RAISE_JOINTS:
            self.assertAlmostEqual(runner.goals[j], RAISED[j], delta=2)

    def test_state_matches_the_sim_state_layout(self):
        before = self.runner.state_payload()
        self.assertFalse(before["armed"])
        self.assertEqual(before["steps"], 0)
        self.assertIsNone(before["joints"][1]["position"])
        self.run_pick()
        state = self.runner.state_payload()
        self.assertEqual(
            set(state),
            {"joints", "fingers", "obs", "ee_pos", "ee_goal", "ee_dist", "success", "steps", "stage", "trial",
             "outcome", "armed"},
        )
        self.assertEqual([j["name"] for j in state["joints"]], JOINTS)
        self.assertEqual(set(state["joints"][0]), {"name", "unit", "position", "target", "lower", "upper"})
        self.assertEqual([f["name"] for f in state["fingers"]], [f"finger{i}" for i in range(1, 9)])
        self.assertEqual(len(state["obs"]), 13)
        self.assertEqual(state["trial"], 1)
        self.assertEqual(state["outcome"], "success")
        self.assertTrue(state["success"])
        self.assertTrue(state["armed"])
        self.assertGreater(state["steps"], 0)
        self.assertAlmostEqual(state["joints"][1]["position"], deg(HOME["shoulder_lift"]), **NEAR)
        self.assertIsNone(state["ee_pos"])
        text = self.runner.state_text()
        self.assertTrue(text.startswith("Joints (position / target, deg):"))
        self.assertIn("Fingers (position / target, deg):", text)
        self.assertIn("dry-run", text)

    def test_a_parameter_moves_the_hover_pose(self):
        self.runner.params = TrialParams(hover_lift=-150.0, pinch_thumb=30.0)
        record = self.run_pick()
        by_name = {s["name"]: s for s in record["stages"]}
        self.assertAlmostEqual(by_name["hover"]["goals_deg"]["shoulder_lift"], deg(HOME["shoulder_lift"]) - 150.0, **NEAR)
        self.assertAlmostEqual(by_name["pinch"]["finger_goals_deg"]["finger8"], HAND_MIDDLE[7] - 30.0, places=2)
        self.assertAlmostEqual(by_name["hover"]["finger_goals_deg"]["finger8"], HAND_MIDDLE[7], places=2)  # ready gap


class CliTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def run_cli(self, *argv):
        def no_input(prompt):
            raise AssertionError("a dry run must not wait for Enter")

        with mock.patch("builtins.input", no_input):
            return quiet(tweezer_trial.main, list(argv))

    def test_dry_run_writes_one_session(self):
        out = self.root / "cli"
        status, text = self.run_cli("--dry-run", "--trials", "2", "--label-auto", "slip", "--out", str(out))
        self.assertEqual(status, 0)
        self.assertIn("outcomes: slip 2", text)
        (session,) = [p for p in out.iterdir() if p.is_dir()]
        self.assertTrue(session.name.startswith("dryrun_"))
        self.assertEqual([t["outcome"] for t in lines(session / "trials.jsonl")], ["slip", "slip"])
        self.assertEqual([t["labeled_by"] for t in lines(session / "trials.jsonl")], ["operator", "operator"])

    def test_save_config_then_run_from_it(self):
        config = self.root / "params.json"
        status, text = self.run_cli(
            "--dry-run", "--trials", "0", "--hover-lift", "-150", "--save-config", str(config), "--out", str(self.root)
        )
        self.assertEqual(status, 0, text)
        self.assertEqual(TrialParams.load(config).hover_lift, -150.0)
        status, text = self.run_cli(
            "--dry-run", "--trials", "1", "--config", str(config), "--label-auto", "success", "--out", str(self.root)
        )
        self.assertEqual(status, 0, text)

    def test_close_flags_reach_the_trial_and_the_saved_config(self):
        config = self.root / "closed.json"
        status, text = self.run_cli(
            "--dry-run", "--trials", "1", "--close-middle", "30", "--close-ring", "20", "--save-config", str(config),
            "--label-auto", "success", "--out", str(self.root / "s"),
        )
        self.assertEqual(status, 0, text)
        self.assertEqual((TrialParams.load(config).close_middle, TrialParams.load(config).close_ring), (30.0, 20.0))
        (session,) = [p for p in (self.root / "s").iterdir() if p.is_dir()]
        hold = {s["name"]: s for s in lines(session / "trials.jsonl")[0]["stages"]}["hold"]
        self.assertAlmostEqual(hold["finger_goals_deg"]["finger3"], HAND_MIDDLE[2] + 30, places=2)
        self.assertAlmostEqual(hold["finger_goals_deg"]["finger6"], HAND_MIDDLE[5] - 20, places=2)

    def test_keyboard_label_keys(self):
        answers = iter(["x", "d つま先がずれた", "", "u"])

        def fake_input(prompt):
            return next(answers)

        with mock.patch("builtins.input", fake_input), contextlib.redirect_stdout(io.StringIO()) as out:
            first = tweezer_trial.keyboard_label(mock.Mock(number=3), "hold")
            second = tweezer_trial.keyboard_label(mock.Mock(number=4), "hold")
        self.assertEqual(first, ("slip", "つま先がずれた", "operator"))
        self.assertEqual(second, ("unlabeled", "", "operator"))
        self.assertIn("unknown key 'x'", out.getvalue())
        with mock.patch("builtins.input", side_effect=EOFError):
            self.assertIsNone(tweezer_trial.keyboard_label(mock.Mock(number=5), "hold"))

    def test_ctrl_c_drops_the_torque_where_the_arm_is(self):
        made = []
        original = fake_hardware.make_runner

        def spy(*args, **kwargs):
            runner = original(*args, **kwargs)
            made.append(runner)
            return runner

        with mock.patch.object(fake_hardware, "make_runner", spy), mock.patch.object(
            TrialRunner, "run_trial", side_effect=KeyboardInterrupt
        ):
            status, text = quiet(tweezer_trial.main, ["--dry-run", "--trials", "1", "--out", str(self.root)])
        self.assertEqual(status, 130)
        self.assertIn("interrupted -- dropping torque now", text)
        arm = made[0].make_bus()
        self.assertFalse(any(arm.torque.values()))
        self.assertAlmostEqual(arm.goal["shoulder_lift"], HOME["shoulder_lift"], delta=2)  # home, not lowered

    def test_closed_stdin_at_the_gate_ends_without_a_trial(self):
        made = []
        original = fake_hardware.make_runner

        def spy(*args, **kwargs):
            runner = original(*args, **kwargs)
            made.append(runner)
            return runner

        with mock.patch.object(fake_hardware, "make_runner", spy), mock.patch("builtins.input", side_effect=EOFError):
            status, text = quiet(tweezer_trial.main, ["--dry-run", "--gate", "--trials", "2", "--out", str(self.root)])
        self.assertEqual(status, 0, text)
        self.assertIn("no confirmation -- ending without this trial", text)
        self.assertNotIn("ERROR", text)
        self.assertEqual(made[0].outcomes, [])
        self.assertFalse(any(made[0].make_bus().torque.values()))

    def test_q_at_the_gate_puts_the_arm_down_without_a_trial(self):
        made = []
        original = fake_hardware.make_runner

        def spy(*args, **kwargs):
            runner = original(*args, **kwargs)
            made.append(runner)
            return runner

        with mock.patch.object(fake_hardware, "make_runner", spy), mock.patch("builtins.input", return_value="Q"):
            status, text = quiet(tweezer_trial.main, ["--dry-run", "--gate", "--trials", "2", "--out", str(self.root)])
        self.assertEqual(status, 0, text)
        self.assertIn("ending here", text)
        self.assertEqual(made[0].outcomes, [])
        self.assertFalse(any(made[0].make_bus().torque.values()))
        self.assertAlmostEqual(made[0].goals["shoulder_lift"], REST_POSE["shoulder_lift"], delta=2)  # put down

    def test_q_at_the_place_gate_ends_the_run_with_the_arm_down(self):
        made = []
        original = fake_hardware.make_runner

        def spy(*args, **kwargs):
            runner = original(*args, **kwargs)
            made.append(runner)
            return runner

        answers = iter(["", "q"])  # the home gate, then the place gate at the pose

        with mock.patch.object(fake_hardware, "make_runner", spy), mock.patch("builtins.input", side_effect=lambda prompt="": next(answers)):
            status, text = quiet(tweezer_trial.main, ["--dry-run", "--gate", "--trials", "2", "--out", str(self.root)])
        self.assertEqual(status, 0, text)
        self.assertIn("stopped: operator ended it here", text)
        self.assertNotIn("ABORT", text)
        self.assertEqual(made[0].outcomes, ["unlabeled"])
        self.assertFalse(any(made[0].make_bus().torque.values()))

    def test_what_was_adjusted_at_the_gate_is_what_the_saved_config_holds(self):
        config = self.root / "tuned.json"
        answers = iter(["", "4-10", ""])  # the home gate, the wrist up 10, go

        with mock.patch("builtins.input", side_effect=lambda prompt="": next(answers)):
            status, text = quiet(
                tweezer_trial.main,
                ["--dry-run", "--gate", "--trials", "1", "--label-auto", "success", "--save-config", str(config),
                 "--out", str(self.root)],
            )
        self.assertEqual(status, 0, text)
        self.assertIn("saved the tuned parameters", text)
        self.assertEqual(TrialParams.load(config).hover_wrist, TrialParams().hover_wrist - 10)


class RobotLoopTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runner = fake_hardware.make_runner(TrialParams(), Path(tmp.name) / "sessions")
        self.arm = self.runner.make_bus()
        self.sent = []
        self.loop = RobotLoop(self.runner, lambda port, data: self.sent.append((port, data)), label_timeout_s=5.0)
        self.addCleanup(quiet, self.loop.shutdown)

    def drain(self):
        """The messages sent since the last call, by port: images as JPEG bytes, the rest decoded from JSON."""
        out = {}
        for port, data in self.sent:
            row = bytes(data.to_pylist()[0]) if port.startswith("image") else json.loads(decode_text(data))
            out.setdefault(port, []).append(row)
        self.sent.clear()
        return out

    def await_phase(self, phase, timeout=10.0):
        end = time.monotonic() + timeout
        while self.loop.phase != phase and time.monotonic() < end:
            time.sleep(0.005)
        self.assertEqual(self.loop.phase, phase)

    def finish(self):
        self.loop.worker.join(10)
        self.assertFalse(self.loop.worker.is_alive())
        self.loop.pump()

    def test_trial_asks_the_dataflow_to_judge_and_takes_the_answer(self):
        log = self.loop.on_command("skill tweezer_pick")
        self.assertEqual(log["executed"], ["started"])
        self.await_phase("awaiting_label")
        self.loop.pump()
        sent = self.drain()
        self.assertEqual([set(m) for m in sent["log"]], [{"cmd", "executed"}])
        (state,) = sent["state"]
        self.assertEqual(
            set(state),
            {"state", "state_text", "options", "goal", "sim", "robot", "task", "phase", "error"},
        )
        self.assertEqual(state["options"], JUDGE_OPTIONS)
        self.assertIn("Judge the tweezer pick", state["goal"])
        self.assertEqual((state["phase"], state["robot"], state["sim"]), ("awaiting_label", "so102_amazinghand", "dry-run"))
        self.assertEqual(state["state"]["stage"], "hold")
        self.assertIn("Joints (position / target, deg):", state["state_text"])
        image = cv2.imdecode(np.frombuffer(sent["image"][0], np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(image.shape, (480, 1280, 3))  # front and wrist side by side
        self.assertEqual(cv2.imdecode(np.frombuffer(sent["image_front"][0], np.uint8), cv2.IMREAD_COLOR).shape[:2], (480, 640))
        self.assertEqual(len(sent["image_wrist"]), 1)
        self.assertEqual([e["event"] for e in sent["events"]], ["TRIAL_START"] + ["STAGE"] * 6)
        self.assertEqual([e["stage"] for e in sent["events"][1:]], list(PICK_STAGES[:6]))

        decision = {
            "type": "decision", "agent": "jev-omni", "options": JUDGE_OPTIONS,
            "probs": [0.9, 0.05, 0.03, 0.02], "choice": 0, "cmd": "success",
        }
        self.loop.on_decision(decision)
        log = self.loop.on_command("success")  # agent_node sends the chosen option back as it is
        self.assertEqual(log["executed"], ["label success"])
        self.finish()
        record = self.runner.last_record
        self.assertEqual((record["outcome"], record["labeled_by"]), ("success", "agent:jev-omni"))
        self.assertEqual(record["judge"]["probs"], [0.9, 0.05, 0.03, 0.02])
        self.assertEqual(record["judge"]["agent"], "jev-omni")
        self.assertEqual(record["reached_stage"], "hold")
        self.assertEqual(len(lines(self.runner.recorder.dir / "trials.jsonl")), 1)
        sent = self.drain()
        self.assertEqual([e["event"] for e in sent["events"]], ["STAGE"] * 3 + ["TRIAL_END"])
        final = sent["log"][-1]
        self.assertEqual((final["type"], final["trial"]["outcome"]), ("trial", "success"))
        self.assertNotIn("error", final)
        self.assertEqual(self.loop.phase, "idle")

    def test_answers_without_a_trial_and_unknown_commands(self):
        log = self.loop.on_command("label success")
        self.assertIn("no trial is waiting for a label", log["error"])
        log = self.loop.on_command("label banana")
        self.assertIn("unknown label", log["error"])
        for command in ("skill nonsense", "move 1 +10", "skill tweezer_pick extra", "label"):
            log = self.loop.on_command(command)
            self.assertIn("unknown command", log["error"])
        self.assertEqual(self.loop.on_command("help")["help"], COMMANDS)
        self.assertIn("nothing is running", self.loop.on_command("abort")["error"])
        self.assertEqual(self.loop.on_command("status")["executed"], ["status"])
        self.loop.pump()
        sent = self.drain()
        state = sent["state"][0]
        self.assertEqual(state["options"], IDLE_OPTIONS)
        self.assertEqual(state["phase"], "idle")
        self.assertFalse(state["state"]["armed"])
        self.assertEqual(state["state"]["outcome"], None)
        self.assertEqual(len(sent["log"]), 9)  # one per command

    def test_the_arm_is_not_touched_until_a_command_says_so(self):
        self.loop.pump()
        self.assertEqual(self.drain(), {})
        self.assertFalse(self.arm.connected)
        self.assertEqual(self.sent, [])

    def test_home_arms_the_arm_and_walks_it_home(self):
        log = self.loop.on_command("home")
        self.assertEqual(log["executed"], ["started"])
        self.finish()
        self.assertTrue(all(self.arm.torque.values()))
        self.assertTrue(self.loop.state_payload()["state"]["armed"])
        for j in RAISE_JOINTS:
            self.assertAlmostEqual(self.arm.goal[j], RAISED[j], delta=2)
        final = self.drain()["log"][-1]
        self.assertEqual((final["type"], final["executed"]), ("home", ["home"]))

    def test_a_second_trial_is_refused_while_the_arm_is_busy(self):
        self.loop.on_command("skill tweezer_pick")
        log = self.loop.on_command("skill tweezer_pick")
        self.assertIn("busy", log["error"])
        self.assertIn("busy", self.loop.on_command("home")["error"])
        self.loop.on_command("abort")
        self.finish()
        self.assertTrue(self.loop.error.startswith("abort:"))
        self.assertTrue(self.runner.closed)
        self.assertFalse(any(self.arm.torque.values()))
        # after an abort the node moves nothing until it is restarted
        log = self.loop.on_command("home")
        self.finish()
        self.assertEqual(log["executed"], ["started"])
        self.assertIn("closed", self.loop.error)

    def test_abort_at_the_hold_leaves_an_unlabeled_trial_and_puts_the_arm_down(self):
        self.loop.on_command("skill tweezer_pick")
        self.await_phase("awaiting_label")
        log = self.loop.on_command("abort")
        self.assertEqual(log["executed"], ["abort requested"])
        self.finish()
        record = self.runner.last_record
        self.assertEqual((record["outcome"], record["labeled_by"]), ("unlabeled", None))
        self.assertIn("abort while lowering", record["notes"])
        self.assertTrue(self.loop.error.startswith("abort: abort requested"))
        self.assertFalse(any(self.arm.torque.values()))
        self.assertFalse(any(self.runner.make_hand().c.torque))
        for j in RAISE_JOINTS:  # down at the start pose
            self.assertAlmostEqual(self.runner.goals[j], self.runner.start_pos[j], delta=2)

    def test_no_answer_leaves_the_trial_unlabeled(self):
        self.loop.label_timeout_s = 0.2
        self.loop.on_command("skill tweezer_pick")
        self.finish()
        record = self.runner.last_record
        self.assertEqual((record["outcome"], record["labeled_by"], record["judge"]), ("unlabeled", None, None))
        self.assertIsNone(self.loop.error)

    def test_shutdown_while_waiting_for_a_label(self):
        self.loop.on_command("skill tweezer_pick")
        self.await_phase("awaiting_label")
        quiet(self.loop.shutdown)
        self.assertFalse(self.loop.worker.is_alive())
        self.assertFalse(any(self.arm.torque.values()))
        self.assertTrue(self.runner.closed)
        self.assertEqual(self.runner.last_record["outcome"], "unlabeled")

    def test_a_label_by_command_without_a_decision(self):
        self.loop.on_command("skill tweezer_pick")
        self.await_phase("awaiting_label")
        self.loop.on_command("label slip")
        self.finish()
        record = self.runner.last_record
        self.assertEqual((record["outcome"], record["labeled_by"], record["judge"]), ("slip", "command", None))

    def test_runner_from_env(self):
        config = self.runner.out_dir / "p.json"
        env = {
            "ROBOT_DRY_RUN": "1", "ROBOT_OUT": str(self.runner.out_dir), "ROBOT_CONFIG": str(config),
            "ROBOT_NO_VIDEO": "1", "ROBOT_SIM_TOUCH_AT": "950", "ROBOT_HAND_PORT": "/dev/hand",
        }
        with mock.patch.dict(os.environ, env, clear=True), self.assertRaises(FileNotFoundError):
            robot_node.make_runner_from_env()  # --config points at a file that is not there yet
        TrialParams(pinch_index=33.0).save(config)
        with mock.patch.dict(os.environ, env, clear=True):
            runner = robot_node.make_runner_from_env()
        self.addCleanup(quiet, runner.close)
        self.assertTrue(runner.dry_run)
        self.assertFalse(runner.video)
        self.assertEqual(runner.params.pinch_index, 33.0)
        self.assertEqual(Path(runner.out_dir), self.runner.out_dir)
        with mock.patch.dict(os.environ, {"ROBOT_PORT": "/dev/arm", "ROBOT_HAND_PORT": "/dev/hand"}, clear=True):
            runner = robot_node.make_runner_from_env()
        self.assertFalse(runner.dry_run)  # no serial port is opened for this: only on setup()


class RecorderTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_two_sessions_in_one_second_do_not_collide(self):
        with mock.patch("tweezer_record.stamp", return_value="20261212_000000"):
            first = TrialRecorder(self.root, None)
            second = TrialRecorder(self.root, None)
        self.assertEqual(first.session, "20261212_000000")
        self.assertEqual(second.session, "20261212_000000_1")
        self.assertTrue((second.dir / "trials.jsonl").exists())
        first.close()
        second.close()

    def test_event_has_the_lt_mem_fields(self):
        recorder = TrialRecorder(self.root, None)
        recorder.event(trial=1, event="STAGE", stage="pinch", t=1.5)
        recorder.close()
        (event,) = lines(recorder.dir / "events.jsonl")
        self.assertEqual(
            event,
            {
                "schema": "tweezer_trial_event/v1", "session": recorder.session, "object": "tweezers", "from": None,
                "to": None, "displacement_m": None, "source": "tweezer_trial", "trial": 1, "event": "STAGE",
                "stage": "pinch", "t": 1.5,
            },
        )

    def test_trial_without_video_and_with_a_camera_that_gave_no_frame(self):
        cameras = FakeCameras()
        frame = cameras.snapshot()["wrist"]
        cameras.snapshot = lambda label="": {"front": None, "wrist": frame.copy()}
        recorder = TrialRecorder(self.root, cameras, video=False)
        record = recorder.begin_trial(1, "task")
        record.stage("hold", 1.0, {"goals_deg": {"shoulder_lift": 244.6}})
        written = record.finish("success", labeled_by="operator", reached_stage="hold", seconds=1.0, params={}, notes="")
        self.assertIsNone(written["video"])
        self.assertEqual(written["stages"][0]["snapshot"], {"wrist": "trial_001_hold_wrist.jpg"})
        self.assertTrue((recorder.dir / "trial_001_hold_wrist.jpg").exists())
        self.assertEqual(recorder.finished, 1)
        recorder.close()


class ParseLabelTest(unittest.TestCase):
    def test_answers(self):
        self.assertEqual(parse_label(None), ("unlabeled", None, ""))
        self.assertEqual(parse_label("success"), ("success", "operator", ""))
        self.assertEqual(parse_label(("slip", "fell", "jev-omni")), ("slip", "jev-omni", "fell"))
        self.assertEqual(parse_label(("no_grasp", "closed on nothing")), ("no_grasp", "operator", "closed on nothing"))
        self.assertEqual(parse_label("unlabeled"), ("unlabeled", None, ""))
        self.assertEqual(parse_label("nonsense"), ("unlabeled", None, "invalid label 'nonsense'"))


class FakeHardwareTest(unittest.TestCase):
    def test_clock_patch_is_undone_on_exit(self):
        clock = FakeClock()
        before = (arm_support_test.time, tweezer_trial.time)
        with clock.patched(arm_support_test, tweezer_trial):
            arm_support_test.time.sleep(0.5)
            self.assertIs(tweezer_trial.time, clock)
        self.assertEqual((arm_support_test.time, tweezer_trial.time), before)
        self.assertEqual(clock.now, 0.5)

    def test_hand_follows_its_goals_unless_pushed(self):
        clock = FakeClock()
        hand = fake_hand(clock)
        hand.hold_present()
        goals = hand.go([10.0] * 8, [60.0] * 8)
        self.assertGreater(max(hand.errors_deg(goals)), 9.9)  # nothing has moved yet
        clock.sleep(1.0)
        self.assertLess(max(hand.errors_deg(goals)), 0.01)
        hand.c.push_fn = lambda: 8.0
        clock.sleep(0.1)
        self.assertAlmostEqual(hand.errors_deg(goals)[0], 8.0, places=3)
        hand.c.push_fn = None
        clock.sleep(0.5)
        self.assertLess(max(hand.errors_deg(goals)), 0.01)
        hand.off()
        new_goals = hand.go([0.0] * 8, [60.0] * 8)
        clock.sleep(1.0)
        self.assertGreater(max(hand.errors_deg(new_goals)), 9.9)  # torque off: the fingers do not follow

    def test_bus_moves_only_with_torque_and_stops_at_a_block(self):
        clock = FakeClock()
        bus = FakeArmBus(clock)
        def lift():  # the servo moves while it is read, as on the real bus
            return bus.sync_read("Present_Position", "shoulder_lift")["shoulder_lift"]

        bus.connect()
        bus.sync_write("Goal_Position", {"shoulder_lift": 1500})
        clock.sleep(1.0)
        self.assertEqual(lift(), REST_POSE["shoulder_lift"])
        bus.enable_torque()
        clock.sleep(0.5)
        self.assertEqual(lift(), 1500)
        bus.blocked_below["shoulder_lift"] = 1300
        bus.sync_write("Goal_Position", {"shoulder_lift": 600})
        clock.sleep(2.0)
        self.assertEqual(lift(), 1300)
        self.assertEqual(bus.read("Max_Position_Limit", "shoulder_lift"), 2843)
        bus.disable_torque()
        self.assertFalse(any(bus.torque.values()))


if __name__ == "__main__":
    unittest.main()
