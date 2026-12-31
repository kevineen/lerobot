"""Tests for `hand_load_log.py` (T-01): the hand's simultaneous load/current recording.

Everything runs on the simulated hand (`hand_load_log.py none`), like the sibling tests of
`arm_load_log.py` in `test_servo_tools.py`.
"""

import contextlib
import csv
import io
import json
import math
import sys
import tempfile
import unittest
from collections import deque
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # local_tools/

import hand_load_log as loadlog

IDS = list(range(1, 9))


class Out(io.StringIO):
    """Captured stdout that still reports itself as a terminal (the tty checks read it)."""

    def isatty(self):
        return True


def run_tool(argv, sim=None):
    """main() with captured stdout. Returns (exit code, stdout, the SimHand used, log dir)."""
    out = Out()
    tmp = tempfile.TemporaryDirectory()
    sim = sim or loadlog.SimHand()
    with contextlib.redirect_stdout(out), mock.patch.object(loadlog, "SimHand", lambda: sim), mock.patch.object(
        loadlog, "open_rustypot", return_value=sim
    ):
        code = loadlog.main(argv)
    return code, out.getvalue(), sim, Path(tmp.name)


class ScriptedRunTest(unittest.TestCase):
    def test_full_protocol_writes_csv_and_summary(self):
        tmp = tempfile.TemporaryDirectory()
        try:
            argv = [
                "none",
                "--yes",
                "--script",
                "s0.2,c1,w50/25/0.2,q",
                "--still-s",
                "0.1",
                "--log-dir",
                tmp.name,
            ]
            code, out, sim, _ = run_tool(argv)
            self.assertEqual(code, 0)
            self.assertIn("torque OFF", out)
            csv_paths = sorted(Path(tmp.name).glob("hand_load_*.csv"))
            summary_paths = sorted(Path(tmp.name).glob("*_summary.json"))
            self.assertEqual(len(csv_paths), 1)
            self.assertEqual(len(summary_paths), 1)
            with csv_paths[0].open(newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[0], list(loadlog.CSV_COLUMNS))
            phases = {r[1] for r in rows[1:]}
            self.assertIn("still", phases)
            self.assertIn("cycle_open", phases)
            self.assertIn("cycle_close", phases)
            self.assertIn("weight", phases)
            weighted = [r for r in rows[1:] if r[1] == "weight"]
            self.assertTrue(weighted)
            self.assertEqual({r[13] for r in weighted}, {"50"})
            self.assertEqual({r[14] for r in weighted}, {"25"})
            unweighted = [r for r in rows[1:] if r[1] != "weight"]
            self.assertEqual({r[13] for r in unweighted}, {""})
            self.assertEqual({r[3] for r in rows[1:]}, {"index", "middle", "ring", "thumb"})
            data = json.loads(summary_paths[0].read_text(encoding="utf-8"))
            self.assertIn("protocol", data)
            self.assertEqual(data["protocol"]["middle_deg"], loadlog.HAND_MIDDLE)
            for phase in ("still", "cycle_open", "cycle_close", "weight"):
                self.assertIn(phase, data["phases"])
                for sid in map(str, IDS):
                    self.assertIn("current_raw_mean", data["phases"][phase][sid])
            self.assertEqual(data["fail_writes"], 0)
        finally:
            tmp.cleanup()

    def test_load_and_current_come_from_one_cycle(self):
        """Every logged cycle has both registers for all 8 servos - no half rows."""
        tmp = tempfile.TemporaryDirectory()
        try:
            code, out, sim, _ = run_tool(
                ["none", "--yes", "--script", "s0.1,q", "--log-dir", tmp.name]
            )
            self.assertEqual(code, 0)
            csv_path = next(Path(tmp.name).glob("hand_load_*.csv"))
            with csv_path.open(newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))[1:]
            self.assertTrue(rows)
            per_t = {}
            for r in rows:
                self.assertTrue(r[9], "load_pct empty")  # median row is complete
                self.assertTrue(r[10], "current_raw empty")
                per_t.setdefault(r[0], set()).add(int(r[2]))
            for servos in per_t.values():
                self.assertEqual(servos, set(IDS), "a cycle is missing a servo")
        finally:
            tmp.cleanup()

    def test_negative_load_is_decoded_not_a_huge_positive(self):
        tmp = tempfile.TemporaryDirectory()
        try:
            code, out, sim, _ = run_tool(["none", "--yes", "--script", "s0.1,q", "--log-dir", tmp.name])
            self.assertEqual(code, 0)
            csv_path = next(Path(tmp.name).glob("hand_load_*.csv"))
            with csv_path.open(newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))[1:]
            negatives = [r for r in rows if r[2] == "2" and r[8]]
            self.assertTrue(negatives)
            self.assertTrue(all(float(r[8]) <= 0 for r in negatives), "ID 2 load should decode negative")
        finally:
            tmp.cleanup()


    def test_present_deg_is_degrees_not_radians(self):
        """The bus hands positions out in radians; the CSV column must be degrees (middle ≈ -22.2)."""
        tmp = tempfile.TemporaryDirectory()
        try:
            code, out, sim, _ = run_tool(["none", "--yes", "--script", "s0.1,q", "--log-dir", tmp.name])
            self.assertEqual(code, 0)
            csv_path = next(Path(tmp.name).glob("hand_load_*.csv"))
            with csv_path.open(newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))[1:]
            first_id1 = next(r for r in rows if r[2] == "1")
            self.assertAlmostEqual(
                float(first_id1[5]), loadlog.HAND_MIDDLE[0], delta=2.0, msg="present_deg in degrees"
            )
            err = abs(float(first_id1[6]))
            self.assertLess(err, 4.0, "the hand holds the middle after connect, err stays small")
        finally:
            tmp.cleanup()


class SkipIdsTest(unittest.TestCase):
    """--skip-ids: a damaged finger (F-20261231-02) is held where it is and never commanded."""

    def test_cycle_leaves_skipped_servos_at_their_goal(self):
        tmp = tempfile.TemporaryDirectory()
        try:
            code, out, sim, _ = run_tool(
                ["none", "--yes", "--script", "s0.1,c1,q", "--skip-ids", "1", "2", "--log-dir", tmp.name]
            )
            self.assertEqual(code, 0)
            self.assertIn("skipping servos [1, 2]", out)
            for sid in (1, 2):
                self.assertAlmostEqual(
                    sim.goal[sid], loadlog.deg2rad(loadlog.HAND_MIDDLE[sid - 1]), msg=f"servo {sid} goal untouched"
                )
                self.assertAlmostEqual(
                    sim.present[sid], loadlog.deg2rad(loadlog.HAND_MIDDLE[sid - 1]), msg=f"servo {sid} never moved"
                )
            opened = any(abs(sim.present[i] - loadlog.deg2rad(loadlog.HAND_MIDDLE[i - 1])) > 0.05 for i in (3, 8))
            self.assertTrue(opened, "the healthy fingers did move")
        finally:
            tmp.cleanup()

    def test_skipped_servos_are_still_logged(self):
        tmp = tempfile.TemporaryDirectory()
        try:
            code, out, sim, _ = run_tool(
                ["none", "--yes", "--script", "s0.1,c1,q", "--skip-ids", "1", "2", "--log-dir", tmp.name]
            )
            self.assertEqual(code, 0)
            csv_path = next(Path(tmp.name).glob("hand_load_*.csv"))
            with csv_path.open(newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))[1:]
            logged_ids = {int(r[2]) for r in rows}
            self.assertEqual(logged_ids, set(IDS), "all 8 servos are logged, the skipped ones at their pose")
            data = json.loads(next(Path(tmp.name).glob("*_summary.json")).read_text(encoding="utf-8"))
            self.assertEqual(data["protocol"]["skip_ids"], [1, 2])
        finally:
            tmp.cleanup()


class ConsoleFormTest(unittest.TestCase):
    def test_commands_in_both_spellings(self):
        cases = [
            ("q", ("quit", None)),
            ("p", ("print", None)),
            ("?", ("help", None)),
            ("s", ("still", None)),
            ("s 5", ("still", 5.0)),
            ("s5", ("still", 5.0)),
            ("c", ("cycle", None)),
            ("c 2", ("cycle", 2)),
            ("c2", ("cycle", 2)),
            ("w 50", ("weight", (50.0, 30.0, None))),
            ("w 50 25", ("weight", (50.0, 25.0, None))),
            ("w 50 25 3", ("weight", (50.0, 25.0, 3.0))),
            ("w50/25/3", ("weight", (50.0, 25.0, 3.0))),
            ("w50", ("weight", (50.0, 30.0, None))),
            ("w junk", ("unknown", "w junk")),
            ("x9", ("unknown", "x9")),
            ("", ("noop", None)),
        ]
        for line, want in cases:
            self.assertEqual(loadlog.parse_command(line), want, f"line {line!r}")


class MedianTest(unittest.TestCase):
    def test_one_off_reading_cannot_pass(self):
        def state(current):
            s = {"t_s": 0.0}
            for field in loadlog.STATE_FIELDS:
                s[field] = {i: 10.0 for i in IDS}
            s["current_raw"] = {i: current for i in IDS}
            return s

        median = loadlog.median_state((state(10.0), state(10.0), state(5000.0)))
        self.assertEqual(median["current_raw"][1], 10.0)
        self.assertEqual(median["current_raw"][5], 10.0)

    def test_servo_that_never_answered_stays_nan(self):
        def state(current):
            s = {"t_s": 0.0}
            for field in loadlog.STATE_FIELDS:
                s[field] = {i: 10.0 for i in IDS}
            s["current_raw"] = {i: current for i in IDS}
            return s

        states = []
        for v in (10.0, 10.0, 10.0):
            s = state(v)
            s["current_raw"][4] = math.nan
            states.append(s)
        median = loadlog.median_state(tuple(states))
        self.assertTrue(math.isnan(median["current_raw"][4]))
        self.assertEqual(median["current_raw"][3], 10.0)


class GuardTest(unittest.TestCase):
    def test_low_voltage_pauses_and_recovers_without_touching_torque(self):
        sim = loadlog.SimHand()
        tmp = tempfile.TemporaryDirectory()
        try:
            logger = loadlog.HandLoadLog(
                sim,
                csv_path=Path(tmp.name) / "x.csv",
                still_s=0.3,
                hz=200.0,
                guard=loadlog.Guard(trips=(("volt_v", 4.7, "below", 0.05),)),
            )
            logger.recovery_max_s = 1.0
            sim.sync_write_torque_enable(IDS, [True] * 8)
            logger.goal = dict(sim.goal)
            baseline = len(sim.writes)
            sim.sync_read_present_voltage = lambda ids: [40] * len(ids)  # 4.0 V: below the 4.7 V trip
            logger.record(0.3, deque(maxlen=3))
            self.assertTrue(logger.guard.events, "a low-voltage pause should have been recorded")
            new_torque_writes = [w for w in sim.writes[baseline:] if w[0] == "torque"]
            self.assertEqual(new_torque_writes, [], "the guard must never write the torque")
            # Recover: back to a healthy voltage, the guard clears.
            sim.sync_read_present_voltage = lambda ids: [50] * len(ids)
            logger.wait_recovery(deque(maxlen=3), max_s=5.0)
            self.assertIsNone(logger.guard.tripped)
        finally:
            tmp.cleanup()

    def test_median_filter_keeps_one_wild_reading_off_the_guard(self):
        sim = loadlog.SimHand()
        guard = loadlog.Guard(trips=(("temp_c", 60.0, "above", 0.3),))
        real = sim.sync_read_present_temperature
        calls = {"n": 0}

        def spikey(ids):
            calls["n"] += 1
            values = real(ids)
            if calls["n"] == 2:
                return [95.0] * len(ids)  # one wildly off answer
            return values

        sim.sync_read_present_temperature = spikey
        logger = loadlog.HandLoadLog(sim, csv_path=Path(tempfile.mkdtemp()) / "x.csv", hz=200.0, guard=guard)
        logger.goal = dict(sim.goal)
        logger.record(0.3, deque(maxlen=3))
        self.assertIsNone(guard.tripped, "a single off reading must not trip the guard")
        self.assertEqual(guard.events, [])


class FailureTest(unittest.TestCase):
    def test_a_failed_write_holds_the_goals_and_never_cuts_torque(self):
        sim = loadlog.SimHand()
        sim.sync_write_torque_enable(IDS, [True] * 8)
        logger = loadlog.HandLoadLog(sim, csv_path=Path(tempfile.mkdtemp()) / "x.csv")
        logger.goal = dict(sim.goal)
        sim.fail_next_write = True
        reason = logger.move([-logger.open_angle] * 8)
        self.assertIsNotNone(reason, "move() should report the failed send")
        self.assertEqual([sim.goal[i] for i in IDS], [dict(loadlog.SimHand().goal)[i] for i in IDS], "goals held")
        self.assertEqual([w for w in sim.writes if w[0] == "torque"], [("torque", IDS, [True] * 8)])
        self.assertEqual(logger.fail_writes, 1)

    def test_disconnect_switches_torque_off_even_after_failures(self):
        sim = loadlog.SimHand()
        sim.sync_write_torque_enable(IDS, [True] * 8)
        logger = loadlog.HandLoadLog(sim, csv_path=Path(tempfile.mkdtemp()) / "x.csv")
        sim.fail_next_write = True
        logger.disconnect()
        last = sim.writes[-1]
        self.assertEqual((last[0], last[2]), ("torque", [False] * 8), "the ending still frees the fingers")


class FlakyReadTest(unittest.TestCase):
    """A sporadic packet error must not kill a register (real session 2026-12-31: three died)."""

    def flaky(self, fail_calls):
        """A SimHand whose `sync_read_present_load` fails on the given call numbers (1-based)."""
        sim = loadlog.SimHand()
        real = sim.sync_read_present_load
        calls = {"n": 0}

        def flaky_read(ids):
            calls["n"] += 1
            if calls["n"] in fail_calls:
                raise RuntimeError(f"motor 7: Checksum error")
            return real(ids)

        sim.sync_read_present_load = flaky_read
        return sim

    def test_one_off_error_is_retried_and_the_register_survives(self):
        sim = self.flaky({2})  # the retry (call 2) fails, call 3 answers again
        logger = loadlog.HandLoadLog(sim, csv_path=Path(tempfile.mkdtemp()) / "x.csv", hz=200.0)
        logger.goal = dict(sim.goal)
        from collections import deque

        logger.record(0.15, deque(maxlen=3))
        self.assertNotIn("sync_read_present_load", logger.broken_reads)
        self.assertEqual(logger.read_fail_streak["sync_read_present_load"], 0)  # reset by the success
        latest = logger.sample()
        self.assertTrue(any(math.isfinite(v) for v in latest["load"].values()), "load is read again")

    def test_register_is_dropped_only_after_ten_consecutive_failures(self):
        sim = loadlog.SimHand()
        calls = {"n": 0}

        def always_fails(ids):
            calls["n"] += 1
            raise RuntimeError("motor 8: Operation timed out")

        sim.sync_read_present_current = always_fails
        logger = loadlog.HandLoadLog(sim, csv_path=Path(tempfile.mkdtemp()) / "x.csv", hz=200.0)
        logger.goal = dict(sim.goal)
        from collections import deque

        for _ in range(9):
            logger._call("sync_read_present_current")
        self.assertNotIn("sync_read_present_current", logger.broken_reads)  # 9 cycles: still trying
        calls_before = calls["n"]
        logger._call("sync_read_present_current")
        self.assertIn("sync_read_present_current", logger.broken_reads)
        self.assertEqual(calls["n"], calls_before + 2)  # the 10th call still retried once, then was dropped
        values = logger._call("sync_read_present_current")
        self.assertIsNone(values)


class CliGuardTest(unittest.TestCase):
    def test_real_mode_needs_a_terminal(self):
        with mock.patch("sys.stdin", **{"isatty.return_value": False}), mock.patch(
            "sys.stdout", **{"isatty.return_value": False}
        ):
            code, out, _, _ = run_tool(["/dev/ttyUSB0"])
            self.assertEqual(code, 2)
            self.assertIn("対話ターミナル", out)

    def test_scripted_run_requires_yes(self):
        code, out, _, _ = run_tool(["none", "--script", "s1,q"])
        self.assertEqual(code, 2)
        self.assertIn("--yes", out)

    def test_cancelled_confirmation_leaves_torque_off(self):
        real_tty = mock.patch.multiple(
            sys, stdin=mock.Mock(isatty=lambda: True), stdout=mock.Mock(isatty=lambda: True)
        )
        with real_tty, mock.patch("builtins.input", return_value="no"):
            code, out, sim, _ = run_tool(["/dev/ttyUSB0"])
        self.assertEqual(code, 0)
        self.assertIn("cancelled", out)
        torque_writes = [w for w in sim.writes if w[0] == "torque"]
        self.assertEqual(
            torque_writes,
            [("torque", IDS, [False] * 8)],
            "cancelled before connect: the ending may only release the fingers",
        )


if __name__ == "__main__":
    unittest.main()
