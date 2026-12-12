"""Unit tests for the servo tools, without hardware.

Covers `servo_snapshot.py`, `servo_register_copy.py` and `arm_load_log.py` (with its simulated
arm). Run from the fork root:

    .venv/bin/python -m unittest discover -s local_tools/tests
"""

import contextlib
import csv
import io
import json
import math
import signal
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # local_tools/

import arm_load_log as loadlog
import servo_register_copy as regcopy
import servo_snapshot as snapshot
from servo_common import SNAPSHOT_REGISTERS, TUNING_REGISTERS, deg2rad

IDS = [1, 2, 3, 4, 5]
ALL_REGISTERS = sorted({name for name, _ in SNAPSHOT_REGISTERS} | set(TUNING_REGISTERS))


class FakeController:
    """Answers every sync_read_<register> from values[id][register] and records the writes."""

    def __init__(self, models):
        self.models = dict(models)
        self.values = {i: {"torque_enable": False, **dict.fromkeys(ALL_REGISTERS, 0)} for i in models}
        for i, model in models.items():
            self.values[i]["model_number"] = model
        self.writes = []
        self.closed = False

    def scan(self):
        return dict(self.models)

    def __getattr__(self, name):
        if name.startswith("sync_read_"):
            register = name[len("sync_read_") :]
            return lambda ids: [self.values[i][register] for i in ids]
        if name.startswith("sync_write_"):
            register = name[len("sync_write_") :]

            def write(ids, values):
                self.writes.append((register, list(ids), list(values)))
                for i, v in zip(ids, values, strict=True):
                    self.values[i][register] = v

            return write
        raise AttributeError(name)

    def close(self):
        self.closed = True


def run_quiet(function, *args, **kwargs):
    """Call `function` with stdout captured. Returns (result, printed text)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = function(*args, **kwargs)
    return result, out.getvalue()


# ---------------------------------------------------------------- servo_snapshot


class SnapshotTest(unittest.TestCase):
    def test_reads_every_register_and_renders_units(self):
        c = FakeController({1: 2057, 2: 2825})
        c.values[2]["present_position"] = math.pi / 2
        c.values[2]["present_voltage"] = 124
        taken = snapshot.take_snapshot(c, [1, 2])
        self.assertEqual(set(taken), {name for name, _ in SNAPSHOT_REGISTERS})
        table = snapshot.render_table(taken, [1, 2])
        for text in ("sts3235", "sts3250", "90.0", "12.4"):
            self.assertIn(text, table)
        rows = snapshot.servo_rows(taken, [1, 2])
        self.assertEqual(rows["2"]["joint"], "shoulder_lift")
        self.assertEqual(rows["2"]["model"], "sts3250")

    def test_unanswered_register_is_marked(self):
        class Dumb(FakeController):
            def sync_read_present_current(self, ids):
                raise OSError("timeout")

        taken = snapshot.take_snapshot(Dumb({3: 2825}), [3])
        self.assertIn("OSError", taken["present_current"]["values"][3]["error"])
        self.assertIn("OSError", snapshot.render_table(taken, [3]))

    def test_present_state_is_read_three_times(self):
        # What the real servos do: 33 C, then one reading of 56 C, then 34 C.
        class Spikey(FakeController):
            reads = 0

            def sync_read_present_temperature(self, ids):
                self.reads += 1
                return [56 if self.reads == 2 else 33 + i for i in ids]

        taken = snapshot.take_snapshot(Spikey({2: 2825, 3: 2825}), [2, 3])
        self.assertEqual(taken["present_temperature"]["values"], {2: 35, 3: 36})
        self.assertEqual(snapshot.median_reading([[{"error": "x"}], [{"error": "x"}]], [1]), [{"error": "x"}])

    def test_negative_load_comes_back_with_its_sign(self):
        # Read on the real arm: 1040 with no current drawn. Without the sign that is 102 %.
        class Pulling(FakeController):
            def sync_read_present_load(self, ids):
                return [1040 if i == 2 else 96 for i in ids]

        taken = snapshot.take_snapshot(Pulling({2: 2825, 3: 2825}), [2, 3])
        self.assertEqual(taken["present_load"]["values"], {2: -16, 3: 96})
        self.assertIn("-16", snapshot.render_table(taken, [2, 3]))

    def test_diff_reports_only_changed_registers(self):
        old = {"servos": {"4": {"joint": "wrist_flex", "model": "sts3235", "p_coefficient": 32, "present_position": 0.1}}}
        new = {
            "servos": {
                "4": {"joint": "wrist_flex", "model": "sts3250", "p_coefficient": 64, "present_position": 0.1},
                "5": {"joint": "wrist_roll", "p_coefficient": 32},
            }
        }
        self.assertEqual(snapshot.diff_snapshots(old, new), ["ID 4 (wrist_flex).p_coefficient: 32 -> 64"])
        self.assertEqual(
            snapshot.diff_snapshots(new, old),
            ["ID 4 (wrist_flex).p_coefficient: 64 -> 32", "ID 5: not in the new snapshot"],
        )
        self.assertEqual(snapshot.diff_snapshots(old, old), [])

    def test_cli_diff(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / name for name in ("a.json", "b.json"))
            a.write_text(json.dumps({"servos": {"2": {"p_coefficient": 1}}}), encoding="utf-8")
            b.write_text(json.dumps({"servos": {"2": {"p_coefficient": 2}}}), encoding="utf-8")
            code, out = run_quiet(snapshot.main, ["--diff", str(a), str(b)])
        self.assertEqual(code, 0)
        self.assertIn("ID 2 (-).p_coefficient: 1 -> 2", out)

    def test_out_cannot_be_shared_by_two_ports(self):
        with mock.patch.object(snapshot, "open_rustypot") as opener:
            opener.side_effect = AssertionError("the ports must not be opened")
            with self.assertRaises(SystemExit) as raised, contextlib.redirect_stderr(io.StringIO()):
                snapshot.main(["/dev/a", "/dev/b", "--out", "x.json"])
        self.assertEqual(raised.exception.code, 2)


# ---------------------------------------------------------------- servo_register_copy


class RegisterCopyTest(unittest.TestCase):
    def setUp(self):
        self.c = FakeController({2: 2825, 3: 2825, 4: 2825, 5: 2825})
        self.c.values[3]["p_coefficient"] = 40
        self.c.values[3]["overload_torque"] = 60

    def copy(self, targets, registers=None, **options):
        return run_quiet(
            regcopy.copy_registers,
            self.c,
            3,
            targets,
            list(TUNING_REGISTERS) if registers is None else registers,
            **{"write": True, "allow_model_mismatch": False, **options},
        )

    def test_dry_run_writes_nothing(self):
        code, out = self.copy([4, 5], write=False)
        self.assertEqual((code, self.c.writes), (0, []))
        self.assertIn("dry run", out)
        self.assertIn("p_coefficient", out)

    def test_write_reaches_targets_and_reads_back(self):
        code, out = self.copy([4, 5])
        self.assertEqual(code, 0)
        self.assertEqual(self.c.values[4]["p_coefficient"], 40)
        self.assertEqual(self.c.values[5]["overload_torque"], 60)
        self.assertEqual(self.c.values[2]["p_coefficient"], 0)  # not a target
        self.assertIn("matches the reference", out)
        self.assertIn("cycle the power", out)

    def test_refuses_model_mismatch(self):
        self.c.models[4] = self.c.values[4]["model_number"] = 2057
        code, out = self.copy([4, 5])
        self.assertEqual((code, self.c.writes), (2, []))
        self.assertIn("model differs", out)
        code, _ = self.copy([4], ["p_coefficient"], allow_model_mismatch=True)
        self.assertEqual((code, self.c.values[4]["p_coefficient"]), (0, 40))

    def test_refuses_when_a_servo_has_torque(self):
        self.c.values[5]["torque_enable"] = True
        code, out = self.copy([4, 5])
        self.assertEqual((code, self.c.writes), (2, []))
        self.assertIn("torque is on", out)

    def test_refuses_missing_or_self_target(self):
        self.assertEqual(self.copy([7])[0], 2)
        self.assertEqual(self.copy([3])[0], 2)
        self.assertEqual(self.c.writes, [])

    def test_unreadable_reference_value_is_skipped_and_reported(self):
        self.c.sync_read_d_coefficient = mock.Mock(side_effect=OSError("timeout"))
        code, out = self.copy([4], ["p_coefficient", "d_coefficient"])
        self.assertEqual(code, 1)
        self.assertEqual(self.c.values[4]["p_coefficient"], 40)
        self.assertEqual([w[0] for w in self.c.writes], ["p_coefficient"])
        self.assertIn("skipped", out)

    def test_write_flag_needs_a_terminal(self):
        with mock.patch.object(sys, "stdin") as stdin:
            stdin.isatty.return_value = False
            code, out = run_quiet(regcopy.main, ["/dev/does-not-exist", "--write"])
        self.assertEqual(code, 2)
        self.assertIn("interactive terminal", out)


# ---------------------------------------------------------------- arm_load_log


class ParseCommandTest(unittest.TestCase):
    def test_commands(self):
        cases = {
            "+": ("jog", (None, 1)),
            "- 3": ("jog", (None, -3)),
            "4+": ("jog", (4, 1)),
            "4- 2": ("jog", (4, -2)),
            "j 3": ("select", 3),
            "m up": ("mark", "up"),
            "m": ("mark", ""),
            "a p1": ("append", "p1"),
            "q": ("quit", None),
            "p": ("print", None),
            "?": ("help", None),
            "": ("noop", None),
            "zzz": ("unknown", "zzz"),
        }
        for line, expected in cases.items():
            with self.subTest(line=line):
                self.assertEqual(loadlog.parse_command(line), expected)
        self.assertEqual(loadlog.parse_command("w /tmp/p.yaml"), ("save", Path("/tmp/p.yaml")))
        self.assertEqual(loadlog.parse_command("l /tmp/p.yaml"), ("load", Path("/tmp/p.yaml")))


class GuardTest(unittest.TestCase):
    @staticmethod
    def sample(volt=12.4, temp=30.0, load=10.0, sid=2):
        return {
            "volt_v": dict.fromkeys(IDS, volt),
            "temp_c": dict.fromkeys(IDS, temp),
            "load_pct": {i: load if i == sid else 0.0 for i in IDS},
        }

    def test_load_trips_after_one_second_and_clears(self):
        guard = loadlog.Guard()
        self.assertIsNone(guard.update(self.sample(load=90.0), 0.0))
        self.assertIsNone(guard.update(self.sample(load=90.0), 0.5))
        self.assertIsNone(guard.tripped)
        reason = guard.update(self.sample(load=95.0), 1.05)
        self.assertEqual(reason, "ID 2 load_pct 95 %")
        self.assertEqual(guard.tripped, reason)
        self.assertIsNone(guard.update(self.sample(load=99.0), 2.0))  # same trip, not reported again
        self.assertIsNone(guard.update(self.sample(), 2.1))
        self.assertIsNone(guard.tripped)

    def test_short_load_peak_does_not_trip(self):
        guard = loadlog.Guard()
        for t, load in ((0.0, 99.0), (0.5, 0.0), (0.9, 99.0)):
            self.assertIsNone(guard.update(self.sample(load=load), t))
        self.assertIsNone(guard.tripped)

    def test_voltage_and_temperature_must_last(self):
        guard = loadlog.Guard()
        for t in (0.0, 0.1, 0.2):
            self.assertIsNone(guard.update(self.sample(volt=10.0), t))
        self.assertEqual(guard.update(self.sample(volt=10.0), 0.3), "ID 1 volt_v 10 V")
        self.assertIsNone(guard.update(self.sample(), 0.4))
        self.assertIsNone(guard.tripped)
        for t in (1.0, 1.1, 1.2):
            self.assertIsNone(guard.update(self.sample(temp=65.0), t))
        self.assertEqual(guard.update(self.sample(temp=65.0), 1.3), "ID 1 temp_c 65 C")

    def test_one_off_reading_does_not_trip(self):
        # What the real servos do: 33 C, then one reading of 56 C, then 33 C again.
        guard = loadlog.Guard()
        for n, temp in enumerate([33.0, 56.0, 33.0, 34.0, 10.0, 33.0, 33.0]):
            self.assertIsNone(guard.update(self.sample(temp=temp), 0.1 * n))
        self.assertIsNone(guard.tripped)

    def test_nan_readings_do_not_trip(self):
        nan = self.sample(volt=math.nan, temp=math.nan, load=math.nan)
        self.assertIsNone(loadlog.Guard().update(nan, 0.0))


class MedianStateTest(unittest.TestCase):
    @staticmethod
    def state(**changes):
        state = {"t_s": 0.0, **{field: dict.fromkeys(IDS, 10.0) for field in loadlog.STATE_FIELDS}}
        return state | changes

    def test_single_off_reading_cannot_pass(self):
        good = self.state()
        spike = self.state(t_s=0.1, temp_c=dict.fromkeys(IDS, 99.0))
        last = self.state(t_s=0.2, load_pct={i: (math.nan if i == 3 else 10.0) for i in IDS})
        state = loadlog.median_state([good, spike, last])
        self.assertEqual(state["t_s"], 0.2)  # stamped with the newest sample
        self.assertEqual(state["temp_c"], dict.fromkeys(IDS, 10.0))
        self.assertEqual(state["load_pct"][3], 10.0)  # the two readings that came

    def test_servo_that_never_answered_stays_nan(self):
        silent = self.state(load={i: (math.nan if i == 4 else 7.0) for i in IDS})
        state = loadlog.median_state([silent, silent, silent])
        self.assertTrue(math.isnan(state["load"][4]))
        self.assertEqual(state["load"][2], 7.0)
        self.assertEqual(loadlog._numbers([1, None], IDS), [1.0, math.nan, math.nan, math.nan, math.nan])
        self.assertEqual(loadlog._numbers(None, IDS), [math.nan] * 5)
        self.assertEqual((loadlog._text(math.nan, ".1f"), loadlog._text(12.5, ".1f")), ("", "12.5"))


class JogTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.sim = loadlog.SimArm()
        self.logger = loadlog.LoadLogger(self.sim, IDS, csv_path=Path(self.tmp.name) / "x.csv")
        self.logger.connect()
        self.addCleanup(run_quiet, self.logger.disconnect)

    def test_step_is_clamped_and_selected(self):
        self.assertEqual(self.logger.jog(2, 1), "joint 2 goal +2.0 deg")
        self.assertEqual(self.logger.jog(2, 10), "joint 2 goal +7.0 deg")  # capped at --max-step-deg
        self.assertEqual(self.logger.selected, 2)
        self.assertEqual(self.logger.jog(9), "no servo 9")

    def test_limit_is_respected(self):
        for _ in range(80):
            self.logger.jog(4, 1)
            self.sim.settle()  # let the servo catch up with its goal
        self.assertIn("at its limit", self.logger.jog(4, 1))
        self.assertLessEqual(self.logger.goal[4], self.logger.high[4] + 1e-12)

    def test_quick_jogs_outrun_the_servo_and_are_refused(self):
        # 20 steps of 2 deg = 40 deg of goal, but the servo needs time to get there
        answers = [self.logger.jog(3, 1) for _ in range(20)]
        self.assertTrue(any("not where its goal says" in a for a in answers))
        self.assertEqual(self.logger.goal[3], deg2rad(30.0))  # the 16th step was refused
        self.sim.settle(2.0)
        self.assertLess(self.logger.goal[3] - self.sim.present[3], deg2rad(2.0))  # only the sag is left
        self.assertEqual(self.logger.jog(3, 1), "joint 3 goal +32.0 deg")

    def test_refused_when_joint_left_its_goal(self):
        self.sim.present[3] = self.sim.goal[3] + deg2rad(40)
        self.assertIn("refused", self.logger.jog(3, 1))
        self.assertEqual(self.sim.goal[3], 0.0)

    def test_refused_while_guard_tripped(self):
        self.logger.guard.tripped = "ID 2 temp_c 70 C"
        self.assertEqual(self.logger.jog(2, 1), "refused: ID 2 temp_c 70 C")
        self.logger.guard.tripped = None
        self.assertEqual(self.logger.jog(2, 1), "joint 2 goal +2.0 deg")

    def test_negative_load_is_not_a_reading_over_100_percent(self):
        self.assertEqual([loadlog.decode_load(v) for v in (0, 96, 1023, 1024, 1040, 2047)], [0, 96, 1023, 0, -16, -1023])
        self.assertTrue(math.isnan(loadlog.decode_load(math.nan)))
        self.assertAlmostEqual(loadlog.load_percent(1040), 100.0 * 16 / 1024)
        self.assertGreater(loadlog.SimArm().sync_read_present_load([3])[0], 1023)  # the simulated elbow pulls
        state = self.logger.sample()
        self.assertLess(state["load"][3], 0)
        self.assertLess(state["load_pct"][3], 100.0)

    def test_torque_came_on_with_a_hold(self):
        self.assertEqual(self.sim.writes[0], ("goal", IDS, [0.0] * 5))
        self.assertEqual(self.sim.writes[1], ("torque", IDS, [True] * 5))

    def test_pose_comes_also_in_the_model_frame(self):
        # The real arm: shoulder_lift -150..+70 deg, so its zero is 40 deg off the range centre.
        self.logger.low[2], self.logger.high[2] = deg2rad(-150.0), deg2rad(70.0)
        self.logger.jog(2, 1)
        self.logger.jog(3, -2)
        text = self.logger.append_pose("p")
        self.assertIn("--pose p:42,-4,0", text)
        self.assertEqual(self.logger.poses[0]["q_deg"], [0.0, 2.0, -4.0, 0.0, 0.0])
        self.assertEqual(self.logger.poses[0]["q_model_deg"], [0.0, 42.0, -4.0, 0.0, 0.0])

    def test_summary_leaves_out_readings_that_never_came(self):
        state = {"t_s": 0.0, "err_deg": dict.fromkeys(IDS, 1.0), "load_pct": dict.fromkeys(IDS, 20.0)}
        state |= {"temp_c": dict.fromkeys(IDS, 31.0), "volt_v": dict.fromkeys(IDS, math.nan)}
        state["load_pct"][3] = math.nan
        self.logger.samples = [("up", state)]
        servo = self.logger.summary()["up"]
        self.assertIsNone(servo["3"]["max_load_pct"])
        self.assertEqual(servo["3"]["temp_c"], [31.0, 31.0])
        self.assertIsNone(servo["2"]["min_volt_v"])
        json.dumps(servo)  # no NaN ends up in the file
        line = next(line for line in self.logger.print_summary().splitlines() if "elbow_flex" in line)
        self.assertRegex(line, r"up\s+3\s+elbow_flex\s+1\.00\s+-\s+31\.0-31\.0\s+-$")

    def test_log_ignores_a_servo_answered_once_with_rubbish(self):
        logger = loadlog.LoadLogger(SpikeyArm(), IDS, csv_path=Path(self.tmp.name) / "spike.csv", hz=200)
        logger.connect()
        self.addCleanup(run_quiet, logger.disconnect)
        logger.start()
        time.sleep(0.3)
        logger.stop_event.set()
        logger.thread.join(2.0)
        self.assertGreater(len(logger.samples), 20)
        self.assertLess(max(s["temp_c"][2] for _, s in logger.samples), 40.0)
        self.assertIsNone(logger.guard.tripped)

    def test_refused_when_joint_does_not_say_where_it_is(self):
        with mock.patch.object(self.sim, "sync_read_present_position", return_value=[None]):
            self.assertIn("refused", self.logger.jog(3, 1))
        self.assertEqual(self.sim.goal[3], 0.0)

    def test_torque_stays_off_when_a_position_is_missing(self):
        sim = loadlog.SimArm()
        with mock.patch.object(sim, "sync_read_present_position", return_value=[0.0, None, 0.0, 0.0, 0.0]):
            logger = loadlog.LoadLogger(sim, IDS, csv_path=Path(self.tmp.name) / "y.csv")
            with self.assertRaises(SystemExit):
                logger.connect()
        self.assertEqual(sim.writes, [])  # neither a goal nor torque was written

    def test_pose_move_stops_when_the_guard_trips(self):
        self.logger.guard.tripped = "ID 2 load_pct 90 %"
        self.assertEqual(self.logger.goto([0.0, 20.0, 0.0, 0.0, 0.0]), "ID 2 load_pct 90 %")
        self.assertEqual(self.sim.goal[2], 0.0)
        self.logger.guard.tripped = None
        self.assertIsNone(self.logger.goto([0.0, 0.75, 0.0, 0.0, 0.0]))  # one 15 deg/s step of 50 ms
        self.assertAlmostEqual(self.sim.goal[2], deg2rad(0.75))


class SpikeyArm(loadlog.SimArm):
    """Answers the 4th, 15th and 40th temperature read with a bogus value, as the real servos do."""

    def __init__(self):
        super().__init__()
        self.reads = 0

    def sync_read_present_temperature(self, ids):
        self.reads += 1
        return [v + 40 if self.reads in (4, 15, 40) else v for v in super().sync_read_present_temperature(ids)]

    def test_summary_uses_only_marked_samples(self):
        plain = {"t_s": 0.0, "err_deg": dict.fromkeys(IDS, 9.0), "load_pct": dict.fromkeys(IDS, 99.0)}
        plain |= {"temp_c": dict.fromkeys(IDS, 50.0), "volt_v": dict.fromkeys(IDS, 12.4)}
        marked = {"t_s": 1.0, "err_deg": dict.fromkeys(IDS, 1.5), "load_pct": dict.fromkeys(IDS, 20.0)}
        marked |= {"temp_c": dict.fromkeys(IDS, 31.0), "volt_v": dict.fromkeys(IDS, 12.1)}
        self.logger.samples = [("", plain), ("up", marked), ("up", marked)]
        servo = self.logger.summary()["up"]["3"]
        self.assertEqual(servo["joint"], "elbow_flex")
        self.assertEqual(
            servo,
            {
                "joint": "elbow_flex",
                "samples": 2,
                "max_abs_err_deg": 1.5,
                "max_load_pct": 20.0,
                "temp_c": [31.0, 31.0],
                "min_volt_v": 12.1,
            },
        )


class PoseListTest(unittest.TestCase):
    def test_round_trip_and_validation(self):
        poses = [{"name": "compact", "q_deg": [0.0, 44.0, -117.5, 82.0, 0.0]}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "poses.yaml"
            loadlog.save_poses(path, IDS, poses)
            self.assertEqual(loadlog.load_poses(path, IDS), poses)
            with self.assertRaises(ValueError):
                loadlog.load_poses(path, [1, 2, 3])
            bad = Path(tmp) / "bad.yaml"
            bad.write_text("ids: [1, 2, 3, 4, 5]\nunit: deg\nposes:\n- name: x\n  q_deg: [0, 0]\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                loadlog.load_poses(bad, IDS)


class DryRunTest(unittest.TestCase):
    """`arm_load_log.py none` end to end on the simulated arm."""

    FAST = ["--hz", "50", "--hold-s", "0.1", "--ramp-deg-s", "400"]

    def run_main(self, tmp, extra, script="q"):
        args = ["none", "--script", script, "--log-dir", tmp, *self.FAST, *extra]
        code, out = run_quiet(loadlog.main, args)
        files = {p.name: p.read_text(encoding="utf-8") for p in Path(tmp).iterdir()}
        csv_name = next(n for n in files if n.endswith(".csv"))
        summary_name = next(n for n in files if n.endswith("_summary.json"))
        return code, out, files[csv_name], json.loads(files[summary_name]), files

    def test_script_jogs_marks_and_saves_a_pose(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = f"j 2,+,m up,a p1,w {tmp}/poses.yaml,?"
            code, out, csv_text, summary, files = self.run_main(tmp, ["--tag", "pre"], script)
        self.assertEqual(code, 0)
        self.assertIn("torque OFF", out)
        self.assertIn("joint 2 goal +2.0 deg", out)
        self.assertIn(loadlog.HELP, out)
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        self.assertEqual(list(rows[0]), list(loadlog.LOG_COLUMNS))
        self.assertEqual(len({r["id"] for r in rows if r["marker"] == "up"}), 5)
        self.assertEqual(list(summary["samples"]), ["up"])
        servo = summary["samples"]["up"]["2"]
        self.assertEqual(servo["joint"], "shoulder_lift")
        self.assertGreaterEqual(servo["samples"], 1)
        self.assertEqual(
            summary["poses"],
            [{"name": "p1", "q_deg": [0.0, 2.0, 0.0, 0.0, 0.0], "q_model_deg": [0.0, 2.0, 0.0, 0.0, 0.0]}],
        )
        self.assertIn("name: p1", files["poses.yaml"])
        self.assertIn("up", out)  # the printed summary

    def test_pose_list_is_visited_and_sampled(self):
        poses = [{"name": "a", "q_deg": [0, 10, 0, 0, 0]}, {"name": "b", "q_deg": [0, 20, 0, 0, 0]}]
        with tempfile.TemporaryDirectory() as tmp:
            loadlog.save_poses(Path(tmp) / "poses.yaml", IDS, poses)
            code, out, _, summary, _ = self.run_main(tmp, ["--poses", f"{tmp}/poses.yaml"], "p,l /nonexistent.yaml,q")
        self.assertEqual(code, 0)
        self.assertEqual(list(summary["samples"]), ["a", "b"])
        self.assertIn("cannot load", out)

    def test_real_mode_needs_a_terminal(self):
        with mock.patch.object(sys, "stdin") as stdin, mock.patch.object(loadlog, "open_rustypot") as opener:
            stdin.isatty.return_value = False
            opener.side_effect = AssertionError("the port must not be opened")
            code, out = run_quiet(loadlog.main, ["/dev/does-not-exist"])
        self.assertEqual(code, 2)
        self.assertIn("対話ターミナル", out)

    def test_real_mode_ends_cleanly_when_terminated(self):
        sim = loadlog.SimArm()
        installed = {}
        terminal = mock.Mock()
        terminal.isatty.return_value = True
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(sys, "stdout", terminal))
            stdin = stack.enter_context(mock.patch.object(sys, "stdin"))
            for patch in (
                mock.patch.object(loadlog, "open_rustypot", return_value=sim),
                mock.patch.object(loadlog.signal, "signal", side_effect=lambda sig, fn: installed.__setitem__(sig, fn)),
                mock.patch("builtins.input", return_value="yes"),
            ):
                stack.enter_context(patch)
            stdin.isatty.return_value = True
            code = loadlog.main(["/dev/serial/by-id/fake", "--script", "q", "--log-dir", tmp])
        self.assertEqual(code, 0)
        self.assertEqual(installed, {signal.SIGTERM: loadlog._terminated, signal.SIGHUP: loadlog._terminated})
        self.assertNotIn(True, sim.torque.values())
        with self.assertRaises(KeyboardInterrupt):  # the handler makes the run take its normal exit
            loadlog._terminated(signal.SIGTERM, None)


if __name__ == "__main__":
    unittest.main()
