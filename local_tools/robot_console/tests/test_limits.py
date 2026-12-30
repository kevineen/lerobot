"""The per-joint soft range limits: defaults, clamping, editing, capture, file I/O."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from limits import Limits, LimitsError, NORM_MAX, NORM_MIN  # noqa: E402

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


class LimitsDefaults(unittest.TestCase):
    def test_defaults_cover_full_range(self):
        limits = Limits(JOINTS, path=Path(tempfile.gettempdir()) / "no_such_limits.json")
        for joint in JOINTS:
            self.assertEqual(
                limits.data[joint],
                {
                    "min": NORM_MIN,
                    "max": NORM_MAX,
                    "raw_min": None,
                    "raw_max": None,
                    "min_captured": False,
                    "max_captured": False,
                },
            )

    def test_clamp(self):
        limits = Limits(JOINTS, path=Path(tempfile.gettempdir()) / "no_such_limits.json")
        self.assertEqual(limits.clamp("wrist_flex", 30.0), 30.0)
        self.assertEqual(limits.clamp("wrist_flex", 500.0), NORM_MAX)
        limits.data["wrist_flex"]["max"] = 25.0
        self.assertEqual(limits.clamp("wrist_flex", 30.0), 25.0)

    def test_clamp_unknown_joint(self):
        limits = Limits(JOINTS, path=Path(tempfile.gettempdir()) / "no_such_limits.json")
        with self.assertRaises(LimitsError):
            limits.clamp("gripper", 1.0)


class LimitsEdit(unittest.TestCase):
    def setUp(self):
        self.limits = Limits(JOINTS, path=Path(tempfile.gettempdir()) / "no_such_limits.json")

    def test_update(self):
        entry = self.limits.update("wrist_roll", low=-30.0, high=30.0)
        self.assertEqual(entry["min"], -30.0)
        self.assertEqual(entry["max"], 30.0)
        self.assertEqual(self.limits.clamp("wrist_roll", -50.0), -30.0)

    def test_update_rejects_inverted_range(self):
        with self.assertRaises(LimitsError):
            self.limits.update("wrist_roll", low=30.0, high=-30.0)
        with self.assertRaises(LimitsError):
            self.limits.update("wrist_roll", low=5.0, high=5.0)

    def test_update_rejects_out_of_normalized_range(self):
        with self.assertRaises(LimitsError):
            self.limits.update("wrist_roll", low=-150.0, high=0.0)

    def test_update_unknown_joint(self):
        with self.assertRaises(LimitsError):
            self.limits.update("gripper", low=0.0, high=1.0)

    def test_capture_sets_one_end_and_keeps_the_other(self):
        entry, chosen = self.limits.capture("wrist_roll", "max", norm=17.5, raw=1204)
        self.assertEqual(chosen, "max")
        self.assertEqual(entry["max"], 17.5)
        self.assertEqual(entry["raw_max"], 1204)
        self.assertEqual(entry["min"], NORM_MIN)

    def test_capture_swaps_to_the_actual_end(self):
        """The pressed endpoint is a hint; the position decides. wrist_roll's
        whole range can sit on one side of zero, so the operator pressing "max"
        at the physically other end must not lose that end."""
        limits = Limits(JOINTS, path=Path(tempfile.gettempdir()) / "no_such_limits.json")
        limits.capture("wrist_roll", "min", norm=-18.24)  # first end
        entry, chosen = limits.capture("wrist_roll", "max", norm=-38.85)  # other end, mislabeled
        self.assertEqual(chosen, "min")
        self.assertAlmostEqual(entry["min"], -38.85)
        entry, chosen = limits.capture("wrist_roll", "max", norm=-18.24)  # back at the first end
        self.assertEqual(chosen, "max")
        self.assertAlmostEqual(entry["max"], -18.24)
        self.assertAlmostEqual(entry["min"], -38.85)
        self.assertTrue(entry["min_captured"])
        self.assertTrue(entry["max_captured"])

    def test_capture_at_the_same_end_again_is_allowed(self):
        limits = Limits(JOINTS, path=Path(tempfile.gettempdir()) / "no_such_limits.json")
        limits.capture("wrist_roll", "min", norm=-18.24)
        entry, chosen = limits.capture("wrist_roll", "min", norm=-18.3)
        self.assertEqual(chosen, "min")
        self.assertAlmostEqual(entry["min"], -18.3)

    def test_capture_inside_a_captured_range_is_rejected(self):
        limits = Limits(JOINTS, path=Path(tempfile.gettempdir()) / "no_such_limits.json")
        limits.capture("wrist_roll", "min", norm=-38.85)
        limits.capture("wrist_roll", "max", norm=-18.24)
        with self.assertRaisesRegex(LimitsError, "内側"):
            limits.capture("wrist_roll", "min", norm=-25.0)

    def test_capture_rejects_unknown_endpoint(self):
        with self.assertRaises(LimitsError):
            self.limits.capture("wrist_roll", "middle", norm=0.0)

    def test_finish_record_sets_both_ends(self):
        entry = self.limits.finish_record("wrist_roll", -38.85, -18.24, raw_low=678, raw_high=1234)
        self.assertAlmostEqual(entry["min"], -38.85)
        self.assertAlmostEqual(entry["max"], -18.24)
        self.assertEqual(entry["raw_min"], 678)
        self.assertTrue(entry["min_captured"])
        self.assertTrue(entry["max_captured"])

    def test_finish_record_rejects_zero_width(self):
        with self.assertRaises(LimitsError):
            self.limits.finish_record("wrist_roll", 0.0, 0.0)


class LimitsFile(unittest.TestCase):
    def test_save_and_reload_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "joint_limits.json"
            limits = Limits(JOINTS, path=path)
            limits.update("wrist_flex", low=-40.0, high=60.0)
            limits.capture("wrist_roll", "max", norm=18.0, raw=1234)
            limits.save()
            self.assertTrue(path.exists())
            reloaded = Limits(JOINTS, path=path)
            self.assertEqual(reloaded.data["wrist_flex"]["min"], -40.0)
            self.assertEqual(reloaded.data["wrist_flex"]["max"], 60.0)
            self.assertEqual(reloaded.data["wrist_roll"]["max"], 18.0)
            self.assertEqual(reloaded.data["wrist_roll"]["raw_max"], 1234)

    def test_corrupt_file_falls_back_to_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "joint_limits.json"
            path.write_text("{not json")
            limits = Limits(JOINTS, path=path)
            self.assertEqual(limits.data["shoulder_pan"]["max"], NORM_MAX)

    def test_invalid_entries_in_file_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "joint_limits.json"
            payload = {
                "limits": {
                    "wrist_flex": {"min": -40.0, "max": 60.0},
                    "elbow_flex": {"min": 90.0, "max": -90.0},  # inverted: ignored
                    "gripper": {"min": 0.0, "max": 5.0},  # not an arm joint: ignored
                }
            }
            path.write_text(json.dumps(payload))
            limits = Limits(JOINTS, path=path)
            self.assertEqual(limits.data["wrist_flex"]["max"], 60.0)
            self.assertEqual(limits.data["elbow_flex"]["max"], NORM_MAX)
            self.assertNotIn("gripper", limits.data)


if __name__ == "__main__":
    unittest.main()
