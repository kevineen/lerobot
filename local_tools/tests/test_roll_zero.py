"""roll_zero.py — the arithmetic of moving the wrist-roll's zero, without a servo
(the bus part runs on the Pi only)."""

import dataclasses
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

LOCAL_TOOLS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, LOCAL_TOOLS_DIR)

import roll_zero  # noqa: E402


class ShiftTest(unittest.TestCase):
    def test_a_reading_moves_up_by_the_shift_and_wraps(self):
        self.assertEqual(roll_zero.shifted(82, 1009), 1091)
        self.assertEqual(roll_zero.shifted(3050, 1009), 4059)
        self.assertEqual(roll_zero.shifted(3124, 1009), 37)  # across 4095
        self.assertEqual(roll_zero.shifted(82, -7), 75)
        self.assertEqual(roll_zero.shifted(3, -10), 4089)

    def test_the_homing_offset_moves_the_other_way(self):
        # Present_Position = Actual_Position - Homing_Offset
        self.assertEqual(roll_zero.new_homing(971, 1009), -38)
        self.assertEqual(roll_zero.new_homing(971, -200), 1171)

    def test_the_wrap_point_lands_where_old_raw_was_minus_the_shift(self):
        shift = 1009
        self.assertEqual(roll_zero.shifted((0 - shift) % 4096, shift), 0)
        self.assertEqual(roll_zero.shifted((4095 - shift) % 4096, shift), 4095)

    def test_console_running_probe(self):
        import socket
        import threading

        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        threading.Thread(target=lambda: server.accept(), daemon=True).start()
        self.assertTrue(roll_zero.console_running(port=port))
        server.close()
        self.assertFalse(roll_zero.console_running(port=port))  # nothing listens there any more


class SoftLimitsTest(unittest.TestCase):
    def test_protective_limits_sit_the_margin_inside_the_measured_stops(self):
        # the stops measured on 2027-01-01: first contact at old raw 3001 (increasing), 3337 (decreasing)
        entry = roll_zero.protective_limits(3337, 3001, 927)
        self.assertEqual(entry["raw_min"], 3337 + 24 + 927 - 4096)  # 192
        self.assertEqual(entry["raw_max"], 3001 - 24 + 927)  # 3904
        self.assertEqual(entry["min"], round(192 / 4095 * 200 - 100, 2))
        self.assertEqual(entry["max"], round(3904 / 4095 * 200 - 100, 2))
        home = roll_zero.raw_to_norm(82 + 927)
        self.assertLess(entry["min"], home)  # the home stays inside
        self.assertGreater(entry["max"], home)

    def test_an_existing_entry_moves_both_ends(self):
        entry = {"min": -100.0, "max": 45.4, "raw_min": None, "raw_max": None, "min_captured": True}
        moved = roll_zero.shift_limits_entry(entry, 927)
        self.assertEqual((moved["raw_min"], moved["raw_max"]), (927, 3904))
        self.assertEqual(moved["min"], round(927 / 4095 * 200 - 100, 2))
        self.assertEqual(moved["max"], round(3904 / 4095 * 200 - 100, 2))
        self.assertTrue(moved["min_captured"])
        self.assertEqual(entry["max"], 45.4)  # the input is not changed

    def test_the_limits_file_keeps_the_other_joints(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "joint_limits.json"
        path.write_text(
            json.dumps(
                {
                    "updated": "x",
                    "limits": {
                        "shoulder_pan": {"min": -100.0, "max": 100.0},
                        "wrist_roll": {"min": -100.0, "max": 45.4},
                    },
                }
            ),
            encoding="utf-8",
        )
        payload = roll_zero.update_limits_file(
            path, 927, {"min": -90.62, "max": 90.62, "raw_min": 192, "raw_max": 3904}
        )
        self.assertEqual(payload["limits"]["shoulder_pan"], {"min": -100.0, "max": 100.0})
        self.assertEqual(payload["limits"]["wrist_roll"]["raw_max"], 3904)
        self.assertEqual(payload["roll_zero_shift"]["shift"], 927)
        # the function only returns the payload
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["limits"]["wrist_roll"]["max"], 45.4)


class PoseFileTest(unittest.TestCase):
    def test_a_pose_file_moves_its_roll_counts_and_homing(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "home_pose.json"
        path.write_text(
            json.dumps(
                {
                    "shoulder_pan": 1991,
                    "wrist_roll": 82,
                    "homing_offsets": {"shoulder_pan": 1277, "wrist_roll": 971},
                    "measured": {
                        "part": "wrist",
                        "height_cm": 26.0,
                        "raw_counts": {"shoulder_pan": 1992, "wrist_roll": 81},
                    },
                }
            ),
            encoding="utf-8",
        )
        entry = roll_zero.update_pose_file(path, 1009, -38)
        self.assertEqual(entry["shoulder_pan"], 1991)  # the other joints stay
        self.assertEqual(entry["wrist_roll"], 1091)
        self.assertEqual(entry["homing_offsets"], {"shoulder_pan": 1277, "wrist_roll": -38})
        self.assertEqual(entry["measured"]["raw_counts"], {"shoulder_pan": 1992, "wrist_roll": 1090})
        self.assertEqual(entry["roll_zero_shift"]["shift"], 1009)
        # the function only returns the entry: the file itself is not touched
        self.assertEqual(roll_zero.update_pose_file(path, 1009, -38)["wrist_roll"], 1091)

    def test_a_pose_file_without_measurements(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "park_pose.json"
        path.write_text(json.dumps({"shoulder_pan": 1995, "wrist_roll": 79}), encoding="utf-8")
        entry = roll_zero.update_pose_file(path, 1009, -38)
        self.assertEqual(entry["wrist_roll"], 1088)
        self.assertNotIn("homing_offsets", entry)
        self.assertNotIn("measured", entry)


#: lerobot's MotorCalibration is a plain dataclass with these fields; the test does not import lerobot
CAL = dataclasses.make_dataclass(
    "MotorCalibration", ["id", "drive_mode", "homing_offset", "range_min", "range_max"]
)(5, 0, 971, 0, 4095)


class FakeBus:
    """The arm's bus as roll_zero uses it: one servo whose raw reading follows its homing offset."""

    def __init__(self, homing=971, actual=1053):  # raw = actual - homing = 82
        self.homing = homing
        self.actual = actual
        self.connected = False
        self.disabled = False
        self.writes = []

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.connected = False

    def disable_torque(self):
        self.disabled = True

    def read(self, name, motor, normalize=False):
        assert normalize is False and motor == "wrist_roll"
        if name == "Present_Position":
            return (self.actual - self.homing) % 4096
        if name == "Homing_Offset":
            return self.homing
        raise AssertionError(name)

    def read_calibration(self):
        return {"wrist_roll": dataclasses.replace(CAL, homing_offset=self.homing)}

    def write_calibration(self, calibration, cache=True):
        assert cache is False and self.disabled, "writes only with the torque off"
        self.writes.append(dict(calibration))
        self.homing = int(calibration["wrist_roll"].homing_offset)


class MainTest(unittest.TestCase):
    """`main` end to end against the fake bus: plan only writes nothing; --write moves the servo's
    offset, the calibration file and the pose files together; a running console or a mismatching
    file aborts before anything is written."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.calib_path = self.tmp / "calibration.json"
        self.calib_path.write_text(
            json.dumps(
                {
                    "shoulder_pan": {"id": 1, "homing_offset": 1277},
                    "wrist_roll": {
                        "id": 5,
                        "drive_mode": 0,
                        "homing_offset": 971,
                        "range_min": 0,
                        "range_max": 4095,
                    },
                },
                indent=4,
            ),
            encoding="utf-8",
        )
        self.home = self.tmp / "home_pose.json"
        self.home.write_text(
            json.dumps({"shoulder_pan": 1991, "wrist_roll": 82, "homing_offsets": {"wrist_roll": 971}}),
            encoding="utf-8",
        )
        self.park = self.tmp / "park_pose.json"
        self.park.write_text(
            json.dumps({"shoulder_pan": 1995, "wrist_roll": 79, "homing_offsets": {"wrist_roll": 971}}),
            encoding="utf-8",
        )
        self.limits = self.tmp / "joint_limits.json"
        self.limits.write_text(
            json.dumps(
                {
                    "updated": "2027-01-01T11:56:51",
                    "limits": {
                        "shoulder_pan": {"min": -100.0, "max": 100.0},
                        "wrist_roll": {"min": -100.0, "max": 45.4},
                    },
                }
            ),
            encoding="utf-8",
        )
        self.bus = FakeBus()
        for name, value in (
            ("calibration_path", lambda calib_id: self.calib_path),
            ("console_running", lambda: False),
            ("open_bus", lambda arm_port: self.bus),
            ("POSE_FILES", {"home": self.home, "park": self.park}),
            ("LOG_DIR", self.tmp / "logs"),
            ("LIMITS_FILE", self.limits),
        ):
            patcher = mock.patch.object(roll_zero, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def files(self):
        return [json.loads(p.read_text(encoding="utf-8")) for p in (self.calib_path, self.home, self.park)]

    def limits_file(self):
        return json.loads(self.limits.read_text(encoding="utf-8"))

    def test_plan_only_touches_nothing(self):
        with mock.patch("builtins.input", side_effect=AssertionError("must not ask")):
            self.assertEqual(roll_zero.main(["--shift", "1009"]), 0)
        self.assertEqual(self.bus.writes, [])
        self.assertEqual(self.bus.homing, 971)
        calib, home, park = self.files()
        self.assertEqual(
            (calib["wrist_roll"]["homing_offset"], home["wrist_roll"], park["wrist_roll"]), (971, 82, 79)
        )

    def test_write_moves_the_servo_and_the_files_together(self):
        with mock.patch("builtins.input", return_value="YES"), mock.patch("sys.stdout"):
            code = roll_zero.main(
                ["--shift", "1009", "--write", "--right-stop", "3001", "--left-reach", "3337"]
            )
        self.assertEqual(code, 0)
        self.assertEqual(self.bus.homing, -38)
        self.assertEqual(len(self.bus.writes), 1)
        self.assertEqual(self.bus.read("Present_Position", "wrist_roll", normalize=False), 82 + 1009)
        calib, home, park = self.files()
        self.assertEqual(calib["wrist_roll"]["homing_offset"], -38)
        self.assertEqual(calib["shoulder_pan"]["homing_offset"], 1277)  # the other motors stay
        self.assertEqual(
            (home["wrist_roll"], home["homing_offsets"]["wrist_roll"], home["shoulder_pan"]),
            (1091, -38, 1991),
        )
        self.assertEqual((park["wrist_roll"], park["homing_offsets"]["wrist_roll"]), (1088, -38))
        backups = list((self.tmp / "logs").glob("calibration_backup_*.json"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(
            json.loads(backups[0].read_text(encoding="utf-8"))["wrist_roll"]["homing_offset"], 971
        )
        # with both stops given the soft limits become the stops minus the margin, in the new zero
        roll = self.limits_file()["limits"]["wrist_roll"]
        self.assertEqual((roll["raw_min"], roll["raw_max"]), (3337 + 24 + 1009 - 4096, 3001 - 24 + 1009))
        self.assertEqual(self.limits_file()["limits"]["shoulder_pan"], {"min": -100.0, "max": 100.0})

    def test_without_the_stops_the_existing_soft_limits_move_along(self):
        with mock.patch("builtins.input", return_value="YES"), mock.patch("sys.stdout"):
            self.assertEqual(roll_zero.main(["--shift", "1009", "--write"]), 0)
        roll = self.limits_file()["limits"]["wrist_roll"]
        self.assertEqual((roll["raw_min"], roll["raw_max"]), (1009, 2977 + 1009))
        self.assertEqual(roll["max"], round((2977 + 1009) / 4095 * 200 - 100, 2))

    def test_a_running_console_aborts_before_touching_the_servo(self):
        with mock.patch.object(roll_zero, "console_running", lambda: True):
            self.assertEqual(roll_zero.main(["--shift", "1009", "--write"]), 1)
        self.assertFalse(self.bus.connected)
        self.assertEqual(self.files()[0]["wrist_roll"]["homing_offset"], 971)
        self.assertEqual(self.limits_file()["limits"]["wrist_roll"]["max"], 45.4)

    def test_a_pose_file_in_another_zero_frame_aborts(self):
        self.park.write_text(
            json.dumps({"wrist_roll": 79, "homing_offsets": {"wrist_roll": 500}}), encoding="utf-8"
        )
        with mock.patch("builtins.input", side_effect=AssertionError("must not ask")):
            self.assertEqual(roll_zero.main(["--shift", "1009", "--write"]), 1)
        self.assertEqual(self.bus.writes, [])
        self.assertEqual(self.files()[0]["wrist_roll"]["homing_offset"], 971)

    def test_anything_but_yes_aborts(self):
        with mock.patch("builtins.input", return_value="yes"):
            self.assertEqual(roll_zero.main(["--shift", "1009", "--write"]), 1)
        self.assertEqual(self.bus.writes, [])


if __name__ == "__main__":
    unittest.main()
