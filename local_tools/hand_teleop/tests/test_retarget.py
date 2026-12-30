#!/usr/bin/env python
"""Stage 3 (retarget/): the units of the real robot, the wrist mapping, the arm's QP-IK, the
fingers and the retargeter that chains them.

units and frames need numpy only. The rest needs sim2rl's kin files, mujoco and daqp
(requirements-pi.txt) and is skipped where they are missing.
"""

import json
import math
import os
import sys
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from handpose import pose_from_landmarks  # noqa: E402
from mapping import ARM_JOINTS, FINGERS  # noqa: E402
from retarget import sim2rl_kin  # noqa: E402
from retarget.frames import Workspace, WristMapper  # noqa: E402
from retarget.hand_ik import HandIkConfig  # noqa: E402
from retarget.units import ArmUnits, HandUnits  # noqa: E402
from smooth import matrix_from_rotation_vector, rotation_vector  # noqa: E402
from synth import metric_hand  # noqa: E402

HAVE_MOUNT = sim2rl_kin.robot_dir().joinpath("mount.json").is_file()
try:
    import daqp  # noqa: F401,E402
    import mujoco  # noqa: F401,E402

    from retarget.retargeter import RetargetConfig, Retargeter  # noqa: E402

    HAVE_KIN = HAVE_MOUNT and sim2rl_kin.kin_dir().joinpath("qp_ik.py").is_file()
except ImportError:
    HAVE_KIN = False

PERIOD = 1 / 30


def turn(axis, degrees: float) -> np.ndarray:
    """A rotation matrix: `degrees` about `axis`."""
    return matrix_from_rotation_vector(np.asarray(axis, dtype=float) / np.linalg.norm(axis) * math.radians(degrees))


def pose_of(joints, handedness="right", confidence=1.0):
    return pose_from_landmarks(joints, np.full(21, confidence), handedness, 0.0)


class UnitsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not HAVE_MOUNT:
            raise unittest.SkipTest("sim2rl の mount.json がありません")
        cls.mount = sim2rl_kin.load_mount()
        cls.units = ArmUnits.from_mount(cls.mount)

    def test_the_home_counts_are_the_home_pose(self):
        """mount.json の home の raw counts と model_deg は同じ姿勢を表す (符号・零点の約束)。"""
        home = self.mount["poses"]["home"]
        model_deg = np.degrees(self.units.counts_to_model([home["raw_counts"][j] for j in ARM_JOINTS]))
        np.testing.assert_allclose(model_deg, [home["model_deg"][j] for j in ARM_JOINTS], atol=0.01)

    def test_round_trips(self):
        table = self.mount["joint_map"]["joints"]
        counts = np.array([(table[j]["limits_counts"][0] + table[j]["limits_counts"][1]) / 2 + 300 for j in ARM_JOINTS])
        np.testing.assert_allclose(self.units.model_to_counts(self.units.counts_to_model(counts)), counts, atol=1e-6)
        normalized = self.units.counts_to_normalized(counts)
        np.testing.assert_allclose(self.units.normalized_to_counts(normalized), counts, atol=1e-9)
        np.testing.assert_allclose(self.units.model_to_normalized(self.units.normalized_to_model(normalized)), normalized, atol=1e-9)

    def test_normalized_spans_the_range_and_clips(self):
        table = self.mount["joint_map"]["joints"]
        low = np.array([table[j]["limits_counts"][0] for j in ARM_JOINTS])
        high = np.array([table[j]["limits_counts"][1] for j in ARM_JOINTS])
        np.testing.assert_allclose(self.units.counts_to_normalized(low), -100.0)
        np.testing.assert_allclose(self.units.counts_to_normalized(high), 100.0)
        np.testing.assert_allclose(self.units.counts_to_normalized(low - 500), -100.0)

    # The homing frame of the table (F-20261230-01): mount.json's counts are recorded with the servos
    # homed at ARM_HOMING (2026-12-30 06:10 UTC). A later homing moves every reading by the difference
    # of the offsets, and the table has to be moved along (ArmUnits.from_mount) or it reads another pose.
    ARM_HOMING = {"shoulder_pan": 1277, "shoulder_lift": 1456, "elbow_flex": -711, "wrist_flex": 961, "wrist_roll": 971}
    #: A made-up later homing: its offsets are ARM_HOMING + SHIFT, and a pose then reads old - SHIFT.
    ARM_HOMING_NEXT = {
        "shoulder_pan": 1257,
        "shoulder_lift": 1006,
        "elbow_flex": -311,
        "wrist_flex": 1985,
        "wrist_roll": 1011,
    }
    SHIFT = {"shoulder_pan": -20, "shoulder_lift": -450, "elbow_flex": 400, "wrist_flex": 1024, "wrist_roll": 40}

    def test_mount_json_records_its_homing_frame(self):
        self.assertEqual(self.mount["joint_map"]["homing_frame"]["homing_offsets"], self.ARM_HOMING)

    def test_moved_table_keeps_the_recorded_poses(self):
        """Re-homed servos (a pose reads new = old - shift): the moved table reads the same pose as the same angle."""
        home = self.mount["poses"]["home"]
        moved = ArmUnits.from_mount(self.mount, homing_offsets=self.ARM_HOMING_NEXT)
        new_counts = [(home["raw_counts"][j] - self.SHIFT[j]) % 4096 for j in ARM_JOINTS]
        model_deg = np.degrees(moved.counts_to_model(new_counts))
        expected = np.array([home["model_deg"][j] for j in ARM_JOINTS])
        np.testing.assert_allclose((model_deg - expected + 180.0) % 360.0 - 180.0, 0.0, atol=1.0)
        self.assertEqual(moved.homing_offsets, self.ARM_HOMING_NEXT)
        self.assertIsNone(self.units.homing_offsets)  # unmoved: the recorded frame

    def test_a_table_left_in_its_old_frame_reads_another_pose(self):
        """The home pose read after the later homing, through the unmoved table: the lift is 39.6 deg
        off and the elbow 35.2 (F-20261230-01); the moved table reads the recorded pose."""
        home = self.mount["poses"]["home"]
        counts = [(home["raw_counts"][j] - self.SHIFT[j]) % 4096 for j in ARM_JOINTS]
        stale = np.degrees(self.units.counts_to_model(counts))
        moved = np.degrees(ArmUnits.from_mount(self.mount, homing_offsets=self.ARM_HOMING_NEXT).counts_to_model(counts))
        self.assertAlmostEqual(float(stale[1] - moved[1]), -39.6, delta=0.1)
        self.assertAlmostEqual(float(stale[2] - moved[2]), 35.2, delta=0.1)
        expected = [home["model_deg"][j] for j in ARM_JOINTS]
        np.testing.assert_allclose((moved - expected + 180.0) % 360.0 - 180.0, 0.0, atol=1.0)

    def test_moved_ranges_wrap_around_the_turn(self):
        """The moved flex range lands across 0/4095 ([3966, 6272] = 3966..4095 and 0..2176): inside
        values round-trip, the gap clips to the nearer end, and every count comes back on 0..4095.
        The other ranges clip as before."""
        moved = ArmUnits.from_mount(self.mount, homing_offsets=self.ARM_HOMING_NEXT)
        flex = ARM_JOINTS.index("wrist_flex")
        self.assertGreater(moved.range_max[flex], 4095)
        others = [i for i, j in enumerate(ARM_JOINTS) if j not in ("wrist_flex", "wrist_roll")]
        self.assertTrue(np.all(moved.range_max[others] <= 4095))  # only the moved flex and the full-turn roll run past 4095
        mid = np.full(5, 2000.0)
        mid[flex] = 100.0  # inside [3966, 6272]: 100 is 4196 on the arc
        back = moved.normalized_to_counts(moved.counts_to_normalized(mid))
        np.testing.assert_allclose(back, mid, atol=1e-6)
        in_gap = np.full(5, 2000.0)
        in_gap[flex] = 3000.0  # the gap (2176..3966), nearer its max end (2176) than its min end (3966)
        self.assertAlmostEqual(float(moved.counts_to_normalized(in_gap)[flex]), 100.0)
        in_gap[flex] = 3400.0  # the gap, nearer its min end
        self.assertAlmostEqual(float(moved.counts_to_normalized(in_gap)[flex]), -100.0)
        home = np.array([self.mount["poses"]["home"]["raw_counts"][j] for j in ARM_JOINTS], dtype=float)
        counts = moved.model_to_counts(moved.counts_to_model(home))
        self.assertTrue(np.all((counts >= 0) & (counts < 4096)))
        np.testing.assert_allclose(counts, home, atol=1e-6)

    def test_the_clip_range_follows_the_calibration(self):
        units = ArmUnits.from_mount(self.mount, homing_offsets=self.ARM_HOMING_NEXT, limits={j: (100, 4000) for j in ARM_JOINTS})
        np.testing.assert_allclose(units.range_min, 100.0)
        np.testing.assert_allclose(units.range_max, 4000.0)
        np.testing.assert_allclose(units.counts_to_normalized(2050.0), 0.0)
        np.testing.assert_allclose(units.counts_to_normalized(50.0), -100.0)  # 50 is below the min end

    def test_a_table_without_its_recorded_frame_cannot_be_moved(self):
        mount = json.loads(json.dumps(self.mount))
        del mount["joint_map"]["homing_frame"]
        with self.assertRaises(ValueError):
            ArmUnits.from_mount(mount, homing_offsets=self.ARM_HOMING_NEXT)
        with self.assertRaises(ValueError):
            ArmUnits.from_mount(self.mount, homing_offsets={"shoulder_pan": 0})

    def test_hand_units(self):
        motors = np.arange(8) * 10.0 - 35.0
        default = HandUnits.from_dict(None)  # the thumb's two motors the other way round
        np.testing.assert_allclose(default.to_servo_angles(motors), motors[[0, 1, 2, 3, 4, 5, 7, 6]])
        np.testing.assert_allclose(default.to_motor_deg(default.to_servo_angles(motors)), motors)
        straight = HandUnits.from_dict({"order": list(range(8))})
        np.testing.assert_allclose(straight.to_servo_angles(motors), motors)
        flipped = HandUnits.from_dict({"order": list(range(8)), "sign": [-1] * 8, "bias_deg": [10] * 8})
        np.testing.assert_allclose(flipped.to_servo_angles(motors), -motors + 10.0)
        np.testing.assert_allclose(flipped.to_motor_deg(flipped.to_servo_angles(motors)), motors)
        for bad in ({"sign": [1] * 7}, {"bias_deg": [0] * 8, "typo": 1}, {"sign": [0] * 8}, {"order": [0] * 8}):
            with self.assertRaises(ValueError, msg=str(bad)):
                HandUnits.from_dict(bad)


class WristMapperTest(unittest.TestCase):
    # The human wrist frame -> the site frame: fingers (y) along the site z, palm normal (z) along
    # the site x, thumb side (x) along the site y.
    HAND_TO_SITE = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    ROBOT_POSITION = np.array([0.25, 0.05, 0.15])
    ROBOT_ROTATION = turn([0.2, 0.3, -0.4], 70.0)
    ORIGIN = np.array([0.3, -0.1, 0.6])  # where the hand's wrist is at engage, in the camera frame

    def setUp(self):
        self.facing = turn([0.1, -0.7, 0.3], 40.0)  # the hand's engage orientation, in the camera frame

    def pose(self, offset=(0.0, 0.0, 0.0), rotation=None, left=False):
        """The hand at engage, moved by `offset` and turned by `rotation` in its own frame. `left`
        gives its mirror twin through the sagittal plane of the hand (offset and rotation are taken
        in the right hand's frame, before mirroring)."""
        local = metric_hand(0.2, 0.0) @ (np.eye(3) if rotation is None else rotation).T + np.asarray(offset)
        if left:
            local = local @ np.diag([-1.0, 1.0, 1.0])
        return pose_of(local @ self.facing.T + self.ORIGIN, "left" if left else "right")

    def mapper(self, left=False, **options):
        """Engaged on the hand at rest (its mirror twin when `left`)."""
        mapper = WristMapper(self.HAND_TO_SITE, **options)
        mapper.engage(self.pose(left=left), self.ROBOT_POSITION, self.ROBOT_ROTATION)
        return mapper

    def assertOffset(self, target, expected_in_site_frame):
        np.testing.assert_allclose(
            target.position - self.ROBOT_POSITION, self.ROBOT_ROTATION @ np.asarray(expected_in_site_frame), atol=1e-9
        )

    def test_a_still_hand_leaves_the_robot_alone(self):
        target = self.mapper().target(self.pose())
        self.assertFalse(target.clamped)
        self.assertFalse(target.mirrored)
        np.testing.assert_allclose(target.position, self.ROBOT_POSITION, atol=1e-9)
        np.testing.assert_allclose(target.rotation, self.ROBOT_ROTATION, atol=1e-9)

    def test_right_hand_fingers_palm_and_thumb_side(self):
        mapper = self.mapper()
        for human_axis, site_axis in (((1, 0, 0), (0, 1, 0)), ((0, 1, 0), (0, 0, 1)), ((0, 0, 1), (1, 0, 0))):
            self.assertOffset(mapper.target(self.pose(np.asarray(human_axis) * 0.1)), np.asarray(site_axis) * 0.1)

    def test_scale(self):
        mapper = self.mapper(pos_scale=0.5, rot_scale=0.5)
        self.assertOffset(mapper.target(self.pose((0.0, 0.1, 0.0))), (0.0, 0.0, 0.05))
        target = mapper.target(self.pose(rotation=turn([0, 1, 0], 40.0)))
        turned = rotation_vector(self.ROBOT_ROTATION.T @ target.rotation)  # in the site frame
        self.assertAlmostEqual(float(np.linalg.norm(turned)), math.radians(20.0), places=6)

    def test_a_turn_about_the_fingers_turns_the_robot_about_its_fingers(self):
        target = self.mapper().target(self.pose(rotation=turn([0, 1, 0], 30.0)))
        expected = self.ROBOT_ROTATION @ self.HAND_TO_SITE @ turn([0, 1, 0], 30.0) @ self.HAND_TO_SITE.T
        np.testing.assert_allclose(target.rotation, expected, atol=1e-9)
        axis = rotation_vector(self.ROBOT_ROTATION.T @ target.rotation)
        np.testing.assert_allclose(axis / np.linalg.norm(axis), [0.0, 0.0, 1.0], atol=1e-9)

    def test_left_hand_keeps_palm_and_fingers_and_swaps_the_thumb_side(self):
        mapper = self.mapper(left=True)
        # Along its palm normal (z, the same axis for the twin), then along the fingers.
        self.assertOffset(mapper.target(self.pose((0.0, 0.0, 0.1), left=True)), (0.1, 0.0, 0.0))
        self.assertOffset(mapper.target(self.pose((0.0, 0.1, 0.0), left=True)), (0.0, 0.0, 0.1))
        self.assertOffset(mapper.target(self.pose((0.1, 0.0, 0.0), left=True)), (0.0, -0.1, 0.0))  # thumb side swapped
        self.assertTrue(mapper.target(self.pose(left=True)).mirrored)

    def test_left_hand_turns_the_same_way_about_its_palm(self):
        """鏡像の左手 (鏡に映した右手) が手のひらの法線まわりに回ったとき、ロボットは右手と同じ回転をする。"""
        right = self.mapper().target(self.pose(rotation=turn([0, 0, 1], 30.0))).rotation
        twin = self.mapper(left=True).target(self.pose(rotation=turn([0, 0, 1], -30.0), left=True)).rotation
        np.testing.assert_allclose(twin, right, atol=1e-9)  # the mirror reverses the turn the twin is given

    def test_workspace(self):
        box = Workspace.from_dict({"min": [0.20, 0.0, 0.10], "max": [0.30, 0.10, 0.20]})
        mapper = self.mapper(workspace=box)
        self.assertFalse(mapper.target(self.pose((0.0, 0.03, 0.0))).clamped)
        far = mapper.target(self.pose((0.0, 0.3, 0.0)))
        self.assertTrue(far.clamped)
        self.assertTrue(np.all(far.position >= box.minimum - 1e-9) and np.all(far.position <= box.maximum + 1e-9))

    def test_workspace_never_moves_the_arm_by_itself(self):
        """engage 時に手が箱の外にいてもその点は許される: 箱が勝手に腕を動かすことはない。"""
        box = Workspace.from_dict({"min": [0.12, -0.18, 0.05], "max": [0.32, 0.18, 0.35]})
        outside = np.array([0.004, 0.0, 0.27])  # the home pose
        mapper = WristMapper(self.HAND_TO_SITE, workspace=box)
        mapper.engage(self.pose(), outside, self.ROBOT_ROTATION)
        still = mapper.target(self.pose())
        self.assertFalse(still.clamped)
        np.testing.assert_allclose(still.position, outside, atol=1e-9)
        pulled = mapper.target(self.pose((0.0, 0.02, 0.0)))
        self.assertFalse(pulled.clamped)  # small moves are followed as they are
        self.assertAlmostEqual(float(np.linalg.norm(pulled.position - outside)), 0.02, places=9)

    def test_translation_in_the_base_frame(self):
        camera_to_base = np.eye(4)
        camera_to_base[:3, :3] = turn([0, 0, 1], 90.0)  # camera x -> base y
        mapper = self.mapper(translation="base", camera_to_base=camera_to_base)
        joints = metric_hand(0.2, 0.0) @ self.facing.T + self.ORIGIN + np.array([0.1, 0.0, 0.0])
        base_offset = turn([0, 0, 1], 90.0) @ np.array([0.1, 0.0, 0.0])
        self.assertOffset(mapper.target(pose_of(joints)), self.ROBOT_ROTATION.T @ base_offset)
        np.testing.assert_allclose(mapper.target(pose_of(joints, "left")).position, mapper.target(pose_of(joints)).position)

    def test_reset_drops_the_reference(self):
        mapper = self.mapper()
        mapper.reset()
        self.assertIsNone(mapper.target(self.pose()))
        mapper.engage(self.pose((0.0, 0.1, 0.0)), self.ROBOT_POSITION, self.ROBOT_ROTATION)
        np.testing.assert_allclose(mapper.target(self.pose((0.0, 0.1, 0.0))).position, self.ROBOT_POSITION, atol=1e-9)

    def test_options_are_checked(self):
        with self.assertRaises(ValueError):
            WristMapper(self.HAND_TO_SITE, translation="base")
        with self.assertRaises(ValueError):
            WristMapper(self.HAND_TO_SITE, translation="sideways")
        for bad in ({"min": [0, 0, 0]}, {"min": [0, 0, 0], "max": [0, 0, 0]}, {"min": [0, 0, 0], "max": [1, 1]}):
            with self.assertRaises(ValueError, msg=str(bad)):
                Workspace.from_dict(bad)


@unittest.skipUnless(HAVE_KIN, "sim2rl の kin ファイル、mujoco、daqp が必要です (requirements-pi.txt)")
class RetargeterTest(unittest.TestCase):
    HOME = np.radians([0.0, -104.77, 102.92, -95.0, 12.76])  # home, the wrist just off its limit
    FACING = turn([0.1, -0.7, 0.3], 40.0)  # the hand's orientation in the camera frame
    ORIGIN = np.array([0.3, -0.1, 0.6])

    @classmethod
    def setUpClass(cls):
        cls.table = sim2rl_kin.load("fk_lookup").load_table(Path(__file__).resolve().parent.parent / "assets" / "amazinghand_fk_table.npz")
        cls.retargeter = Retargeter.from_config({"workspace": None})

    def setUp(self):
        self.r = self.retargeter
        self.r.reset()
        self.q = self.HOME.copy()
        self.rest = self.hand()

    def hand(self, curl=0.2, thumb=0.0, offset=(0.0, 0.0, 0.0), confidence=1.0):
        """A hand at engage, moved by `offset` (metres) in the camera frame."""
        return pose_of(metric_hand(curl, thumb) @ self.FACING.T + self.ORIGIN + np.asarray(offset), confidence=confidence)

    def toward(self, base_offset):
        """The hand motion that moves the hand mount by `base_offset` in the robot's base frame."""
        mount = self.r.arm.forward(self.HOME)
        human = self.r.arm.hand_to_site.T @ mount.rotation.T @ np.asarray(base_offset)  # -> the human wrist frame
        return self.FACING @ human

    def tick(self, pose, dt_s=PERIOD, follow=True):
        result = self.r.tick(pose, self.q, dt_s)
        if follow and result.ok:
            self.q = result.arm_rad  # a perfect follower
        return result

    def test_hand_frame(self):
        arm = self.r.arm
        np.testing.assert_allclose(arm.hand_to_site, self.table.palm_frame[:3, :3], atol=1e-6)  # the site is the hand root
        self.assertGreater(arm.hand.knuckles[0, 0], arm.hand.knuckles[2, 0])  # index on the thumb side
        self.assertTrue(0.05 < arm.palm_length_m < 0.08)
        np.testing.assert_allclose(arm.hand.finger_lengths_m, arm.hand.finger_lengths_m[0], rtol=1e-6)  # one module, four times
        self.assertGreater(arm.hand.finger_lengths_m[0], 0.10)
        self.assertGreater(arm.ik.plane_pairs, 0)  # the table plane is monitored

    def test_engage_does_not_move_the_arm(self):
        result = self.tick(self.rest)
        self.assertTrue(result.ok, result.reason)
        np.testing.assert_allclose(result.arm_rad, self.HOME, atol=1e-7)
        self.assertLess(result.solution.position_error, 1e-9)
        self.assertEqual(set(result.curls), set(FINGERS))
        self.assertIsNone(result.motors_deg)

    def test_the_arm_follows_the_hand(self):
        self.tick(self.rest)
        move = self.toward((0.15, 0.0, -0.05))
        for k in range(150):
            result = self.tick(self.hand(offset=move * min(k, 30) / 30))
        self.assertTrue(result.ok, result.reason)
        self.assertLess(result.solution.position_error, 1e-2)  # the rest is the orientation's share
        mount = self.r.arm.forward(result.arm_rad).position - self.r.arm.forward(self.HOME).position
        np.testing.assert_allclose(mount, (0.15, 0.0, -0.05), atol=8e-3)

    def test_the_workspace_keeps_the_mount_in(self):
        retargeter = Retargeter.from_config({})  # the default box
        self.addCleanup(retargeter.reset)
        box, home = retargeter.mapper.workspace, retargeter.arm.forward(self.HOME).position
        self.assertTrue(np.any(home < box.minimum))  # home is outside the box ...
        q = self.HOME.copy()
        for _ in range(3):
            result = retargeter.tick(self.rest, q, PERIOD)
            q = result.arm_rad
        self.assertTrue(result.ok and not result.clamped)  # ... and allowed: nothing moves by itself
        np.testing.assert_allclose(result.arm_rad, self.HOME, atol=1e-7)
        low, high = np.minimum(box.minimum, home), np.maximum(box.maximum, home)
        clamped = False
        for axis in np.eye(3):
            for sign in (-1.0, 1.0):
                move = self.toward(axis * sign * 0.3)
                q = self.HOME.copy()
                for _ in range(60):
                    result = retargeter.tick(self.hand(offset=move), q, PERIOD)
                    clamped = clamped or result.clamped
                    if result.ok:
                        q = result.arm_rad
                mount = retargeter.arm.forward(q).position
                self.assertTrue(np.all(mount >= low - 1e-9) and np.all(mount <= high + 1e-9), f"{mount} for {axis * sign}")
        self.assertTrue(clamped)

    def test_fingertips_stay_above_the_table(self):
        self.tick(self.rest)
        down = self.toward((0.2, 0.0, -0.3))
        for _ in range(300):
            result = self.tick(self.hand(offset=down))
        self.assertTrue(result.ok, result.reason)
        arm = self.r.arm
        arm.forward(result.arm_rad)
        tips = [arm.model.site(f"tip{k}").id for k in (1, 2, 3, 4)]
        heights = arm.data.site_xpos[tips][:, 2]
        self.assertGreater(heights.min(), 0.0, heights)
        self.assertLess(result.solution.min_distance, 0.05)  # a barrier was in play
        self.assertLess(arm.forward(result.arm_rad).position[2], 0.25)  # and the hand did come down

    def test_lost_hand_holds_then_resumes_without_a_jump(self):
        self.tick(self.rest)
        unseen = self.hand(confidence=0.1)
        for _ in range(self.r.config.valid_frames - 1):
            self.assertTrue(self.tick(unseen).ok)  # a couple of bad frames are ridden out
        held = self.tick(unseen)
        self.assertFalse(held.ok)
        self.assertEqual(held.reason, "low_confidence")
        self.q = self.q + np.radians([1.0, 0.0, 0.0, 0.0, 0.0])  # whatever the arm did meanwhile
        resumed = self.tick(self.rest)
        self.assertTrue(resumed.ok, resumed.reason)
        np.testing.assert_allclose(resumed.arm_rad, self.q, atol=1e-7)  # no jump: the reference is taken again

    def test_no_pose_holds(self):
        result = self.tick(None)
        self.assertFalse(result.ok)
        self.assertEqual(result.reason, "no_pose")
        self.assertFalse(self.r.mapper.engaged)

    def test_a_joint_moving_against_its_command_is_caught(self):
        self.tick(self.rest)
        sideways = self.hand(offset=self.toward((0.0, 0.2, 0.0)))
        for _ in range(self.r.config.wrong_way_frames + 3):
            before = self.q.copy()
            result = self.tick(sideways, follow=False)
            if not result.ok:
                break
            step = result.arm_rad - before
            step[0] = -step[0]  # shoulder_pan does the opposite of what it is told
            self.q = before + step
        self.assertEqual(self.tick(sideways, follow=False).reason, "wrong_way:shoulder_pan")
        self.assertEqual(self.tick(sideways).reason, "wrong_way:shoulder_pan")  # it stays tripped ...
        self.r.reset()
        self.assertTrue(self.tick(self.rest).ok)  # ... until the operator lets go and starts again

    def test_curls_follow_the_hand(self):
        self.tick(self.rest)
        for curl, expected in ((1.0, 1.0), (0.0, 0.0)):
            for _ in range(20):
                result = self.tick(self.hand(curl=curl))
            self.assertTrue(result.ok, result.reason)
            self.assertAlmostEqual(result.curls["index"], expected, delta=0.15)
            self.assertIsNone(result.motors_deg)

    def test_motors_mode(self):
        retargeter = Retargeter.from_config({"workspace": None, "hand": {"mode": "motors", "units": {"bias_deg": [10] * 8}}})
        self.addCleanup(retargeter.reset)
        q = self.HOME.copy()
        for _ in range(10):
            result = retargeter.tick(self.hand(curl=0.0, thumb=0.0), q, PERIOD)
        self.assertTrue(result.ok, result.reason)
        self.assertTrue(np.all(result.aim_error_deg < 2.0), result.aim_error_deg)
        np.testing.assert_allclose(retargeter.hand_servo_deg(result.motors_deg), result.motors_deg[[0, 1, 2, 3, 4, 5, 7, 6]] + 10.0)
        for _ in range(60):
            result = retargeter.tick(self.hand(curl=0.2, thumb=1.0), q, PERIOD)
        self.assertTrue(result.ok, result.reason)
        self.assertGreater(result.pinch, 0.9)
        self.assertLess(result.pinch_gap_m, 0.01)  # the robot's thumb tip meets its index tip

    def test_tick_is_quick_enough(self):
        self.tick(self.rest)
        start, count = time.perf_counter(), 60
        for k in range(count):
            self.tick(self.hand(offset=self.toward((0.0, 0.002 * (k % 10), 0.0))))
        per_tick_ms = (time.perf_counter() - start) / count * 1e3
        print(f"retarget: {per_tick_ms:.1f} ms / tick (curl mode)")
        self.assertLess(per_tick_ms, 25.0)  # a 30 Hz loop has 33 ms; the Pi 4 takes about 5

    def test_config_is_checked(self):
        for bad in ({"typo": 1}, {"translation": "base"}, {"workspace": {"min": [0, 0, 0]}}):
            with self.assertRaises(ValueError, msg=str(bad)):
                RetargetConfig.from_dict(bad)
        with self.assertRaises(ValueError):
            HandIkConfig.from_dict({"mode": "grab"})


if __name__ == "__main__":
    unittest.main()
