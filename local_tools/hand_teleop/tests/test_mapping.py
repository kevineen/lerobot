import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mapping import (  # noqa: E402
    ARM_JOINTS,
    FINGERS,
    ArmConfig,
    ArmDeltaMapper,
    FingerSmoother,
    finger_curls,
    palm_features,
    wrap_pi,
)
from synth import synth_hand  # noqa: E402

ZERO_JOINTS = dict.fromkeys(ARM_JOINTS, 0.0)


def mapper_with(tau: float = 0.0, **overrides) -> ArmDeltaMapper:
    return ArmDeltaMapper(ArmConfig.from_dict({"smooth_tau_s": tau, **overrides}))


class FingerCurlsTest(unittest.TestCase):
    def test_open_hand_is_zero(self):
        for name, value in finger_curls(synth_hand()).items():
            self.assertAlmostEqual(value, 0.0, places=6, msg=name)

    def test_fist_is_one(self):
        for name, value in finger_curls(synth_hand(curl=dict.fromkeys(FINGERS, 1.0))).items():
            self.assertAlmostEqual(value, 1.0, places=6, msg=name)

    def test_curl_follows_bend(self):
        for curl in (0.25, 0.5, 0.75):
            curls = finger_curls(synth_hand(curl=dict.fromkeys(FINGERS, curl)))
            for name, value in curls.items():
                self.assertAlmostEqual(value, curl, places=6, msg=f"{name} at {curl}")

    def test_curl_is_clamped(self):
        straighter_than_open = synth_hand(angle_min=5.0)  # bends 5 deg, less than the 20 deg of "open"
        more_than_closed = synth_hand(curl=dict.fromkeys(FINGERS, 1.0), angle_max=170.0)
        self.assertEqual(set(finger_curls(straighter_than_open).values()), {0.0})
        self.assertEqual(set(finger_curls(more_than_closed).values()), {1.0})

    def test_curl_needs_the_aspect_ratio_of_a_wide_frame(self):
        # x is squeezed in a 4:3 frame, so the 3D angle changes unless x and z are rescaled
        for curl in (0.0, 0.5, 1.0):
            hand = synth_hand(curl=dict.fromkeys(FINGERS, curl), aspect=4 / 3)
            corrected = finger_curls(hand, aspect=4 / 3)
            naive = finger_curls(hand)
            for name in FINGERS:
                self.assertAlmostEqual(corrected[name], curl, places=5, msg=f"{name} at {curl}")
            if curl == 0.5:  # 0 and 1 are clamped, so the naive angle only shows in between
                self.assertNotAlmostEqual(naive["index"], curl, places=2)

    def test_fingers_are_independent(self):
        curls = finger_curls(synth_hand(curl={"index": 1.0, "thumb": 0.5}))
        self.assertAlmostEqual(curls["index"], 1.0, places=6)
        self.assertAlmostEqual(curls["thumb"], 0.5, places=6)
        self.assertAlmostEqual(curls["middle"], 0.0, places=6)

    def test_degenerate_points_do_not_raise(self):
        self.assertEqual(set(finger_curls([[0.0, 0.0, 0.0]] * 21).values()), {0.0})


class PalmFeaturesTest(unittest.TestCase):
    def test_palm_centre(self):
        palm = palm_features(synth_hand(palm=(0.3, 0.6)))
        self.assertAlmostEqual(palm.x, 0.3, places=6)
        self.assertAlmostEqual(palm.y, 0.6, places=6)

    def test_scale_grows_with_the_hand(self):
        self.assertAlmostEqual(palm_features(synth_hand(scale=0.2)).scale, 0.2, places=6)

    def test_scale_ignores_the_aspect_ratio(self):
        self.assertAlmostEqual(palm_features(synth_hand(scale=0.2), aspect=4 / 3).scale, 0.2, places=6)

    def test_roll_follows_the_rotation(self):
        delta = palm_features(synth_hand(roll=0.4)).roll - palm_features(synth_hand()).roll
        self.assertAlmostEqual(wrap_pi(delta), 0.4, places=6)

    def test_pitch_follows_the_tilt(self):
        self.assertAlmostEqual(palm_features(synth_hand(pitch=0.3)).pitch, 0.3, places=6)
        self.assertAlmostEqual(palm_features(synth_hand(pitch=-0.3)).pitch, -0.3, places=6)


class ArmDeltaMapperTest(unittest.TestCase):
    def setUp(self):
        self.mapper = mapper_with()
        self.joints = {"shoulder_pan": 10.0, "shoulder_lift": -5.0, "elbow_flex": 0.0, "wrist_flex": 20.0, "wrist_roll": 0.0}
        self.ref = palm_features(synth_hand())

    def targets(self, **hand):
        palm = palm_features(synth_hand(**hand))
        return self.mapper.update(palm, 1 / 30)

    def test_no_targets_before_engage(self):
        self.assertIsNone(self.mapper.update(self.ref, 1 / 30))

    def test_reference_pose_gives_reference_joints(self):
        self.mapper.engage(self.ref, self.joints)
        self.assertEqual(self.mapper.update(self.ref, 1 / 30), self.joints)

    def test_hand_movement_maps_linearly(self):
        self.mapper.engage(self.ref, self.joints)
        targets = self.mapper.update(
            palm_features(synth_hand(palm=(0.6, 0.4), scale=0.12, roll=0.5)), 1 / 30
        )
        self.assertAlmostEqual(targets["shoulder_pan"], 10.0 + 120.0 * (0.10 - 0.01), places=6)
        self.assertAlmostEqual(targets["shoulder_lift"], -5.0 - 120.0 * (0.10 - 0.01), places=6)
        self.assertAlmostEqual(targets["elbow_flex"], 120.0 * (0.20 - 0.02), places=6)
        self.assertAlmostEqual(targets["wrist_roll"], 35.0 * (0.5 - 0.03), places=6)

    def test_axis_with_zero_gain_stays_put(self):
        self.mapper.engage(self.ref, self.joints)
        targets = self.mapper.update(palm_features(synth_hand(pitch=0.5)), 1 / 30)
        self.assertEqual(targets["wrist_flex"], self.joints["wrist_flex"])

    def test_deadzone_holds_the_reference(self):
        self.mapper.engage(self.ref, self.joints)
        targets = self.mapper.update(palm_features(synth_hand(palm=(0.505, 0.5))), 1 / 30)
        self.assertEqual(targets, self.joints)

    def test_max_delta_limits_the_offset(self):
        self.mapper.engage(self.ref, self.joints)
        targets = self.mapper.update(palm_features(synth_hand(palm=(1.5, 0.5))), 1 / 30)
        self.assertEqual(targets["shoulder_pan"], self.joints["shoulder_pan"] + 40.0)

    def test_targets_stay_inside_the_joint_range(self):
        joints = {**self.joints, "shoulder_pan": 90.0}
        self.mapper.engage(self.ref, joints)
        targets = self.mapper.update(palm_features(synth_hand(palm=(0.9, 0.5))), 1 / 30)
        self.assertEqual(targets["shoulder_pan"], 100.0)

    def test_sign_flips_the_axis(self):
        mapper = mapper_with(pan={"sign": -1})
        mapper.engage(self.ref, self.joints)
        targets = mapper.update(palm_features(synth_hand(palm=(0.6, 0.5))), 1 / 30)
        self.assertAlmostEqual(targets["shoulder_pan"], 10.0 - 120.0 * (0.10 - 0.01), places=6)

    def test_reset_drops_the_reference(self):
        self.mapper.engage(self.ref, self.joints)
        self.mapper.reset()
        self.assertFalse(self.mapper.engaged)
        self.assertIsNone(self.mapper.update(self.ref, 1 / 30))

    def test_smoothing_lags_the_target(self):
        mapper = mapper_with(tau=0.1)
        mapper.engage(self.ref, self.joints)
        palm = palm_features(synth_hand(palm=(0.6, 0.5)))
        first = mapper.update(palm, 1 / 30)["shoulder_pan"]
        expected = 10.0 + 120.0 * (0.10 - 0.01)
        self.assertGreater(first, 10.0)
        self.assertLess(first, expected)
        value = first
        for _ in range(60):
            value = mapper.update(palm, 1 / 30)["shoulder_pan"]
        self.assertAlmostEqual(value, expected, places=3)


class ConfigTest(unittest.TestCase):
    def test_unknown_option_is_an_error(self):
        with self.assertRaises(ValueError):
            ArmConfig.from_dict({"gain": 1})
        with self.assertRaises(ValueError):
            ArmConfig.from_dict({"pan": {"gian": 1}})

    def test_partial_config_keeps_the_defaults(self):
        config = ArmConfig.from_dict({"pan": {"gain": 50.0}})
        self.assertEqual(config.pan.gain, 50.0)
        self.assertEqual(config.pan.max_delta, 40.0)
        self.assertEqual(config.lift.gain, 120.0)

    def test_default_config(self):
        config = ArmConfig.from_dict({})
        self.assertEqual(config.smooth_tau_s, 0.10)
        self.assertEqual(config.pitch.gain, 0.0)


class FingerSmootherTest(unittest.TestCase):
    def test_first_update_returns_the_input(self):
        curls = dict.fromkeys(FINGERS, 0.3)
        self.assertEqual(FingerSmoother().update(curls, 1 / 30), curls)

    def test_step_is_limited(self):
        smoother = FingerSmoother(tau_s=0.0, max_step=0.12)
        smoother.update(dict.fromkeys(FINGERS, 0.0), 1 / 30)
        value = smoother.update(dict.fromkeys(FINGERS, 1.0), 1 / 30)["index"]
        self.assertAlmostEqual(value, 0.12, places=6)

    def test_converges_to_the_target(self):
        smoother = FingerSmoother()
        smoother.update(dict.fromkeys(FINGERS, 0.0), 1 / 30)
        for _ in range(200):
            value = smoother.update(dict.fromkeys(FINGERS, 1.0), 1 / 30)["middle"]
        self.assertAlmostEqual(value, 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
