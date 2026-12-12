import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from synth import synth_hand  # noqa: E402
from wire import HandData, make_frame, parse_frame, select_hand  # noqa: E402


def roundtrip(frame):
    return parse_frame(json.loads(json.dumps(frame)))


class FrameTest(unittest.TestCase):
    def test_roundtrip(self):
        lm = synth_hand()
        frame = make_frame(lm, engage=True, handedness="Left", score=0.7, world=lm * 0.1, size=(640, 480), t=5)
        sample = roundtrip(frame)
        self.assertIsNotNone(sample)
        self.assertEqual(len(sample.hands), 1)
        hand = sample.hands[0]
        self.assertEqual(hand.lm.shape, (21, 3))
        self.assertAlmostEqual(float(abs(hand.lm - lm).max()), 0.0, places=5)
        self.assertIsNotNone(hand.world)
        self.assertEqual(hand.handedness, "Left")
        self.assertAlmostEqual(hand.score, 0.7)
        self.assertEqual(sample.size, (640.0, 480.0))
        self.assertAlmostEqual(sample.aspect, 4 / 3)

    def test_frame_without_a_hand(self):
        sample = roundtrip(make_frame(None))
        self.assertEqual(sample.hands, [])
        self.assertEqual(sample.aspect, 1.0)

    def test_single_hand_only(self):
        sample = roundtrip(make_frame(synth_hand()))
        self.assertEqual(len(sample.hands), 1)


class MalformedFrameTest(unittest.TestCase):
    def assertRejected(self, msg):
        self.assertIsNone(parse_frame(msg))

    def test_wrong_landmark_count(self):
        msg = make_frame([[0.0, 0.0, 0.0]] * 20)
        self.assertRejected(msg)
        msg["hands"][0]["lm"] = [[0.0, 0.0, 0.0]] * 22
        self.assertRejected(msg)

    def test_non_numeric_and_non_finite(self):
        for bad in (["a", 0.0, 0.0], [None, 0.0, 0.0], [float("nan"), 0.0, 0.0], [float("inf"), 0.0, 0.0]):
            msg = make_frame([[0.0, 0.0, 0.0]] * 21)
            msg["hands"][0]["lm"][7] = bad
            self.assertRejected(msg)

    def test_out_of_range_coordinates(self):
        self.assertRejected(make_frame([[9.0, 0.0, 0.0]] * 21))
        self.assertRejected(make_frame([[0.0, 0.0, 0.0]] * 20 + [[0.0, 0.0, -5.0]]))

    def test_bad_hand_envelope(self):
        self.assertRejected({"type": "lm", "hands": ["nope"]})
        self.assertRejected({"type": "lm", "hands": [{"h": 3, "lm": [[0.0, 0.0, 0.0]] * 21}]})
        self.assertRejected({"type": "lm", "hands": [{"h": "Right", "s": "x", "lm": [[0.0, 0.0, 0.0]] * 21}]})
        self.assertRejected({"type": "lm", "hands": [{"h": "Right", "lm": "nope"}]})

    def test_bad_world_landmarks_reject_the_hand(self):
        msg = make_frame([[0.0, 0.0, 0.0]] * 21, world=[[0.0, 0.0, 0.0]] * 5)
        self.assertRejected(msg)

    def test_bad_size(self):
        msg = make_frame([[0.0, 0.0, 0.0]] * 21)
        msg["size"] = [640, "480"]
        self.assertRejected(msg)
        msg["size"] = [640]
        self.assertRejected(msg)

    def test_missing_hands_key(self):
        self.assertRejected({"type": "lm"})


class SelectHandTest(unittest.TestCase):
    def setUp(self):
        self.right = HandData(None, None, "Right", 0.6)
        self.left = HandData(None, None, "Left", 0.9)

    def test_no_hand(self):
        self.assertIsNone(select_hand([], "any"))

    def test_preferred_handedness(self):
        self.assertIs(select_hand([self.right, self.left], "left"), self.left)
        self.assertIs(select_hand([self.right, self.left], "right"), self.right)

    def test_preferred_handedness_not_seen(self):
        self.assertIsNone(select_hand([self.right], "left"))

    def test_any_takes_the_most_confident(self):
        self.assertIs(select_hand([self.right, self.left], "any"), self.left)


if __name__ == "__main__":
    unittest.main()
