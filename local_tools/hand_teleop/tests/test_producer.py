import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pc"))

import numpy as np  # noqa: E402

import producer_py as pp  # noqa: E402
from synth import synth_hand  # noqa: E402
from wire import lm_message, parse_frame  # noqa: E402


def landmark_objects(points):
    return [SimpleNamespace(x=float(x), y=float(y), z=float(z)) for x, y, z in points]


def fake_result(lm, handedness="Right", score=0.9, with_world=True):
    """What mediapipe returns for one hand, without needing mediapipe to build it."""
    category = SimpleNamespace(category_name=handedness, display_name=handedness, score=score)
    return SimpleNamespace(
        hand_landmarks=[landmark_objects(lm)],
        hand_world_landmarks=[landmark_objects(np.asarray(lm) * 0.1)] if with_world else [],
        handedness=[[category]],
    )


class HandsOfTest(unittest.TestCase):
    def test_result_becomes_a_wire_frame(self):
        lm = synth_hand(aspect=640 / 480)
        message = lm_message(pp.hands_of(fake_result(lm)), size=(640, 480), t=5)
        sample = parse_frame(message)
        self.assertIsNotNone(sample)
        self.assertEqual(len(sample.hands), 1)
        hand = sample.hands[0]
        self.assertEqual(hand.handedness, "Right")
        self.assertAlmostEqual(hand.score, 0.9)
        self.assertEqual(hand.lm.shape, (21, 3))
        self.assertLess(float(np.abs(hand.lm - lm).max()), 1e-5)
        self.assertIsNotNone(hand.world)

    def test_no_hand(self):
        empty = SimpleNamespace(hand_landmarks=[], hand_world_landmarks=[], handedness=[])
        self.assertEqual(pp.hands_of(empty), [])
        sample = parse_frame(lm_message(pp.hands_of(empty)))
        self.assertEqual(sample.hands, [])

    def test_without_world_landmarks(self):
        sample = parse_frame(lm_message(pp.hands_of(fake_result(synth_hand(), with_world=False))))
        self.assertIsNone(sample.hands[0].world)


class DrawTest(unittest.TestCase):
    def test_draws_the_hand_and_the_text(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        drawn = pp.draw(frame, fake_result(synth_hand(aspect=640 / 480)), ["ENGAGE off", "Pi: connected"])
        self.assertEqual(drawn.shape, frame.shape)
        self.assertGreater(int((drawn != 0).any(axis=2).sum()), 500)


class KeysTest(unittest.TestCase):
    def test_hold(self):
        keys = pp.Keys(always=False)
        self.assertFalse(keys.engage)
        keys.set_held(True)
        self.assertTrue(keys.engage)
        keys.set_held(False)
        self.assertFalse(keys.engage)

    def test_toggle(self):
        keys = pp.Keys(always=False)
        keys.toggle()
        self.assertTrue(keys.engage)
        keys.toggle()
        self.assertFalse(keys.engage)

    def test_stop_releases_and_raises_one_estop(self):
        keys = pp.Keys(always=False)
        keys.set_held(True)
        keys.toggle()
        keys.stop()
        self.assertFalse(keys.engage)
        self.assertTrue(keys.take_estop())
        self.assertFalse(keys.take_estop())
        self.assertFalse(keys.quit)

    def test_always(self):
        keys = pp.Keys(always=True)
        keys.stop()
        self.assertTrue(keys.engage)  # --engage always cannot be released by the stop key


class SenderQueueTest(unittest.TestCase):
    def test_old_frames_are_dropped_when_full(self):
        sender = pp.Sender("ws://127.0.0.1:1/ws")
        for i in range(10):
            sender.send_frame({"i": i})
        kept = [sender._frames.get_nowait()["i"] for _ in range(sender._frames.qsize())]
        self.assertEqual(kept, [6, 7, 8, 9])

    def test_control_message_survives_full_queue_and_is_taken_once(self):
        sender = pp.Sender("ws://127.0.0.1:1/ws")
        for i in range(10):
            sender.send_frame({"i": i})
        sender.send_estop()
        self.assertEqual(sender._take_control(), {"type": "estop"})
        self.assertIsNone(sender._take_control())
        sender.send_control(True)
        self.assertEqual(sender._take_control(), {"type": "control", "engage": True})


class OpenSourceTest(unittest.TestCase):
    def test_missing_file_is_a_clear_error(self):
        with self.assertRaises(SystemExit):
            pp.open_source("/nonexistent/video.mp4", 640, 480)


class ReplayTest(unittest.TestCase):
    def test_replay_file_is_read(self):
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lm.jsonl"
            lines = [json.dumps(lm_message([], t=i)) for i in range(3)]
            path.write_text("\n".join(lines) + "\n")
            self.assertEqual([f["t"] for f in pp.read_replay(path)], [0, 1, 2])
            path.write_text("\n")
            with self.assertRaises(SystemExit):
                pp.read_replay(path)


if __name__ == "__main__":
    unittest.main()
