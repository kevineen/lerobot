"""Per-joint soft range limits for the robot console.

One table for the five arm joints, in lerobot's normalized units (-100..100,
RANGE_M100_100): the browser edits them, every console command is clamped through
`clamp()`, and the file is saved next to the other local config
(`local_tools/config/joint_limits.json`, same habit as `home_pose.json`).

`raw_min` / `raw_max` are the servo raw counts observed when that end was captured
with the "現在をmin / 現在をmax" buttons (torque OFF, joint moved by hand). They are
documentation for a later `calibrate_arm.py` run, not an enforcement layer — the
enforcement is the clamp, and behind it the calibration ranges in
`~/.cache/huggingface/lerobot/calibration/robots/so102_amazing_hand/`.
"""

import json
import logging
import time
from pathlib import Path

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
DEFAULT_PATH = HERE.parent / "config" / "joint_limits.json"
NORM_MIN, NORM_MAX = -100.0, 100.0
ENDPOINTS = ("min", "max")


class LimitsError(ValueError):
    """An unknown joint or a value pair that cannot describe a range."""


def default_entry():
    return {
        "min": NORM_MIN,
        "max": NORM_MAX,
        "raw_min": None,
        "raw_max": None,
        "min_captured": False,
        "max_captured": False,
    }


class Limits:
    """{joint: {min, max, raw_min, raw_max}}, loaded once and edited in place."""

    def __init__(self, joints, path=None):
        self.joints = list(joints)
        self.path = Path(path) if path is not None else DEFAULT_PATH
        self.data = {joint: default_entry() for joint in self.joints}
        self._load()

    def _load(self):
        if not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text())
        except (OSError, ValueError):
            logger.warning("joint limits file unreadable, using defaults: %s", self.path)
            return
        stored = payload.get("limits", payload) if isinstance(payload, dict) else {}
        for joint, entry in stored.items():
            if joint not in self.data or not isinstance(entry, dict):
                continue
            try:
                low, high = float(entry.get("min", NORM_MIN)), float(entry.get("max", NORM_MAX))
                self._validate(joint, {"min": low, "max": high})
                self.data[joint] = {
                    "min": low,
                    "max": high,
                    "raw_min": entry.get("raw_min"),
                    "raw_max": entry.get("raw_max"),
                    # old files have no captured flags: a non-default end was set on purpose
                    "min_captured": bool(
                        entry.get("min_captured", low != NORM_MIN or entry.get("raw_min") is not None)
                    ),
                    "max_captured": bool(
                        entry.get("max_captured", high != NORM_MAX or entry.get("raw_max") is not None)
                    ),
                }
            except (TypeError, ValueError, LimitsError):
                logger.warning("invalid limits for %s in %s; keeping defaults", joint, self.path)

    def clamp(self, joint, value):
        if joint not in self.data:
            raise LimitsError(f"unknown joint {joint!r}")
        entry = self.data[joint]
        return float(min(entry["max"], max(entry["min"], value)))

    def as_dict(self):
        return {joint: dict(entry) for joint, entry in self.data.items()}

    def update(self, joint, low=None, high=None):
        """Set min/max from the browser's number fields. A typed end counts as a
        defined range: later captures may swap roles against it."""
        if joint not in self.data:
            raise LimitsError(f"unknown joint {joint!r}")
        entry = dict(self.data[joint])
        if low is not None:
            entry["min"] = float(low)
            entry["min_captured"] = True
        if high is not None:
            entry["max"] = float(high)
            entry["max_captured"] = True
        self._validate(joint, entry)
        self.data[joint] = entry
        return dict(entry)

    def capture(self, joint, endpoint, norm, raw=None):
        """Record the joint's present position as one end of its range.

        Torque must be OFF and the joint moved by hand to the physical stop. The
        pressed `endpoint` is only a hint: the position decides. The normalized
        axis direction is not something the operator can see, so a "max" press at
        a position below the current min is recorded as the min (and vice versa)
        instead of erroring out — wrist_roll's whole range sits on one side of
        zero, and both of its ends are then negative. Only a press strictly
        inside an already-captured range is rejected.
        """
        if joint not in self.data:
            raise LimitsError(f"unknown joint {joint!r}")
        if endpoint not in ENDPOINTS:
            raise LimitsError(f"endpoint must be one of {ENDPOINTS}, got {endpoint!r}")
        value = float(min(NORM_MAX, max(NORM_MIN, norm)))
        entry = dict(self.data[joint])
        if value <= entry["min"]:
            chosen = "min"
        elif value >= entry["max"]:
            chosen = "max"
        elif endpoint == "min" and not entry["min_captured"]:
            chosen = "min"
        elif endpoint == "max" and not entry["max_captured"]:
            chosen = "max"
        else:
            raise LimitsError(
                f"{joint}: 現在位置({value:.2f})が既存の範囲[{entry['min']:.2f}, {entry['max']:.2f}]の内側です。"
                "トルク OFF で端まで動かしてから記録してください"
            )
        if chosen == "min":
            entry["min"] = value
            entry["min_captured"] = True
            if raw is not None:
                entry["raw_min"] = int(raw)
        else:
            entry["max"] = value
            entry["max_captured"] = True
            if raw is not None:
                entry["raw_max"] = int(raw)
        self._validate(joint, entry)
        self.data[joint] = entry
        return dict(entry), chosen

    def finish_record(self, joint, low, high, raw_low=None, raw_high=None):
        """Commit a recorded range (the extremes observed while the joint was
        moved by hand). Both ends become captured."""
        if joint not in self.data:
            raise LimitsError(f"unknown joint {joint!r}")
        low, high = float(low), float(high)
        if not (NORM_MIN <= low < high <= NORM_MAX):
            raise LimitsError(
                f"{joint}: 記録された範囲が不正です (min={low:.2f}, max={high:.2f})"
                " — 関節を動かさなかったか、1 か所で押していないか確認してください"
            )
        entry = dict(self.data[joint])
        entry.update(min=low, max=high, min_captured=True, max_captured=True)
        if raw_low is not None:
            entry["raw_min"] = int(raw_low)
        if raw_high is not None:
            entry["raw_max"] = int(raw_high)
        self._validate(joint, entry)
        self.data[joint] = entry
        return dict(entry)

    @staticmethod
    def _validate(joint, entry):
        low, high = entry.get("min"), entry.get("max")
        if low is None or high is None or not low < high:
            raise LimitsError(f"{joint}: min({low}) < max({high}) が必要です")
        if not (NORM_MIN <= low and high <= NORM_MAX):
            raise LimitsError(f"{joint}: 制限は [{NORM_MIN}, {NORM_MAX}] の範囲で指定してください")

    def save(self):
        payload = {
            "comment": "Per-joint soft range limits in lerobot normalized units (-100..100). "
            "raw_min/raw_max are the servo raw counts observed when the end was captured "
            "(torque OFF, joint moved by hand). Edited from the robot console (:8791).",
            "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "limits": self.as_dict(),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        tmp.replace(self.path)
