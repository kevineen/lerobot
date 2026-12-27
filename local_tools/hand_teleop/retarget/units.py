"""Units of the real robot, between the model, the servo bus and lerobot.

Arm: model radians of the integrated MJCF <-> Feetech bus steps as lerobot reads them with
normalize=False (homing applied; `raw_counts` in mount.json) <-> lerobot's normalised values
(-100..100, RANGE_M100_100).

    mount.json:   model_deg = sign * raw_deg + offset_deg,   raw_deg = raw_counts * 360 / 4096
    lerobot:      norm = (counts - range_min) / (range_max - range_min) * 200 - 100

Hand: MJCF motor degrees <-> the fork's servo angles (see HandUnits).
"""

import numpy as np

from mapping import ARM_JOINTS

COUNTS_PER_TURN = 4096


def counts_to_deg(counts) -> np.ndarray:
    return np.asarray(counts, dtype=float) * 360.0 / COUNTS_PER_TURN


def deg_to_counts(deg) -> np.ndarray:
    return np.asarray(deg, dtype=float) * COUNTS_PER_TURN / 360.0


class ArmUnits:
    """The five arm joints in the three units. The tables come from mount.json `joint_map`."""

    def __init__(self, sign, offset_deg, range_min, range_max):
        self.sign = np.asarray(sign, dtype=float)
        self.offset_deg = np.asarray(offset_deg, dtype=float)
        self.range_min = np.asarray(range_min, dtype=float)
        self.range_max = np.asarray(range_max, dtype=float)

    @classmethod
    def from_mount(cls, mount: dict, joints=ARM_JOINTS) -> "ArmUnits":
        table = mount["joint_map"]["joints"]
        return cls(
            [table[j]["sign"] for j in joints],
            [table[j]["offset_deg"] for j in joints],
            [table[j]["limits_counts"][0] for j in joints],
            [table[j]["limits_counts"][1] for j in joints],
        )

    def model_to_counts(self, rad) -> np.ndarray:
        model_deg = np.degrees(np.asarray(rad, dtype=float))
        counts = deg_to_counts((model_deg - self.offset_deg) / self.sign)
        return np.clip(counts, self.range_min, self.range_max)

    def counts_to_model(self, counts) -> np.ndarray:
        return np.radians(self.sign * counts_to_deg(counts) + self.offset_deg)

    def counts_to_normalized(self, counts) -> np.ndarray:
        counts = np.clip(np.asarray(counts, dtype=float), self.range_min, self.range_max)
        return (counts - self.range_min) / (self.range_max - self.range_min) * 200.0 - 100.0

    def normalized_to_counts(self, norm) -> np.ndarray:
        norm = np.clip(np.asarray(norm, dtype=float), -100.0, 100.0)
        return (norm + 100.0) / 200.0 * (self.range_max - self.range_min) + self.range_min

    def model_to_normalized(self, rad) -> np.ndarray:
        return self.counts_to_normalized(self.model_to_counts(rad))

    def normalized_to_model(self, norm) -> np.ndarray:
        return self.counts_to_model(self.normalized_to_counts(norm))


#: servo i of the hand takes the MJCF motor ``THUMB_ORDER[i]``. Motors 1..6 (index, middle, ring)
#: follow the servos in order. The thumb (finger4) is the same module mounted round the other way:
#: in the MJCF its motor 2 flexes and its motor 1 swings it toward the fingers, the reverse of the
#: other fingers, while the fork closes every finger with the first servo positive. So servo 7
#: takes motor 2 and servo 8 motor 1. PROVISIONAL: tools/describe_hand_motors.py shows why.
THUMB_ORDER = (0, 1, 2, 3, 4, 5, 7, 6)


class HandUnits:
    """The hand's 8 motors between MJCF model degrees and the fork's servo angles.

    The fork moves servo i to MiddlePos[i] + angle[i] (degrees). How that angle relates to the MJCF
    motor angles is: angle[i] = sign[i] * motor[order[i]] + bias[i], with the motor order above.
    The sign (+1) and the bias (0) assume that the MJCF zero is the measured middle pose: that is
    PROVISIONAL. Check it on the real hand (tools/describe_hand_motors.py, then
    local_tools/hand_direction_test.py) before trusting `hand.mode: motors`.
    """

    def __init__(self, order=THUMB_ORDER, sign=None, bias_deg=None):
        self.order = np.asarray(THUMB_ORDER if order is None else order, dtype=int)
        self.sign = np.ones(8) if sign is None else np.asarray(sign, dtype=float)
        self.bias_deg = np.zeros(8) if bias_deg is None else np.asarray(bias_deg, dtype=float)

    @classmethod
    def from_dict(cls, data: dict | None) -> "HandUnits":
        data = dict(data or {})
        unknown = set(data) - {"order", "sign", "bias_deg"}
        if unknown:
            raise ValueError(f"Unknown hand_units option(s): {sorted(unknown)}")
        units = cls(data.get("order"), data.get("sign"), data.get("bias_deg"))
        if sorted(units.order.tolist()) != list(range(8)):
            raise ValueError("hand_units.order must be a permutation of 0..7")
        if units.sign.shape != (8,) or units.bias_deg.shape != (8,) or not np.isin(units.sign, (-1.0, 1.0)).all():
            raise ValueError("hand_units needs 8 signs of +-1 and 8 biases")
        return units

    def to_servo_angles(self, motor_deg) -> np.ndarray:
        """Angles for the fork's `_move_hand` from MJCF motor degrees (8,)."""
        return self.sign * np.asarray(motor_deg, dtype=float)[self.order] + self.bias_deg

    def to_motor_deg(self, servo_angles) -> np.ndarray:
        motor = np.zeros(8)
        motor[self.order] = (np.asarray(servo_angles, dtype=float) - self.bias_deg) / self.sign
        return motor
