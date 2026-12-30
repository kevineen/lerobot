"""Units of the real robot, between the model, the servo bus and lerobot.

Arm: model radians of the integrated MJCF <-> Feetech bus steps as lerobot reads them with
normalize=False (homing applied; `raw_counts` in mount.json) <-> lerobot's normalised values
(-100..100, RANGE_M100_100).

    mount.json:   model_deg = sign * raw_deg + offset_deg,   raw_deg = raw_counts * 360 / 4096
    lerobot:      norm = (counts - range_min) / (range_max - range_min) * 200 - 100

The raw counts of the mount.json table belong to the homing frame the servos were in when the
table was recorded (`joint_map.homing_frame`). A Feetech servo reports Present_Position =
Actual_Position - Homing_Offset, so the same pose reads differently after every re-homing and the
table has to be moved into the current frame (`ArmUnits.from_mount(..., homing_offsets=...)`).
A floor-limit box computed with the table left in its old frame let the arm hit the table
(so101-lab design_notes F-20261230-01).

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
    """The five arm joints in the three units. The tables come from mount.json `joint_map`.

    `range_min` / `range_max` are the clip limits in raw counts. A range may run past 4095 —
    `from_mount` makes one when a recorded range is moved across 0/4095 — and the clipping
    then treats the counts as positions on the circle of one turn.
    """

    def __init__(self, sign, offset_deg, range_min, range_max):
        self.sign = np.asarray(sign, dtype=float)
        self.offset_deg = np.asarray(offset_deg, dtype=float)
        self.range_min = np.asarray(range_min, dtype=float)
        self.range_max = np.asarray(range_max, dtype=float)
        #: homing offsets the table is valid for (raw counts, {joint: value}); None = as recorded
        self.homing_offsets = None

    @classmethod
    def from_mount(
        cls, mount: dict, joints=ARM_JOINTS, homing_offsets: dict | None = None, limits: dict | None = None
    ) -> "ArmUnits":
        """The table of mount.json `joint_map`, in the frame the servos are in *now*.

        Without `homing_offsets` the table stays in its recorded frame: only right for the
        mount.json's own recorded poses. For anything read from or sent to the servos pass their
        current homing offsets ({joint: raw counts}, the calibration file's `homing_offset`):
        Present_Position = Actual_Position - Homing_Offset, so an offset that grew by `shift`
        moves every reading down by `shift` and the table's offset_deg up by sign * shift.
        `limits` ({joint: (min, max)} raw counts) replaces the clip range — give the
        calibration's ranges, since the bus maps normalised values with exactly those.
        """
        table = mount["joint_map"]["joints"]
        sign = [table[j]["sign"] for j in joints]
        offset = [table[j]["offset_deg"] for j in joints]
        low = [float(table[j]["limits_counts"][0]) for j in joints]
        high = [float(table[j]["limits_counts"][1]) for j in joints]
        if homing_offsets is not None:
            recorded = mount["joint_map"].get("homing_frame", {}).get("homing_offsets")
            if recorded is None:
                raise ValueError(
                    "mount.json joint_map has no 'homing_frame.homing_offsets' (the homing offsets "
                    "its raw counts were recorded with): the table cannot be moved into the servos' frame"
                )
            missing = [j for j in joints if j not in homing_offsets or j not in recorded]
            if missing:
                raise ValueError(f"homing offsets missing for {missing}")
            for i, joint in enumerate(joints):
                shift = float(homing_offsets[joint]) - float(recorded[joint])
                offset[i] += sign[i] * shift * 360.0 / COUNTS_PER_TURN
                low[i] = (low[i] - shift) % COUNTS_PER_TURN
                high[i] = low[i] + float(table[joint]["limits_counts"][1]) - float(table[joint]["limits_counts"][0])
        if limits is not None:
            low = [float(limits[j][0]) for j in joints]
            high = [float(limits[j][1]) for j in joints]
        units = cls(sign, offset, low, high)
        if homing_offsets is not None:
            units.homing_offsets = {j: float(homing_offsets[j]) for j in joints}
        return units

    def _clip_counts(self, counts) -> np.ndarray:
        """Counts clamped into [range_min, range_max]. A range that runs past 4095 (moved across
        0/4095, or the full turn) is an arc on the circle of one turn: counts are taken modulo
        the turn and a value in the gap goes to the nearer end. Other ranges clip plainly."""
        counts = np.broadcast_to(np.asarray(counts, dtype=float), self.sign.shape)
        span = self.range_max - self.range_min
        pos = (counts - self.range_min) % COUNTS_PER_TURN
        nearer_max = pos - span < COUNTS_PER_TURN - pos
        on_circle = np.where(pos <= span, self.range_min + pos, np.where(nearer_max, self.range_max, self.range_min))
        return np.where(self.range_max > COUNTS_PER_TURN, on_circle, np.clip(counts, self.range_min, self.range_max))

    def _in_turn(self, counts) -> np.ndarray:
        """A range that runs past 4095 reports its counts back on 0..4095."""
        return np.where(self.range_max > COUNTS_PER_TURN, counts % COUNTS_PER_TURN, counts)

    def model_to_counts(self, rad) -> np.ndarray:
        model_deg = np.degrees(np.broadcast_to(np.asarray(rad, dtype=float), self.sign.shape))
        counts = deg_to_counts((model_deg - self.offset_deg) / self.sign)
        return self._in_turn(self._clip_counts(counts))

    def counts_to_model(self, counts) -> np.ndarray:
        return np.radians(self.sign * counts_to_deg(counts) + self.offset_deg)

    def counts_to_normalized(self, counts) -> np.ndarray:
        counts = self._clip_counts(np.asarray(counts, dtype=float))
        return (counts - self.range_min) / (self.range_max - self.range_min) * 200.0 - 100.0

    def normalized_to_counts(self, norm) -> np.ndarray:
        norm = np.clip(np.asarray(norm, dtype=float), -100.0, 100.0)
        return self._in_turn((norm + 100.0) / 200.0 * (self.range_max - self.range_min) + self.range_min)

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
