#!/usr/bin/env python
"""State machine of the hand teleop: one `tick()` per control period.

    disarmed                     ESTOP was pressed, or motion was not enabled yet. Hold.
    no_producer / stale          nothing (recent) to follow. Hold.
    no_hand                      the producer is live but sees no (matching) hand. Hold.
    idle                         the producer is live but its dead-man switch is off. Hold.
    engaged                      fingers follow the hand, the arm follows the movement since the
                                 switch was pressed.

"Hold" means no command at all: the arm keeps its last goal, the hand keeps its pose, and the arm
reference is dropped so that the next engagement starts from where everything actually is.
"""

import logging
from dataclasses import dataclass

from mapping import ArmDeltaMapper, FingerSmoother, PalmFeatures, finger_curls, palm_features
from wire import HandSample, select_hand

logger = logging.getLogger(__name__)

CONTROLS = ("hand", "arm", "arm_hand")
STATES = ("disarmed", "no_producer", "stale", "no_hand", "idle", "engaged")


@dataclass
class TickResult:
    state: str
    palm: PalmFeatures | None = None
    curls: dict[str, float] | None = None  # finger goals after smoothing
    arm_targets: dict[str, float] | None = None  # joint targets, before the speed limit of the robot
    arm_sent: dict[str, float] | None = None  # joint goals the robot accepted
    fingers_sent: dict[str, float] | None = None


class HandTeleop:
    def __init__(
        self,
        sink,
        mapper: ArmDeltaMapper,
        fingers: FingerSmoother,
        control: str = "hand",
        hand: str = "any",
        stale_s: float = 0.3,
        curl_source: str = "lm",
        curl_angles: tuple[float, float] = (20.0, 160.0),
    ):
        if control not in CONTROLS:
            raise ValueError(f"control must be one of {CONTROLS}, not {control!r}")
        if curl_source not in ("lm", "world"):
            raise ValueError(f"curl_source must be 'lm' or 'world', not {curl_source!r}")
        self.sink = sink
        self.mapper = mapper
        self.fingers = fingers
        self.control = control
        self.hand = hand
        self.stale_s = stale_s
        self.curl_source = curl_source
        self.curl_angles = curl_angles
        self.armed = True
        self.state = "disarmed"
        self._now: float | None = None

    def arm(self) -> None:
        self.armed = True

    def disarm(self) -> None:
        self.armed = False

    def tick(self, sample: HandSample | None, engage: bool, age_s: float, now: float) -> TickResult:
        """One control period. `sample` is the latest landmark frame, `engage` the producer's switch."""
        hand = select_hand(sample.hands, self.hand) if sample is not None else None
        if not self.armed:
            state = "disarmed"
        elif sample is None:
            state = "no_producer"
        elif age_s > self.stale_s:
            state = "stale"
        elif hand is None:
            state = "no_hand"
        elif not engage:
            state = "idle"
        else:
            state = "engaged"

        dt_s = now - self._now if self._now is not None else 0.0
        self._now = now
        if state != "engaged":
            if self.state == "engaged":
                logger.info(f"motion on hold ({state})")
            elif state != self.state:
                logger.debug(f"state {self.state} -> {state}")
            self.state = state
            self.mapper.reset()
            return TickResult(state)

        use_world = self.curl_source == "world" and hand.world is not None
        points = hand.world if use_world else hand.lm
        aspect = 1.0 if use_world else sample.aspect  # world landmarks are metric
        # the palm is always taken from the normalised landmarks: the world ones are hand-centred, so
        # they carry no position and following them would not move the arm
        palm = palm_features(hand.lm, sample.aspect)
        curls = finger_curls(points, *self.curl_angles, aspect=aspect)
        if self.state != "engaged":  # rising edge of the switch: the current pose is the new reference
            self.mapper.engage(palm, self.sink.current_joints())
            self.fingers.reset(curls)
            logger.info(f"engaged, following a {hand.handedness.lower()} hand")
        self.state = "engaged"

        smoothed = self.fingers.update(curls, dt_s)
        targets = self.mapper.update(palm, dt_s)
        arm_sent = self.sink.send_arm(targets) if "arm" in self.control else None
        fingers_sent = self.sink.send_fingers(smoothed) if "hand" in self.control else None
        return TickResult("engaged", palm, smoothed, targets, arm_sent, fingers_sent)
