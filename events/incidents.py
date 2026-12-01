"""Uncertain contact-risk and card candidates without referee verdicts."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite

from contracts.schemas import EventCandidate, EventStatus, GameState, ObjectType, Team


@dataclass(frozen=True)
class IncidentConfig:
    proximity_threshold_m: float = 1.0

    def __post_init__(self) -> None:
        if not isfinite(self.proximity_threshold_m) or self.proximity_threshold_m <= 0:
            raise ValueError("proximity_threshold_m must be finite and positive")


def contact_risk_candidate(
    state: GameState, config: IncidentConfig | None = None
) -> EventCandidate | None:
    settings = config or IncidentConfig()
    if not state.calibration.validated:
        return _indeterminate("contact_risk_candidate", state.timestamp_s, ("calibration_not_validated",))
    players = [
        obj
        for obj in state.objects
        if obj.object_type is ObjectType.PLAYER
        and obj.team is not Team.UNKNOWN
        and obj.pitch_position_m is not None
    ]
    closest = None
    for index, first in enumerate(players):
        for second in players[index + 1 :]:
            if first.team is second.team:
                continue
            assert first.pitch_position_m is not None and second.pitch_position_m is not None
            distance = hypot(
                first.pitch_position_m[0] - second.pitch_position_m[0],
                first.pitch_position_m[1] - second.pitch_position_m[1],
            )
            if distance <= settings.proximity_threshold_m and (closest is None or distance < closest):
                closest = distance
    if closest is None:
        return None
    return _indeterminate(
        "contact_risk_candidate",
        state.timestamp_s,
        (
            f"opponents_within_m={closest:.3f}",
            "pose_and_physical_contact_unobserved",
            "foul_not_determined",
            "referee_decision_unverified",
        ),
    )


def card_candidate(state: GameState) -> EventCandidate:
    return _indeterminate(
        "card_candidate",
        state.timestamp_s,
        (
            "card_class_not_detected",
            "referee_gesture_unobserved",
            "referee_decision_unverified",
        ),
    )


def _indeterminate(event_type: str, timestamp: float, evidence: tuple[str, ...]) -> EventCandidate:
    return EventCandidate(event_type, timestamp, 0.0, EventStatus.INDETERMINATE, evidence)
