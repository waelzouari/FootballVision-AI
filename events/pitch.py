"""Geometry-based corner and goal candidates with explicit uncertainty."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from contracts.schemas import EventCandidate, EventStatus, GameState, ObjectType, TrackedObject


@dataclass(frozen=True)
class PitchEventConfig:
    pitch_length_m: float = 105.0
    pitch_width_m: float = 68.0
    goal_width_m: float = 7.32
    corner_radius_m: float = 3.0
    boundary_tolerance_m: float = 0.2

    def __post_init__(self) -> None:
        values = (
            self.pitch_length_m,
            self.pitch_width_m,
            self.goal_width_m,
            self.corner_radius_m,
            self.boundary_tolerance_m,
        )
        if not all(isfinite(value) for value in values):
            raise ValueError("Pitch event dimensions must be finite")
        if self.pitch_length_m <= 0 or self.pitch_width_m <= 0:
            raise ValueError("Pitch dimensions must be positive")
        if not 0 < self.goal_width_m < self.pitch_width_m:
            raise ValueError("goal_width_m must be inside the pitch width")
        if not 0 <= self.corner_radius_m < self.pitch_width_m / 2:
            raise ValueError("corner_radius_m is invalid")
        if self.boundary_tolerance_m < 0:
            raise ValueError("boundary_tolerance_m must be nonnegative")


def goal_candidate(
    previous: GameState,
    current: GameState,
    config: PitchEventConfig | None = None,
) -> EventCandidate | None:
    """Return a probable goal-line crossing, never an official goal verdict."""
    settings = config or PitchEventConfig()
    evidence = _observed_pair(previous, current)
    if isinstance(evidence, EventCandidate):
        return _indeterminate("goal_candidate", current.timestamp_s, evidence.evidence)
    before, after = evidence
    if not _time_advances(previous, current):
        return _indeterminate("goal_candidate", current.timestamp_s, ("timestamps_not_increasing",))
    side = _goal_line_crossing(before.pitch_position_m, after.pitch_position_m, settings)
    if side is None:
        return None
    assert after.pitch_position_m is not None
    goal_min = (settings.pitch_width_m - settings.goal_width_m) / 2
    goal_max = (settings.pitch_width_m + settings.goal_width_m) / 2
    y = after.pitch_position_m[1]
    if not goal_min <= y <= goal_max:
        return None
    return EventCandidate(
        event_type="goal_candidate",
        timestamp_s=current.timestamp_s,
        confidence=min(before.confidence, after.confidence),
        status=EventStatus.PROBABLE,
        evidence=(
            "consecutive_validated_ball_observations",
            f"crossed_{side}_goal_line",
            "crossing_between_goal_posts",
            "candidate_only_not_referee_verdict",
        ),
    )


def corner_candidate(
    previous: GameState,
    current: GameState,
    config: PitchEventConfig | None = None,
) -> EventCandidate | None:
    """Return a probable corner-area goal-line exit candidate."""
    settings = config or PitchEventConfig()
    evidence = _observed_pair(previous, current)
    if isinstance(evidence, EventCandidate):
        return _indeterminate("corner_candidate", current.timestamp_s, evidence.evidence)
    before, after = evidence
    if not _time_advances(previous, current):
        return _indeterminate("corner_candidate", current.timestamp_s, ("timestamps_not_increasing",))
    side = _goal_line_crossing(before.pitch_position_m, after.pitch_position_m, settings)
    if side is None:
        return None
    assert after.pitch_position_m is not None
    y = after.pitch_position_m[1]
    near_corner = y <= settings.corner_radius_m or y >= settings.pitch_width_m - settings.corner_radius_m
    if not near_corner:
        return None
    return EventCandidate(
        event_type="corner_candidate",
        timestamp_s=current.timestamp_s,
        confidence=min(before.confidence, after.confidence),
        status=EventStatus.PROBABLE,
        evidence=(
            "consecutive_validated_ball_observations",
            f"crossed_{side}_goal_line",
            "crossing_near_corner_area",
            "last_touch_unknown",
        ),
    )


def _observed_pair(
    previous: GameState, current: GameState
) -> tuple[TrackedObject, TrackedObject] | EventCandidate:
    if not previous.calibration.validated or not current.calibration.validated:
        return _indeterminate("pitch_event", current.timestamp_s, ("calibration_not_validated",))
    before = _observed_ball(previous)
    after = _observed_ball(current)
    missing: list[str] = []
    if before is None:
        missing.append("previous_ball_position_missing")
    if after is None:
        missing.append("current_ball_position_missing")
    if missing:
        return _indeterminate("pitch_event", current.timestamp_s, tuple(missing))
    return before, after


def _observed_ball(state: GameState) -> TrackedObject | None:
    balls = (
        obj
        for obj in state.objects
        if obj.object_type is ObjectType.BALL and obj.pitch_position_m is not None
    )
    return max(balls, key=lambda obj: obj.confidence, default=None)


def _goal_line_crossing(
    before: tuple[float, float] | None,
    after: tuple[float, float] | None,
    config: PitchEventConfig,
) -> str | None:
    if before is None or after is None:
        return None
    before_x, _ = before
    after_x, _ = after
    tolerance = config.boundary_tolerance_m
    if before_x >= 0 and after_x < -tolerance:
        return "left"
    if before_x <= config.pitch_length_m and after_x > config.pitch_length_m + tolerance:
        return "right"
    return None


def _time_advances(previous: GameState, current: GameState) -> bool:
    return current.timestamp_s > previous.timestamp_s


def _indeterminate(
    event_type: str, timestamp_s: float, evidence: tuple[str, ...]
) -> EventCandidate:
    return EventCandidate(
        event_type=event_type,
        timestamp_s=timestamp_s,
        confidence=0.0,
        status=EventStatus.INDETERMINATE,
        evidence=evidence,
    )
