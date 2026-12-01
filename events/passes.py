"""Observed-position pass candidates with conservative uncertainty."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite

from contracts.schemas import EventCandidate, EventStatus, GameState, ObjectType, Team, TrackedObject


@dataclass(frozen=True)
class PassEventConfig:
    pitch_length_m: float = 105.0
    pitch_width_m: float = 68.0
    possession_radius_m: float = 3.0
    minimum_ball_displacement_m: float = 5.0
    wide_channel_width_m: float = 12.0
    penalty_area_depth_m: float = 16.5
    penalty_area_width_m: float = 40.32

    def __post_init__(self) -> None:
        values = tuple(self.__dict__.values())
        if not all(isfinite(value) for value in values):
            raise ValueError("Pass event dimensions must be finite")
        if self.pitch_length_m <= 0 or self.pitch_width_m <= 0:
            raise ValueError("Pitch dimensions must be positive")
        if self.possession_radius_m <= 0 or self.minimum_ball_displacement_m <= 0:
            raise ValueError("Pass distance thresholds must be positive")
        if not 0 < self.wide_channel_width_m < self.pitch_width_m / 2:
            raise ValueError("wide_channel_width_m is invalid")
        if not 0 < self.penalty_area_depth_m < self.pitch_length_m / 2:
            raise ValueError("penalty_area_depth_m is invalid")
        if not 0 < self.penalty_area_width_m < self.pitch_width_m:
            raise ValueError("penalty_area_width_m is invalid")


def pass_candidate(
    previous: GameState,
    current: GameState,
    config: PassEventConfig | None = None,
) -> EventCandidate | None:
    settings = config or PassEventConfig()
    prepared = _prepare(previous, current, settings)
    if prepared is None:
        return None
    if isinstance(prepared, EventCandidate):
        return prepared
    before_ball, after_ball, before_player, after_player = prepared
    assert before_ball.pitch_position_m is not None and after_ball.pitch_position_m is not None
    displacement = _distance(before_ball.pitch_position_m, after_ball.pitch_position_m)
    if displacement < settings.minimum_ball_displacement_m:
        return None
    return EventCandidate(
        event_type="pass_candidate",
        timestamp_s=current.timestamp_s,
        confidence=min(
            before_ball.confidence,
            after_ball.confidence,
            before_player.confidence,
            after_player.confidence,
        ),
        status=EventStatus.PROBABLE,
        evidence=(
            "consecutive_validated_observations",
            "same_known_team_different_nearest_players",
            f"observed_ball_displacement_m={displacement:.3f}",
            "candidate_only_no_possession_inference_between_frames",
        ),
    )


def cross_candidate(
    previous: GameState,
    current: GameState,
    config: PassEventConfig | None = None,
) -> EventCandidate | None:
    settings = config or PassEventConfig()
    base = pass_candidate(previous, current, settings)
    if base is None:
        return None
    if base.status is EventStatus.INDETERMINATE:
        return _indeterminate("cross_candidate", current.timestamp_s, base.evidence)
    before_ball = _ball(previous)
    after_ball = _ball(current)
    assert before_ball is not None and after_ball is not None
    assert before_ball.pitch_position_m is not None and after_ball.pitch_position_m is not None
    if not _wide_channel(before_ball.pitch_position_m, settings):
        return None
    if not _penalty_area(after_ball.pitch_position_m, settings):
        return None
    return EventCandidate(
        event_type="cross_candidate",
        timestamp_s=current.timestamp_s,
        confidence=base.confidence,
        status=EventStatus.PROBABLE,
        evidence=base.evidence + ("origin_in_wide_channel", "destination_in_penalty_area"),
    )


def high_pass_candidate(
    previous: GameState,
    current: GameState,
    config: PassEventConfig | None = None,
) -> EventCandidate:
    base = pass_candidate(previous, current, config)
    evidence = base.evidence if base is not None else ("no_observed_pass_candidate",)
    return _indeterminate(
        "high_pass_candidate",
        current.timestamp_s,
        evidence + ("height_evidence_unavailable_in_contract",),
    )


def _prepare(
    previous: GameState, current: GameState, config: PassEventConfig
) -> tuple[TrackedObject, TrackedObject, TrackedObject, TrackedObject] | EventCandidate | None:
    if current.timestamp_s <= previous.timestamp_s:
        return _indeterminate("pass_candidate", current.timestamp_s, ("timestamps_not_increasing",))
    if not previous.calibration.validated or not current.calibration.validated:
        return _indeterminate("pass_candidate", current.timestamp_s, ("calibration_not_validated",))
    before_ball, after_ball = _ball(previous), _ball(current)
    if before_ball is None or after_ball is None:
        missing = []
        if before_ball is None:
            missing.append("previous_ball_position_missing")
        if after_ball is None:
            missing.append("current_ball_position_missing")
        return _indeterminate("pass_candidate", current.timestamp_s, tuple(missing))
    before_player = _nearest_possessor(previous, before_ball, config.possession_radius_m)
    after_player = _nearest_possessor(current, after_ball, config.possession_radius_m)
    if before_player is None or after_player is None:
        return _indeterminate("pass_candidate", current.timestamp_s, ("nearest_possessor_unavailable",))
    if before_player.team is Team.UNKNOWN or after_player.team is Team.UNKNOWN:
        return _indeterminate("pass_candidate", current.timestamp_s, ("possessor_team_unknown",))
    if before_player.team is not after_player.team:
        return None
    if before_player.track_id == after_player.track_id:
        return None
    return before_ball, after_ball, before_player, after_player


def _ball(state: GameState) -> TrackedObject | None:
    return max(
        (
            obj
            for obj in state.objects
            if obj.object_type is ObjectType.BALL and obj.pitch_position_m is not None
        ),
        key=lambda obj: obj.confidence,
        default=None,
    )


def _nearest_possessor(
    state: GameState, ball: TrackedObject, radius: float
) -> TrackedObject | None:
    assert ball.pitch_position_m is not None
    candidates = [
        (obj, _distance(obj.pitch_position_m, ball.pitch_position_m))
        for obj in state.objects
        if obj.object_type is ObjectType.PLAYER and obj.pitch_position_m is not None
    ]
    candidates = [(obj, distance) for obj, distance in candidates if distance <= radius]
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[1])
    if len(candidates) > 1 and abs(candidates[0][1] - candidates[1][1]) < 1e-9:
        return None
    return candidates[0][0]


def _wide_channel(point: tuple[float, float], config: PassEventConfig) -> bool:
    return point[1] <= config.wide_channel_width_m or point[1] >= config.pitch_width_m - config.wide_channel_width_m


def _penalty_area(point: tuple[float, float], config: PassEventConfig) -> bool:
    x, y = point
    half_width = config.penalty_area_width_m / 2
    centered = config.pitch_width_m / 2 - half_width <= y <= config.pitch_width_m / 2 + half_width
    return centered and (x <= config.penalty_area_depth_m or x >= config.pitch_length_m - config.penalty_area_depth_m)


def _distance(left: tuple[float, float], right: tuple[float, float]) -> float:
    return hypot(left[0] - right[0], left[1] - right[1])


def _indeterminate(event_type: str, timestamp: float, evidence: tuple[str, ...]) -> EventCandidate:
    return EventCandidate(event_type, timestamp, 0.0, EventStatus.INDETERMINATE, evidence)
