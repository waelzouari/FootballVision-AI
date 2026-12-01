"""Offside-position candidates; involvement and decisions remain unverified."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite
from typing import Literal

from contracts.schemas import EventCandidate, EventStatus, GameState, ObjectType, Team, TrackedObject

from .passes import PassEventConfig, pass_candidate

AttackDirection = Literal["left", "right"]


@dataclass(frozen=True)
class OffsideConfig:
    pitch_length_m: float = 105.0
    receiver_radius_m: float = 3.0
    position_tolerance_m: float = 0.2

    def __post_init__(self) -> None:
        if not all(isfinite(value) for value in self.__dict__.values()):
            raise ValueError("Offside configuration must be finite")
        if self.pitch_length_m <= 0 or self.receiver_radius_m <= 0:
            raise ValueError("Offside dimensions must be positive")
        if self.position_tolerance_m < 0:
            raise ValueError("position_tolerance_m must be nonnegative")


def offside_position_candidate(
    previous: GameState,
    current: GameState,
    *,
    attacking_team: Team,
    attack_direction: AttackDirection,
    config: OffsideConfig | None = None,
) -> EventCandidate | None:
    settings = config or OffsideConfig()
    if attacking_team is Team.UNKNOWN:
        raise ValueError("attacking_team must be Team.A or Team.B")
    if attack_direction not in ("left", "right"):
        raise ValueError("attack_direction must be 'left' or 'right'")
    observed_pass = pass_candidate(
        previous,
        current,
        PassEventConfig(possession_radius_m=settings.receiver_radius_m),
    )
    if observed_pass is None:
        return None
    if observed_pass.status is EventStatus.INDETERMINATE:
        return _indeterminate(current.timestamp_s, observed_pass.evidence)
    ball_before = _ball(previous)
    ball_after = _ball(current)
    if ball_before is None or ball_after is None:
        return _indeterminate(current.timestamp_s, ("observed_ball_positions_missing",))
    receiver_current = _nearest_team_player(current, ball_after, attacking_team, settings.receiver_radius_m)
    if receiver_current is None:
        return _indeterminate(current.timestamp_s, ("receiver_not_observed",))
    receiver_at_pass = next(
        (
            obj
            for obj in previous.objects
            if obj.object_type is ObjectType.PLAYER
            and obj.track_id == receiver_current.track_id
            and obj.team is attacking_team
            and obj.pitch_position_m is not None
        ),
        None,
    )
    if receiver_at_pass is None:
        return _indeterminate(current.timestamp_s, ("receiver_position_at_pass_missing",))
    defenders = [
        obj
        for obj in previous.objects
        if obj.object_type is ObjectType.PLAYER
        and obj.team not in (Team.UNKNOWN, attacking_team)
        and obj.pitch_position_m is not None
    ]
    if len(defenders) < 2:
        return _indeterminate(current.timestamp_s, ("fewer_than_two_observed_defenders",))
    assert ball_before.pitch_position_m is not None
    assert receiver_at_pass.pitch_position_m is not None
    receiver_x = receiver_at_pass.pitch_position_m[0]
    ball_x = ball_before.pitch_position_m[0]
    defender_xs = sorted(obj.pitch_position_m[0] for obj in defenders if obj.pitch_position_m is not None)
    tolerance = settings.position_tolerance_m
    if attack_direction == "right":
        second_last = defender_xs[-2]
        beyond = receiver_x > max(ball_x, second_last) + tolerance
        opponent_half = receiver_x > settings.pitch_length_m / 2
    else:
        second_last = defender_xs[1]
        beyond = receiver_x < min(ball_x, second_last) - tolerance
        opponent_half = receiver_x < settings.pitch_length_m / 2
    if not (beyond and opponent_half):
        return None
    return EventCandidate(
        "offside_position_candidate",
        current.timestamp_s,
        observed_pass.confidence,
        EventStatus.PROBABLE,
        (
            "probable_observed_pass",
            "receiver_beyond_ball_and_second_last_defender_at_pass_time",
            "receiver_in_opponent_half",
            "player_involvement_unverified",
            "referee_decision_unverified",
        ),
    )


def _ball(state: GameState) -> TrackedObject | None:
    return max(
        (obj for obj in state.objects if obj.object_type is ObjectType.BALL and obj.pitch_position_m is not None),
        key=lambda obj: obj.confidence,
        default=None,
    )


def _nearest_team_player(
    state: GameState, ball: TrackedObject, team: Team, radius: float
) -> TrackedObject | None:
    assert ball.pitch_position_m is not None
    candidates = []
    for obj in state.objects:
        if obj.object_type is not ObjectType.PLAYER or obj.team is not team or obj.pitch_position_m is None:
            continue
        distance = hypot(
            obj.pitch_position_m[0] - ball.pitch_position_m[0],
            obj.pitch_position_m[1] - ball.pitch_position_m[1],
        )
        if distance <= radius:
            candidates.append((distance, obj))
    candidates.sort(key=lambda item: item[0])
    if not candidates or (len(candidates) > 1 and abs(candidates[0][0] - candidates[1][0]) < 1e-9):
        return None
    return candidates[0][1]


def _indeterminate(timestamp: float, evidence: tuple[str, ...]) -> EventCandidate:
    return EventCandidate(
        "offside_position_candidate", timestamp, 0.0, EventStatus.INDETERMINATE, evidence
    )
