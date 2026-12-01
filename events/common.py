"""Shared observation helpers for event candidate modules."""

from __future__ import annotations

from math import hypot

from contracts.schemas import GameState, ObjectType, TrackedObject


def ball_observation(state: GameState) -> TrackedObject | None:
    balls = [item for item in state.objects if item.object_type is ObjectType.BALL]
    return max(balls, key=lambda item: item.confidence, default=None)


def player_observations(state: GameState) -> tuple[TrackedObject, ...]:
    return tuple(item for item in state.objects if item.object_type is ObjectType.PLAYER)


def distance(first: tuple[float, float], second: tuple[float, float]) -> float:
    return hypot(first[0] - second[0], first[1] - second[1])


def possession_owner(
    state: GameState, *, max_distance_m: float = 3.0
) -> TrackedObject | None:
    if not state.calibration.validated:
        return None
    ball = ball_observation(state)
    if ball is None or ball.pitch_position_m is None:
        return None
    candidates = [
        (distance(player.pitch_position_m, ball.pitch_position_m), player)
        for player in player_observations(state)
        if player.pitch_position_m is not None
    ]
    if not candidates:
        return None
    nearest_distance, nearest = min(candidates, key=lambda item: item[0])
    return nearest if nearest_distance <= max_distance_m else None
