"""Pass, high-pass and cross candidates from possession transitions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from contracts.schemas import BallVisibility, EventCandidate, EventStatus, GameState, Team

from .common import ball_observation, distance, possession_owner


def detect_ball_action_candidates(
    states: Sequence[GameState],
    *,
    attack_directions: Mapping[Team, int] | None = None,
    minimum_pass_distance_m: float = 3.0,
) -> tuple[EventCandidate, ...]:
    ownership = [
        (index, state, possession_owner(state))
        for index, state in enumerate(states)
    ]
    ownership = [item for item in ownership if item[2] is not None]
    events: list[EventCandidate] = []
    for (start_index, start, passer), (end_index, end, receiver) in zip(
        ownership, ownership[1:]
    ):
        if passer is None or receiver is None or passer.track_id == receiver.track_id:
            continue
        if passer.team is Team.UNKNOWN or passer.team is not receiver.team:
            continue
        start_ball = ball_observation(start)
        end_ball = ball_observation(end)
        if (
            start_ball is None
            or end_ball is None
            or start_ball.pitch_position_m is None
            or end_ball.pitch_position_m is None
            or distance(start_ball.pitch_position_m, end_ball.pitch_position_m) < minimum_pass_distance_m
        ):
            continue
        evidence = (
            f"possession changed {passer.track_id}->{receiver.track_id} within team {passer.team.value}",
            "validated pitch coordinates",
        )
        confidence = min(start_ball.confidence, end_ball.confidence, passer.confidence, receiver.confidence)
        events.append(EventCandidate("pass", end.timestamp_s, confidence, EventStatus.PROBABLE, evidence))

        intermediate = states[start_index + 1 : end_index]
        if any(state.ball.visibility is not BallVisibility.VISIBLE for state in intermediate):
            events.append(EventCandidate(
                "high_pass",
                end.timestamp_s,
                confidence * 0.6,
                EventStatus.INDETERMINATE,
                ("ball visibility gap during pass", "height cannot be confirmed from ground projection"),
            ))
        direction = attack_directions.get(passer.team) if attack_directions else None
        if direction in (-1, 1) and _looks_like_cross(
            start_ball.pitch_position_m, end_ball.pitch_position_m, direction
        ):
            events.append(EventCandidate(
                "cross",
                end.timestamp_s,
                confidence,
                EventStatus.PROBABLE,
                ("wide-to-central pass into attacking final third", f"attack_direction={direction}"),
            ))
    return tuple(events)


def _looks_like_cross(
    start: tuple[float, float], end: tuple[float, float], direction: int
) -> bool:
    start_x, start_y = start
    end_x, end_y = end
    starts_wide = start_y <= 14 or start_y >= 54
    ends_central = 14 < end_y < 54
    in_final_third = end_x >= 70 if direction == 1 else end_x <= 35
    moves_forward = end_x > start_x if direction == 1 else end_x < start_x
    return starts_wide and ends_central and in_final_third and moves_forward
