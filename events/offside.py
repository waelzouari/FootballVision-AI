"""Indeterminate offside-position prototype."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from contracts.schemas import EventCandidate, EventStatus, GameState, Team

from .common import ball_observation, player_observations, possession_owner


def detect_offside_candidates(
    states: Sequence[GameState],
    *,
    attack_directions: Mapping[Team, int],
    pitch_length_m: float = 105.0,
) -> tuple[EventCandidate, ...]:
    """Flag geometric offside position; never claim an offside offence."""
    events: list[EventCandidate] = []
    ownership = [(state, possession_owner(state)) for state in states]
    ownership = [item for item in ownership if item[1] is not None]
    for (start, passer), (end, receiver) in zip(ownership, ownership[1:]):
        if passer is None or receiver is None or passer.track_id == receiver.track_id:
            continue
        if passer.team is Team.UNKNOWN or passer.team is not receiver.team:
            continue
        direction = attack_directions.get(passer.team)
        if direction not in (-1, 1):
            continue
        receiver_at_pass = next(
            (player for player in player_observations(start) if player.track_id == receiver.track_id),
            None,
        )
        ball = ball_observation(start)
        defenders = [
            player for player in player_observations(start)
            if player.team not in (passer.team, Team.UNKNOWN) and player.pitch_position_m is not None
        ]
        if (
            receiver_at_pass is None
            or receiver_at_pass.pitch_position_m is None
            or ball is None
            or ball.pitch_position_m is None
            or len(defenders) < 2
        ):
            continue
        defender_x = sorted(player.pitch_position_m[0] for player in defenders if player.pitch_position_m)
        second_last = defender_x[-2] if direction == 1 else defender_x[1]
        attacker_x = receiver_at_pass.pitch_position_m[0]
        ball_x = ball.pitch_position_m[0]
        beyond = (
            attacker_x > max(second_last, ball_x, pitch_length_m / 2)
            if direction == 1
            else attacker_x < min(second_last, ball_x, pitch_length_m / 2)
        )
        if beyond:
            events.append(EventCandidate(
                "offside",
                start.timestamp_s,
                min(receiver_at_pass.confidence, ball.confidence) * 0.5,
                EventStatus.INDETERMINATE,
                (
                    "receiver appears beyond ball and second-last defender at candidate pass frame",
                    "pass timing and active involvement are not confirmed",
                ),
            ))
    return tuple(events)
