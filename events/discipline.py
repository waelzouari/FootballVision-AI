"""Uncertain contact and externally observed card candidates."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from contracts.schemas import EventCandidate, EventStatus, GameState, Team

from .common import distance, player_observations


@dataclass(frozen=True)
class CardVisualObservation:
    timestamp_s: float
    colour: str
    confidence: float
    referee_track_id: int | None = None
    player_track_id: int | None = None


def card_candidate(observation: CardVisualObservation) -> EventCandidate:
    colour = observation.colour.lower()
    if colour not in {"yellow", "red"}:
        raise ValueError("card colour must be yellow or red")
    if not 0 <= observation.confidence <= 1:
        raise ValueError("card confidence must be in [0, 1]")
    return EventCandidate(
        f"{colour}_card",
        observation.timestamp_s,
        observation.confidence,
        EventStatus.INDETERMINATE,
        ("external visual card signal", "official sanction not confirmed"),
    )


def detect_contact_candidates(
    states: Sequence[GameState], *, contact_distance_m: float = 1.2
) -> tuple[EventCandidate, ...]:
    """Spot rapid opponent convergence; output is never a foul verdict."""
    events: list[EventCandidate] = []
    for previous, current in zip(states, states[1:]):
        if not (previous.calibration.validated and current.calibration.validated):
            continue
        previous_by_id = {player.track_id: player for player in player_observations(previous)}
        players = [player for player in player_observations(current) if player.pitch_position_m]
        for index, first in enumerate(players):
            for second in players[index + 1 :]:
                if first.team is Team.UNKNOWN or second.team is Team.UNKNOWN or first.team is second.team:
                    continue
                before_first = previous_by_id.get(first.track_id)
                before_second = previous_by_id.get(second.track_id)
                if (
                    before_first is None
                    or before_second is None
                    or before_first.pitch_position_m is None
                    or before_second.pitch_position_m is None
                ):
                    continue
                before_distance = distance(before_first.pitch_position_m, before_second.pitch_position_m)
                current_distance = distance(first.pitch_position_m, second.pitch_position_m)
                if before_distance > contact_distance_m * 2 and current_distance <= contact_distance_m:
                    events.append(EventCandidate(
                        "foul",
                        current.timestamp_s,
                        min(first.confidence, second.confidence) * 0.4,
                        EventStatus.INDETERMINATE,
                        ("opponents rapidly converged within contact distance", "contact and infringement not confirmed"),
                    ))
    return tuple(events)
