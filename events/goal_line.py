"""Goal-line crossing candidates from validated pitch coordinates."""

from __future__ import annotations

from collections.abc import Sequence

from contracts.schemas import EventCandidate, EventStatus, GameState

from .common import ball_observation


def detect_goal_line_candidates(
    states: Sequence[GameState],
    *,
    pitch_size_m: tuple[float, float] = (105.0, 68.0),
    goal_width_m: float = 7.32,
) -> tuple[EventCandidate, ...]:
    """Return goal/corner candidates for observed inside-to-outside crossings."""
    length, width = pitch_size_m
    goal_min = (width - goal_width_m) / 2
    goal_max = (width + goal_width_m) / 2
    events: list[EventCandidate] = []
    for previous, current in zip(states, states[1:]):
        if not (previous.calibration.validated and current.calibration.validated):
            continue
        before = ball_observation(previous)
        after = ball_observation(current)
        if (
            before is None
            or after is None
            or before.pitch_position_m is None
            or after.pitch_position_m is None
        ):
            continue
        x1, y1 = before.pitch_position_m
        x2, y2 = after.pitch_position_m
        boundary = None
        if 0 <= x1 <= length and x2 < 0:
            boundary = 0.0
        elif 0 <= x1 <= length and x2 > length:
            boundary = length
        if boundary is None or x2 == x1:
            continue
        ratio = (boundary - x1) / (x2 - x1)
        crossing_y = y1 + ratio * (y2 - y1)
        confidence = min(before.confidence, after.confidence)
        if goal_min <= crossing_y <= goal_max:
            events.append(EventCandidate(
                "goal",
                current.timestamp_s,
                confidence,
                EventStatus.PROBABLE,
                ("observed ball crossed goal line within goal mouth", "candidate, not referee verdict"),
            ))
        elif 0 <= crossing_y <= width:
            events.append(EventCandidate(
                "corner",
                current.timestamp_s,
                confidence,
                EventStatus.INDETERMINATE,
                ("observed ball crossed goal line outside goal mouth", "last touch unknown"),
            ))
    return tuple(events)
