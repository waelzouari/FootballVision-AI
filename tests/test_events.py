from __future__ import annotations

import pytest

from contracts.schemas import (
    BallState,
    BallVisibility,
    CalibrationState,
    CalibrationStatus,
    EventStatus,
    GameState,
    ObjectType,
    Team,
    TrackedObject,
)
from events.ball_actions import detect_ball_action_candidates
from events.discipline import CardVisualObservation, card_candidate, detect_contact_candidates
from events.goal_line import detect_goal_line_candidates
from events.offside import detect_offside_candidates


VALID = CalibrationState(status=CalibrationStatus.VALIDATED)


def _object(
    track_id: int,
    object_type: ObjectType,
    position: tuple[float, float],
    *,
    team: Team = Team.UNKNOWN,
    timestamp: float = 0.0,
) -> TrackedObject:
    return TrackedObject(
        track_id=track_id,
        object_type=object_type,
        xyxy=(0, 0, 1, 1),
        confidence=0.9,
        timestamp_s=timestamp,
        team=team,
        pitch_position_m=position,
    )


def _state(
    timestamp: float,
    ball_position: tuple[float, float] | None,
    players: tuple[TrackedObject, ...] = (),
    *,
    visibility: BallVisibility = BallVisibility.VISIBLE,
) -> GameState:
    ball = (
        (_object(0, ObjectType.BALL, ball_position, timestamp=timestamp),)
        if ball_position is not None
        else ()
    )
    return GameState(
        timestamp_s=timestamp,
        objects=players + ball,
        ball=BallState(visibility),
        calibration=VALID,
    )


def test_goal_and_corner_candidates_use_observed_goal_line_crossing():
    goal = detect_goal_line_candidates([_state(0, (100, 34)), _state(1, (106, 34))])
    corner = detect_goal_line_candidates([_state(0, (100, 5)), _state(1, (106, 5))])

    assert goal[0].event_type == "goal"
    assert goal[0].status is EventStatus.PROBABLE
    assert corner[0].event_type == "corner"
    assert corner[0].status is EventStatus.INDETERMINATE


def test_pass_high_pass_and_cross_candidates_require_team_transition():
    passer = _object(1, ObjectType.PLAYER, (80, 5), team=Team.A)
    receiver = _object(2, ObjectType.PLAYER, (95, 30), team=Team.A, timestamp=2)
    start = _state(0, (80, 5), (passer, receiver))
    hidden = _state(1, None, (passer, receiver), visibility=BallVisibility.LOST)
    end = _state(2, (95, 30), (passer, receiver))

    candidates = detect_ball_action_candidates(
        [start, hidden, end], attack_directions={Team.A: 1}
    )

    assert {candidate.event_type for candidate in candidates} == {"pass", "high_pass", "cross"}
    assert next(item for item in candidates if item.event_type == "high_pass").status is EventStatus.INDETERMINATE


def test_offside_geometry_is_always_indeterminate():
    passer = _object(1, ObjectType.PLAYER, (60, 30), team=Team.A)
    receiver = _object(2, ObjectType.PLAYER, (90, 30), team=Team.A)
    defenders = (
        _object(3, ObjectType.PLAYER, (80, 20), team=Team.B),
        _object(4, ObjectType.PLAYER, (85, 40), team=Team.B),
    )
    start = _state(0, (60, 30), (passer, receiver) + defenders)
    end = _state(1, (90, 30), (passer, receiver) + defenders)

    candidates = detect_offside_candidates(
        [start, end], attack_directions={Team.A: 1}
    )

    assert candidates[0].event_type == "offside"
    assert candidates[0].status is EventStatus.INDETERMINATE


def test_contact_candidate_and_explicit_card_observation_remain_indeterminate():
    before = _state(0, None, (
        _object(1, ObjectType.PLAYER, (10, 10), team=Team.A),
        _object(2, ObjectType.PLAYER, (14, 10), team=Team.B),
    ))
    contact = _state(1, None, (
        _object(1, ObjectType.PLAYER, (11, 10), team=Team.A),
        _object(2, ObjectType.PLAYER, (12, 10), team=Team.B),
    ))

    foul = detect_contact_candidates([before, contact])[0]
    card = card_candidate(CardVisualObservation(1.0, "yellow", 0.8))

    assert foul.event_type == "foul"
    assert foul.status is EventStatus.INDETERMINATE
    assert card.event_type == "yellow_card"
    assert card.status is EventStatus.INDETERMINATE


def test_card_observation_rejects_unknown_colour():
    with pytest.raises(ValueError, match="yellow or red"):
        card_candidate(CardVisualObservation(1.0, "blue", 0.8))
