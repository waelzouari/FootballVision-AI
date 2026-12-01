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
from events import IncidentConfig, OffsideConfig, card_candidate, contact_risk_candidate, offside_position_candidate


VALID = CalibrationState(CalibrationStatus.VALIDATED, 0.1)


def _obj(track_id, kind, point, team=Team.UNKNOWN, confidence=0.9):
    return TrackedObject(track_id, kind, (0, 0, 1, 2), confidence, 0.0, team, pitch_position_m=point)


def _state(time, objects, valid=True):
    return GameState(time, tuple(objects), BallState(BallVisibility.VISIBLE), VALID if valid else CalibrationState())


@pytest.mark.parametrize(
    ("direction", "ball_before", "receiver_before", "receiver_after", "defenders"),
    [
        ("right", (60, 34), (90, 30), (96, 30), [(80, 20), (85, 40), (100, 34)]),
        ("left", (45, 34), (15, 30), (9, 30), [(5, 20), (20, 40), (25, 34)]),
    ],
)
def test_probable_offside_position_candidate_is_direction_symmetric(
    direction, ball_before, receiver_before, receiver_after, defenders
):
    previous = _state(1.0, [
        _obj(0, ObjectType.BALL, ball_before),
        _obj(1, ObjectType.PLAYER, ball_before, Team.A),
        _obj(2, ObjectType.PLAYER, receiver_before, Team.A),
        *[_obj(10 + i, ObjectType.PLAYER, point, Team.B) for i, point in enumerate(defenders)],
    ])
    current = _state(1.5, [
        _obj(0, ObjectType.BALL, receiver_after),
        _obj(2, ObjectType.PLAYER, receiver_after, Team.A),
    ])
    event = offside_position_candidate(previous, current, attacking_team=Team.A, attack_direction=direction)
    assert event is not None and event.status is EventStatus.PROBABLE
    assert "player_involvement_unverified" in event.evidence
    assert "referee_decision_unverified" in event.evidence


def test_missing_defenders_or_calibration_is_indeterminate():
    previous = _state(1, [_obj(0, ObjectType.BALL, (60, 34)), _obj(1, ObjectType.PLAYER, (60, 34), Team.A), _obj(2, ObjectType.PLAYER, (90, 30), Team.A)])
    current = _state(2, [_obj(0, ObjectType.BALL, (96, 30)), _obj(2, ObjectType.PLAYER, (96, 30), Team.A)])
    event = offside_position_candidate(previous, current, attacking_team=Team.A, attack_direction="right")
    assert event is not None and event.status is EventStatus.INDETERMINATE
    assert "fewer_than_two_observed_defenders" in event.evidence
    invalid = offside_position_candidate(_state(1, previous.objects, False), current, attacking_team=Team.A, attack_direction="right")
    assert invalid is not None and invalid.status is EventStatus.INDETERMINATE


def test_onside_receiver_is_not_a_candidate():
    previous = _state(1, [_obj(0, ObjectType.BALL, (60, 34)), _obj(1, ObjectType.PLAYER, (60, 34), Team.A), _obj(2, ObjectType.PLAYER, (70, 30), Team.A), _obj(3, ObjectType.PLAYER, (80, 20), Team.B), _obj(4, ObjectType.PLAYER, (85, 40), Team.B)])
    current = _state(2, [_obj(0, ObjectType.BALL, (75, 30)), _obj(2, ObjectType.PLAYER, (75, 30), Team.A)])
    assert offside_position_candidate(previous, current, attacking_team=Team.A, attack_direction="right") is None


def test_contact_risk_and_card_remain_indeterminate():
    state = _state(1, [_obj(1, ObjectType.PLAYER, (10, 10), Team.A), _obj(2, ObjectType.PLAYER, (10.5, 10), Team.B)])
    risk = contact_risk_candidate(state)
    card = card_candidate(state)
    assert risk is not None and risk.status is EventStatus.INDETERMINATE
    assert "foul_not_determined" in risk.evidence
    assert card.status is EventStatus.INDETERMINATE
    assert "referee_gesture_unobserved" in card.evidence


def test_no_close_opponents_is_no_contact_candidate():
    state = _state(1, [_obj(1, ObjectType.PLAYER, (10, 10), Team.A), _obj(2, ObjectType.PLAYER, (20, 20), Team.B)])
    assert contact_risk_candidate(state) is None


def test_invalid_prototype_config_is_rejected():
    with pytest.raises(ValueError):
        OffsideConfig(receiver_radius_m=0)
    with pytest.raises(ValueError):
        IncidentConfig(proximity_threshold_m=0)
    with pytest.raises(ValueError):
        offside_position_candidate(_state(1, []), _state(2, []), attacking_team=Team.UNKNOWN, attack_direction="right")
