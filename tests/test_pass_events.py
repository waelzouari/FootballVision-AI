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
from events import PassEventConfig, cross_candidate, high_pass_candidate, pass_candidate


VALID = CalibrationState(CalibrationStatus.VALIDATED, 0.2)


def _state(time, ball, player_id, player, team=Team.A, *, valid=True):
    objects = []
    if ball is not None:
        objects.append(TrackedObject(0, ObjectType.BALL, (0, 0, 1, 1), 0.9, time, pitch_position_m=ball))
    if player is not None:
        objects.append(TrackedObject(player_id, ObjectType.PLAYER, (0, 0, 1, 2), 0.8, time, team, pitch_position_m=player))
    return GameState(time, tuple(objects), BallState(BallVisibility.VISIBLE), VALID if valid else CalibrationState())


def test_probable_pass_requires_same_team_different_observed_possessors():
    event = pass_candidate(
        _state(1.0, (30, 30), 1, (30.5, 30), Team.A),
        _state(1.5, (45, 32), 2, (45.5, 32), Team.A),
    )
    assert event is not None and event.status is EventStatus.PROBABLE
    assert event.event_type == "pass_candidate"


def test_probable_cross_requires_wide_origin_and_penalty_destination():
    event = cross_candidate(
        _state(1.0, (80, 4), 1, (80, 5), Team.B),
        _state(1.5, (96, 30), 2, (96, 31), Team.B),
    )
    assert event is not None and event.status is EventStatus.PROBABLE
    assert "origin_in_wide_channel" in event.evidence
    assert "destination_in_penalty_area" in event.evidence


def test_high_pass_is_indeterminate_without_height_evidence():
    event = high_pass_candidate(
        _state(1.0, (30, 30), 1, (30, 30), Team.A),
        _state(1.5, (45, 30), 2, (45, 30), Team.A),
    )
    assert event.status is EventStatus.INDETERMINATE
    assert "height_evidence_unavailable_in_contract" in event.evidence


@pytest.mark.parametrize(
    ("before", "after", "evidence"),
    [
        (_state(1.0, (30, 30), 1, (30, 30), valid=False), _state(1.5, (40, 30), 2, (40, 30)), "calibration_not_validated"),
        (_state(1.0, None, 1, (30, 30)), _state(1.5, (40, 30), 2, (40, 30)), "previous_ball_position_missing"),
        (_state(1.0, (30, 30), 1, (30, 30), Team.UNKNOWN), _state(1.5, (40, 30), 2, (40, 30), Team.UNKNOWN), "possessor_team_unknown"),
    ],
)
def test_missing_required_evidence_is_indeterminate(before, after, evidence):
    event = pass_candidate(before, after)
    assert event is not None and event.status is EventStatus.INDETERMINATE
    assert evidence in event.evidence


def test_short_motion_same_player_or_opponent_change_is_not_a_pass():
    assert pass_candidate(_state(1, (30, 30), 1, (30, 30)), _state(2, (32, 30), 2, (32, 30))) is None
    assert pass_candidate(_state(1, (30, 30), 1, (30, 30), Team.A), _state(2, (40, 30), 1, (40, 30), Team.A)) is None
    assert pass_candidate(_state(1, (30, 30), 1, (30, 30), Team.A), _state(2, (40, 30), 2, (40, 30), Team.B)) is None


def test_ordinary_pass_outside_cross_geometry_is_not_a_cross():
    assert cross_candidate(
        _state(1, (30, 30), 1, (30, 30)),
        _state(2, (45, 30), 2, (45, 30)),
    ) is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"possession_radius_m": 0},
        {"minimum_ball_displacement_m": 0},
        {"wide_channel_width_m": 40},
        {"penalty_area_depth_m": 60},
        {"penalty_area_width_m": 70},
    ],
)
def test_invalid_pass_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        PassEventConfig(**kwargs)
