import pytest

from contracts.schemas import (
    BallState,
    BallVisibility,
    CalibrationState,
    CalibrationStatus,
    EventStatus,
    GameState,
    ObjectType,
    TrackedObject,
)
from events import PitchEventConfig, corner_candidate, goal_candidate


VALID = CalibrationState(CalibrationStatus.VALIDATED, 0.2)


def _state(time: float, position: tuple[float, float] | None, *, valid: bool = True) -> GameState:
    objects = ()
    if position is not None:
        objects = (
            TrackedObject(
                0, ObjectType.BALL, (0, 0, 2, 2), 0.8, time,
                pitch_position_m=position,
            ),
        )
    return GameState(
        time,
        objects,
        BallState(BallVisibility.VISIBLE if position else BallVisibility.LOST),
        VALID if valid else CalibrationState(),
    )


@pytest.mark.parametrize(
    ("before", "after", "side"),
    [((1.0, 34.0), (-0.3, 34.0), "left"), ((104.0, 34.0), (105.3, 34.0), "right")],
)
def test_probable_goal_candidate_is_direction_symmetric(before, after, side):
    event = goal_candidate(_state(1.0, before), _state(1.1, after))

    assert event is not None
    assert event.status is EventStatus.PROBABLE
    assert f"crossed_{side}_goal_line" in event.evidence
    assert "candidate_only_not_referee_verdict" in event.evidence


@pytest.mark.parametrize(
    ("before", "after", "side"),
    [((1.0, 1.0), (-0.3, 1.0), "left"), ((104.0, 67.0), (105.3, 67.0), "right")],
)
def test_probable_corner_candidate_is_direction_symmetric(before, after, side):
    event = corner_candidate(_state(1.0, before), _state(1.1, after))

    assert event is not None
    assert event.status is EventStatus.PROBABLE
    assert f"crossed_{side}_goal_line" in event.evidence
    assert "last_touch_unknown" in event.evidence


def test_missing_calibration_or_ball_is_indeterminate():
    no_calibration = goal_candidate(_state(1.0, (1, 34), valid=False), _state(1.1, (-1, 34)))
    no_ball = corner_candidate(_state(1.0, None), _state(1.1, (-1, 1)))

    assert no_calibration is not None and no_calibration.status is EventStatus.INDETERMINATE
    assert "calibration_not_validated" in no_calibration.evidence
    assert no_ball is not None and no_ball.status is EventStatus.INDETERMINATE
    assert "previous_ball_position_missing" in no_ball.evidence


def test_non_crossing_or_wrong_goal_line_region_is_not_an_event():
    assert goal_candidate(_state(1.0, (1, 10)), _state(1.1, (-1, 10))) is None
    assert corner_candidate(_state(1.0, (1, 20)), _state(1.1, (-1, 20))) is None
    assert goal_candidate(_state(1.0, (50, 34)), _state(1.1, (51, 34))) is None


def test_non_increasing_time_is_indeterminate():
    event = goal_candidate(_state(1.0, (1, 34)), _state(1.0, (-1, 34)))
    assert event is not None and event.status is EventStatus.INDETERMINATE
    assert event.evidence == ("timestamps_not_increasing",)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pitch_length_m": 0},
        {"goal_width_m": 70},
        {"corner_radius_m": -1},
        {"boundary_tolerance_m": -0.1},
    ],
)
def test_invalid_pitch_event_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        PitchEventConfig(**kwargs)
