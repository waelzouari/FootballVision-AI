import pytest

from app.pipeline import (
    _apply_manual_referee_tracks,
    _reconcile_player_referee_tracks,
    _with_calibration,
)
from contracts.schemas import ObjectType, Team, TrackedObject
from field import ManualPitchCalibration


PIXELS = ((100.0, 50.0), (500.0, 50.0), (500.0, 250.0), (100.0, 250.0))
PITCH = ((0.0, 0.0), (105.0, 0.0), (105.0, 68.0), (0.0, 68.0))


def test_pipeline_projects_only_current_observed_box_points():
    calibration = ManualPitchCalibration.fit(
        PIXELS, PITCH, max_reprojection_error_m=0.01
    )
    player = TrackedObject(1, ObjectType.PLAYER, (290, 100, 310, 150), 0.9, 0.0)
    ball = TrackedObject(0, ObjectType.BALL, (295, 145, 305, 155), 0.8, 0.0)

    projected_player, projected_ball = _with_calibration((player, ball), calibration)

    assert projected_player.pixel_position == (300.0, 150.0)
    assert projected_player.pitch_position_m == pytest.approx((52.5, 34.0))
    assert projected_ball.pixel_position == (300.0, 150.0)
    assert projected_ball.pitch_position_m == pytest.approx((52.5, 34.0))


def test_pipeline_preserves_pixels_but_gates_metres_when_unvalidated():
    player = TrackedObject(1, ObjectType.PLAYER, (10, 20, 30, 60), 0.9, 0.0)

    (projected,) = _with_calibration((player,), ManualPitchCalibration())

    assert projected.pixel_position == (20.0, 60.0)
    assert projected.pitch_position_m is None


def test_reconciles_overlapping_player_and_referee_then_stabilizes_track():
    player = TrackedObject(
        12, ObjectType.PLAYER, (10.0, 10.0, 30.0, 60.0), 0.8, 1.0, team=Team.A
    )
    referee = TrackedObject(
        4, ObjectType.REFEREE, (10.2, 10.2, 30.2, 60.2), 0.7, 1.0
    )
    players, referees = _reconcile_player_referee_tracks((player,), (referee,))
    later_players, later_referees = _reconcile_player_referee_tracks(
        (player,), ()
    )

    assert players == ()
    assert referees == (referee,)
    assert later_players == (player,)
    assert later_referees == ()


def test_applies_explicit_manual_referee_track_override():
    player = TrackedObject(
        12, ObjectType.PLAYER, (10.0, 10.0, 30.0, 60.0), 0.8, 1.0, team=Team.A
    )

    players, referees = _apply_manual_referee_tracks(
        (player,), (), frozenset({12})
    )

    assert players == ()
    assert referees[0].track_id == 12
    assert referees[0].object_type is ObjectType.REFEREE
    assert referees[0].team is Team.UNKNOWN
