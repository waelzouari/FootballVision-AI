from contracts.schemas import (
    BallState,
    BallVisibility,
    CalibrationState,
    CalibrationStatus,
    GameState,
)


def test_missing_ball_is_explicit():
    state = GameState(timestamp_s=0.0, objects=(), ball=BallState(BallVisibility.LOST))
    assert state.ball.observed_position is None
    assert not state.calibration.validated
    assert state.calibration.status is CalibrationStatus.UNVALIDATED


def test_calibration_is_validated_only_for_explicit_validated_status():
    assert CalibrationState(CalibrationStatus.VALIDATED, 0.25).validated
    assert not CalibrationState(CalibrationStatus.INVALID, 3.0).validated
