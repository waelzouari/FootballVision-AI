from math import inf

import pytest

from contracts.schemas import ObjectType, TrackedObject, CalibrationStatus
from field.calibration import ManualPitchCalibration


PIXELS = ((100.0, 50.0), (500.0, 50.0), (500.0, 250.0), (100.0, 250.0))
PITCH = ((0.0, 0.0), (105.0, 0.0), (105.0, 68.0), (0.0, 68.0))


def test_valid_manual_calibration_projects_to_pitch_metres():
    calibration = ManualPitchCalibration.fit(
        PIXELS, PITCH, max_reprojection_error_m=0.01
    )

    assert calibration.state.status is CalibrationStatus.VALIDATED
    assert calibration.state.reprojection_error == pytest.approx(0.0, abs=1e-9)
    assert calibration.project((300.0, 150.0)) == pytest.approx((52.5, 34.0))


def test_insufficient_or_nonfinite_correspondences_are_invalid():
    insufficient = ManualPitchCalibration.fit(
        PIXELS[:3], PITCH[:3], max_reprojection_error_m=1.0
    )
    nonfinite = ManualPitchCalibration.fit(
        (*PIXELS[:3], (inf, 250.0)), PITCH, max_reprojection_error_m=1.0
    )

    assert insufficient.state.status is CalibrationStatus.INVALID
    assert nonfinite.state.status is CalibrationStatus.INVALID
    assert insufficient.project((300.0, 150.0)) is None


def test_collinear_correspondences_reject_degenerate_homography():
    calibration = ManualPitchCalibration.fit(
        ((0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0)),
        PITCH,
        max_reprojection_error_m=1.0,
    )

    assert calibration.state.status is CalibrationStatus.INVALID
    assert calibration.state.reprojection_error is None
    assert calibration.project((1.0, 1.0)) is None


def test_high_reprojection_error_fails_validation_and_gates_projection():
    calibration = ManualPitchCalibration.fit(
        (*PIXELS, (300.0, 150.0)),
        (*PITCH, (80.0, 60.0)),
        max_reprojection_error_m=1.0,
    )

    assert calibration.state.status is CalibrationStatus.INVALID
    assert calibration.state.reprojection_error is not None
    assert calibration.state.reprojection_error > 1.0
    assert calibration.project((300.0, 150.0)) is None


def test_unvalidated_and_invalid_input_projection_return_none():
    assert ManualPitchCalibration().project((300.0, 150.0)) is None
    calibration = ManualPitchCalibration.fit(
        PIXELS, PITCH, max_reprojection_error_m=0.01
    )
    assert calibration.project((inf, 0.0)) is None
    with pytest.raises(ValueError):
        ManualPitchCalibration.fit(PIXELS, PITCH, max_reprojection_error_m=-1.0)


def test_observation_gets_metres_only_from_validated_calibration():
    observation = TrackedObject(1, ObjectType.PLAYER, (0, 0, 10, 20), 0.9, 0.0)
    unvalidated = ManualPitchCalibration().project_observation(observation, (300.0, 150.0))
    calibration = ManualPitchCalibration.fit(
        PIXELS, PITCH, max_reprojection_error_m=0.01
    )
    projected = calibration.project_observation(observation, (300.0, 150.0))

    assert unvalidated.pixel_position == (300.0, 150.0)
    assert unvalidated.pitch_position_m is None
    assert projected.pitch_position_m == pytest.approx((52.5, 34.0))
