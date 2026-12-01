import pytest

from contracts.schemas import CalibrationStatus, ObjectType, TrackedObject
from field.calibration import estimate_pitch_calibration


def test_valid_calibration_projects_pixel_to_pitch_metres():
    calibration = estimate_pitch_calibration(
        [(100, 50), (1100, 50), (1100, 650), (100, 650)],
        [(0, 0), (105, 0), (105, 68), (0, 68)],
    )

    assert calibration.state.status is CalibrationStatus.VALIDATED
    assert calibration.state.reprojection_error_m == pytest.approx(0.0, abs=1e-9)
    assert calibration.project((600, 350)) == pytest.approx((52.5, 34.0))


def test_insufficient_correspondences_are_invalid_and_do_not_project():
    calibration = estimate_pitch_calibration(
        [(0, 0), (1, 0), (1, 1)],
        [(0, 0), (105, 0), (105, 68)],
    )

    assert calibration.state.status is CalibrationStatus.INVALID
    assert calibration.project((0.5, 0.5)) is None


def test_degenerate_correspondences_are_invalid():
    calibration = estimate_pitch_calibration(
        [(0, 0), (1, 0), (2, 0), (3, 0)],
        [(0, 0), (10, 0), (20, 0), (30, 0)],
    )

    assert calibration.state.status is CalibrationStatus.INVALID
    assert calibration.project((1, 1)) is None


def test_high_reprojection_error_is_rejected():
    calibration = estimate_pitch_calibration(
        [(0, 0), (10, 0), (10, 10), (0, 10), (5, 5)],
        [(0, 0), (100, 0), (100, 60), (0, 60), (90, 55)],
        max_reprojection_error_m=0.1,
    )

    assert calibration.state.status is CalibrationStatus.INVALID
    assert calibration.state.reprojection_error_m is not None
    assert calibration.state.reprojection_error_m > 0.1
    assert calibration.project((5, 5)) is None


def test_object_metres_require_valid_calibration_and_observed_pixel_anchor():
    observation = TrackedObject(
        track_id=4,
        object_type=ObjectType.PLAYER,
        xyxy=(0, 0, 10, 10),
        confidence=0.9,
        timestamp_s=0.0,
        pixel_position=(5, 10),
    )
    invalid = estimate_pitch_calibration([], [])
    valid = estimate_pitch_calibration(
        [(0, 0), (10, 0), (10, 10), (0, 10)],
        [(0, 0), (100, 0), (100, 60), (0, 60)],
    )

    assert invalid.project_object(observation).pitch_position_m is None
    assert valid.project_object(observation).pitch_position_m == pytest.approx((50, 60))
    assert valid.project_object(
        TrackedObject(
            track_id=5,
            object_type=ObjectType.PLAYER,
            xyxy=(0, 0, 10, 10),
            confidence=0.9,
            timestamp_s=0.0,
        )
    ).pitch_position_m is None
