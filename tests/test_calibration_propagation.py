import cv2
import numpy as np
import pytest

from contracts.schemas import CalibrationStatus
from field.propagation import propagate_calibration


PIXELS = ((25.0, 25.0), (95.0, 25.0), (95.0, 75.0), (25.0, 75.0))
PITCH = ((0.0, 0.0), (105.0, 0.0), (105.0, 68.0), (0.0, 68.0))


def _textured_frame() -> np.ndarray:
    frame = np.zeros((110, 130), dtype=np.uint8)
    for index, (x, y) in enumerate(PIXELS):
        center = (int(x), int(y))
        cv2.circle(frame, center, 6, 180 + index * 15, -1)
        cv2.line(frame, (center[0] - 8, center[1]), (center[0] + 8, center[1]), 255, 1)
        cv2.line(frame, (center[0], center[1] - 8), (center[0], center[1] + 8), 255, 1)
    return frame


def test_translation_tracks_anchors_and_builds_new_valid_calibration():
    previous = _textured_frame()
    transform = np.float32([[1, 0, 4], [0, 1, 3]])
    current = cv2.warpAffine(previous, transform, (previous.shape[1], previous.shape[0]))

    result = propagate_calibration(
        previous,
        current,
        PIXELS,
        PITCH,
        max_reprojection_error_m=0.05,
        max_forward_backward_error_px=0.2,
    )

    assert result.calibration.state.status is CalibrationStatus.VALIDATED
    assert result.tracked_count == result.total_count == 4
    np.testing.assert_allclose(
        result.pixel_anchors, tuple((x + 4, y + 3) for x, y in PIXELS), atol=0.05
    )
    assert result.pitch_anchors_m == PITCH
    assert result.mean_forward_backward_error_px is not None
    assert result.mean_forward_backward_error_px < 0.2
    assert result.calibration.project((64.0, 53.0)) == pytest.approx((52.5, 34.0), abs=0.1)


def test_failed_tracking_returns_new_invalid_calibration_without_anchors():
    previous = _textured_frame()
    current = np.zeros_like(previous)

    result = propagate_calibration(
        previous,
        current,
        PIXELS,
        PITCH,
        max_reprojection_error_m=0.05,
        max_forward_backward_error_px=0.01,
    )

    assert result.calibration.state.status is CalibrationStatus.INVALID
    assert result.calibration.project((60.0, 50.0)) is None
    assert result.tracked_count < 4
    assert result.total_count == 4


def test_insufficient_or_collinear_anchors_fail_closed():
    frame = _textured_frame()
    insufficient = propagate_calibration(
        frame,
        frame,
        PIXELS[:3],
        PITCH[:3],
        max_reprojection_error_m=0.1,
        max_forward_backward_error_px=0.2,
    )
    collinear = propagate_calibration(
        frame,
        frame,
        ((20.0, 20.0), (40.0, 40.0), (60.0, 60.0), (80.0, 80.0)),
        PITCH,
        max_reprojection_error_m=0.1,
        max_forward_backward_error_px=0.2,
    )

    assert insufficient.calibration.state.status is CalibrationStatus.INVALID
    assert insufficient.tracked_count == 0
    assert collinear.calibration.state.status is CalibrationStatus.INVALID
    assert collinear.tracked_count == 0


def test_out_of_bounds_tracks_are_discarded():
    previous = _textured_frame()
    transform = np.float32([[1, 0, 80], [0, 1, 0]])
    current = cv2.warpAffine(previous, transform, (previous.shape[1], previous.shape[0]))

    result = propagate_calibration(
        previous,
        current,
        PIXELS,
        PITCH,
        max_reprojection_error_m=0.1,
        max_forward_backward_error_px=1.0,
    )

    assert result.tracked_count < 4
    assert result.calibration.state.status is CalibrationStatus.INVALID
