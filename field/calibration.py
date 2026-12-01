"""Manual point-correspondence pitch calibration.

This module deliberately does not infer pitch markings.  A caller must supply
pixel observations and their known pitch coordinates in metres.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite, sqrt
from typing import Optional, Sequence

from contracts.schemas import CalibrationState, CalibrationStatus, TrackedObject

Point = tuple[float, float]
Matrix3x3 = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]


@dataclass(frozen=True)
class PitchCalibration:
    """A calibration result whose projection is gated by validation state."""

    state: CalibrationState
    _homography: Optional[Matrix3x3] = None

    def project(self, pixel_position: Point) -> Optional[Point]:
        """Project a pixel point to pitch metres, or ``None`` when unsafe."""
        if not self.state.validated or self._homography is None:
            return None
        x, y = pixel_position
        if not (isfinite(x) and isfinite(y)):
            return None
        h = self._homography
        denominator = h[2][0] * x + h[2][1] * y + h[2][2]
        if not isfinite(denominator) or abs(denominator) < 1e-12:
            return None
        pitch_x = (h[0][0] * x + h[0][1] * y + h[0][2]) / denominator
        pitch_y = (h[1][0] * x + h[1][1] * y + h[1][2]) / denominator
        if not (isfinite(pitch_x) and isfinite(pitch_y)):
            return None
        return (pitch_x, pitch_y)

    def project_object(self, tracked_object: TrackedObject) -> TrackedObject:
        """Return an observation with metres only for an observed pixel anchor."""
        pitch_position = (
            self.project(tracked_object.pixel_position)
            if tracked_object.pixel_position is not None
            else None
        )
        return replace(tracked_object, pitch_position_m=pitch_position)


def estimate_pitch_calibration(
    pixel_points: Sequence[Point],
    pitch_points_m: Sequence[Point],
    *,
    max_reprojection_error_m: float = 1.0,
) -> PitchCalibration:
    """Estimate and validate a homography from manually supplied points."""
    error = _validate_inputs(pixel_points, pitch_points_m, max_reprojection_error_m)
    if error is not None:
        return _invalid(error)

    try:
        import cv2
        import numpy as np
    except ImportError as exc:  # pragma: no cover - depends on installation
        raise RuntimeError(
            "Pitch calibration requires OpenCV; install footballvision[video]."
        ) from exc

    source = np.asarray(pixel_points, dtype=np.float64)
    destination = np.asarray(pitch_points_m, dtype=np.float64)
    homography, _ = cv2.findHomography(source, destination, method=0)
    if homography is None or not np.isfinite(homography).all():
        return _invalid("correspondences are degenerate")

    matrix: Matrix3x3 = tuple(
        tuple(float(value) for value in row) for row in homography
    )  # type: ignore[assignment]
    provisional = PitchCalibration(CalibrationState(), matrix)
    projected = [provisional.project(point) for point in pixel_points]
    # Projection is intentionally enabled only locally for validation.
    if any(point is None for point in projected):
        projected = [_project_unchecked(matrix, point) for point in pixel_points]
    if any(point is None for point in projected):
        return _invalid("homography cannot project all calibration points")

    squared_errors = [
        (projected_point[0] - expected[0]) ** 2
        + (projected_point[1] - expected[1]) ** 2
        for projected_point, expected in zip(projected, pitch_points_m)
        if projected_point is not None
    ]
    rms_error = sqrt(sum(squared_errors) / len(squared_errors))
    if rms_error > max_reprojection_error_m:
        return PitchCalibration(
            CalibrationState(
                status=CalibrationStatus.INVALID,
                reprojection_error_m=rms_error,
                reason="reprojection error exceeds threshold",
            )
        )
    return PitchCalibration(
        CalibrationState(
            status=CalibrationStatus.VALIDATED,
            reprojection_error_m=rms_error,
        ),
        matrix,
    )


def _project_unchecked(matrix: Matrix3x3, point: Point) -> Optional[Point]:
    calibration = PitchCalibration(
        CalibrationState(status=CalibrationStatus.VALIDATED), matrix
    )
    return calibration.project(point)


def _validate_inputs(
    pixel_points: Sequence[Point],
    pitch_points_m: Sequence[Point],
    max_error: float,
) -> Optional[str]:
    if len(pixel_points) != len(pitch_points_m):
        return "pixel and pitch point counts differ"
    if len(pixel_points) < 4:
        return "at least four correspondences are required"
    if not isfinite(max_error) or max_error <= 0:
        return "maximum reprojection error must be finite and positive"
    if any(not (isfinite(x) and isfinite(y)) for x, y in (*pixel_points, *pitch_points_m)):
        return "correspondences must contain only finite coordinates"
    return None


def _invalid(reason: str) -> PitchCalibration:
    return PitchCalibration(
        CalibrationState(status=CalibrationStatus.INVALID, reason=reason)
    )
