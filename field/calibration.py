"""Manual pixel-to-pitch calibration with fail-closed projection."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from math import isfinite, sqrt
from typing import Any, TypeAlias

from contracts.schemas import CalibrationState, CalibrationStatus, TrackedObject

Point2D: TypeAlias = tuple[float, float]


@dataclass(frozen=True)
class ManualPitchCalibration:
    """A homography that projects points only after explicit validation."""

    state: CalibrationState = field(default_factory=CalibrationState)
    _homography: Any | None = field(default=None, repr=False, compare=False)

    @classmethod
    def fit(
        cls,
        pixel_points: Sequence[Point2D],
        pitch_points_m: Sequence[Point2D],
        *,
        max_reprojection_error_m: float,
    ) -> "ManualPitchCalibration":
        """Fit and validate a homography from corresponding manual points.

        Invalid point sets return an explicitly invalid calibration instead of
        exposing a matrix that downstream code could accidentally project with.
        """
        if not isfinite(max_reprojection_error_m) or max_reprojection_error_m < 0:
            raise ValueError("max_reprojection_error_m must be finite and non-negative")
        if len(pixel_points) != len(pitch_points_m) or len(pixel_points) < 4:
            return cls._invalid()

        try:
            import cv2
            import numpy as np
        except ImportError as error:  # pragma: no cover - runtime dependency
            raise RuntimeError("OpenCV and NumPy are required for pitch calibration") from error

        try:
            source = np.asarray(pixel_points, dtype=np.float64)
            target = np.asarray(pitch_points_m, dtype=np.float64)
        except (TypeError, ValueError):
            return cls._invalid()
        if source.shape != (len(pixel_points), 2) or target.shape != source.shape:
            return cls._invalid()
        if not np.isfinite(source).all() or not np.isfinite(target).all():
            return cls._invalid()
        if np.linalg.matrix_rank(source - source.mean(axis=0)) < 2:
            return cls._invalid()
        if np.linalg.matrix_rank(target - target.mean(axis=0)) < 2:
            return cls._invalid()

        homography, _ = cv2.findHomography(source, target, method=0)
        if homography is None or homography.shape != (3, 3):
            return cls._invalid()
        if not np.isfinite(homography).all() or abs(float(np.linalg.det(homography))) < 1e-12:
            return cls._invalid()

        projected = cv2.perspectiveTransform(source.reshape(1, -1, 2), homography)[0]
        if not np.isfinite(projected).all():
            return cls._invalid()
        residuals = np.linalg.norm(projected - target, axis=1)
        reprojection_error = sqrt(float(np.mean(np.square(residuals))))
        if not isfinite(reprojection_error):
            return cls._invalid()

        status = (
            CalibrationStatus.VALIDATED
            if reprojection_error <= max_reprojection_error_m
            else CalibrationStatus.INVALID
        )
        return cls(
            state=CalibrationState(status=status, reprojection_error=reprojection_error),
            _homography=homography if status is CalibrationStatus.VALIDATED else None,
        )

    def project(self, pixel_point: Point2D) -> Point2D | None:
        """Project one observed pixel point, or return ``None`` unless validated."""
        if not self.state.validated or self._homography is None:
            return None
        try:
            x, y = (float(value) for value in pixel_point)
        except (TypeError, ValueError):
            return None
        if not isfinite(x) or not isfinite(y):
            return None

        import cv2
        import numpy as np

        projected = cv2.perspectiveTransform(
            np.asarray([[[x, y]]], dtype=np.float64), self._homography
        )[0, 0]
        result = (float(projected[0]), float(projected[1]))
        return result if all(isfinite(value) for value in result) else None

    def project_observation(
        self, observation: TrackedObject, pixel_point: Point2D
    ) -> TrackedObject:
        """Attach an observed pixel point and a gated pitch projection."""
        try:
            point = tuple(float(value) for value in pixel_point)
        except (TypeError, ValueError):
            return replace(observation, pixel_position=None, pitch_position_m=None)
        if len(point) != 2 or not all(isfinite(value) for value in point):
            return replace(observation, pixel_position=None, pitch_position_m=None)
        return replace(
            observation,
            pixel_position=(point[0], point[1]),
            pitch_position_m=self.project((point[0], point[1])),
        )

    @classmethod
    def _invalid(cls) -> "ManualPitchCalibration":
        return cls(state=CalibrationState(status=CalibrationStatus.INVALID))
