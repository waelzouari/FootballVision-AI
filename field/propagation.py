"""Conservative adjacent-frame propagation of manual pitch anchors."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Any

from .calibration import ManualPitchCalibration, Point2D


@dataclass(frozen=True)
class CalibrationPropagationResult:
    calibration: ManualPitchCalibration
    pixel_anchors: tuple[Point2D, ...]
    pitch_anchors_m: tuple[Point2D, ...]
    tracked_count: int
    total_count: int
    mean_forward_backward_error_px: float | None


def propagate_calibration(
    previous_gray: Any,
    current_gray: Any,
    previous_pixel_anchors: Sequence[Point2D],
    pitch_anchors_m: Sequence[Point2D],
    *,
    max_reprojection_error_m: float,
    max_forward_backward_error_px: float,
) -> CalibrationPropagationResult:
    """Track anchors one frame forward and fit a new, independently gated calibration."""
    if not isfinite(max_forward_backward_error_px) or max_forward_backward_error_px < 0:
        raise ValueError("max_forward_backward_error_px must be finite and non-negative")
    if not isfinite(max_reprojection_error_m) or max_reprojection_error_m < 0:
        raise ValueError("max_reprojection_error_m must be finite and non-negative")

    total = len(previous_pixel_anchors)
    invalid = _invalid_result(total, max_reprojection_error_m)
    try:
        import cv2
        import numpy as np

        previous = np.asarray(previous_gray)
        current = np.asarray(current_gray)
        pixels = np.asarray(previous_pixel_anchors, dtype=np.float64)
        pitch = np.asarray(pitch_anchors_m, dtype=np.float64)
    except (ImportError, TypeError, ValueError):
        return invalid

    if previous.ndim != 2 or current.ndim != 2 or previous.shape != current.shape:
        return invalid
    if previous.size == 0 or not np.isfinite(previous).all() or not np.isfinite(current).all():
        return invalid
    if pixels.shape != (total, 2) or pitch.shape != (total, 2) or total < 4:
        return invalid
    if not np.isfinite(pixels).all() or not np.isfinite(pitch).all():
        return invalid
    if np.linalg.matrix_rank(pixels - pixels.mean(axis=0)) < 2:
        return invalid
    if np.linalg.matrix_rank(pitch - pitch.mean(axis=0)) < 2:
        return invalid

    previous_u8 = np.clip(previous, 0, 255).astype(np.uint8, copy=False)
    current_u8 = np.clip(current, 0, 255).astype(np.uint8, copy=False)
    source = pixels.astype(np.float32).reshape(-1, 1, 2)
    forward, forward_status, _ = cv2.calcOpticalFlowPyrLK(
        previous_u8, current_u8, source, None
    )
    if forward is None or forward_status is None:
        return invalid
    backward, backward_status, _ = cv2.calcOpticalFlowPyrLK(
        current_u8, previous_u8, forward, None
    )
    if backward is None or backward_status is None:
        return invalid

    height, width = current_u8.shape
    retained_pixels: list[Point2D] = []
    retained_pitch: list[Point2D] = []
    retained_errors: list[float] = []
    for index in range(total):
        if not bool(forward_status[index, 0]) or not bool(backward_status[index, 0]):
            continue
        current_point = forward[index, 0]
        backward_point = backward[index, 0]
        if not np.isfinite(current_point).all() or not np.isfinite(backward_point).all():
            continue
        error = float(np.linalg.norm(backward_point - source[index, 0]))
        x, y = float(current_point[0]), float(current_point[1])
        if error > max_forward_backward_error_px or not (0 <= x < width and 0 <= y < height):
            continue
        retained_pixels.append((x, y))
        retained_pitch.append((float(pitch[index, 0]), float(pitch[index, 1])))
        retained_errors.append(error)

    calibration = ManualPitchCalibration.fit(
        retained_pixels,
        retained_pitch,
        max_reprojection_error_m=max_reprojection_error_m,
    )
    mean_error = float(np.mean(retained_errors)) if retained_errors else None
    return CalibrationPropagationResult(
        calibration=calibration,
        pixel_anchors=tuple(retained_pixels),
        pitch_anchors_m=tuple(retained_pitch),
        tracked_count=len(retained_pixels),
        total_count=total,
        mean_forward_backward_error_px=mean_error,
    )


def _invalid_result(total: int, threshold: float) -> CalibrationPropagationResult:
    calibration = ManualPitchCalibration.fit((), (), max_reprojection_error_m=threshold)
    return CalibrationPropagationResult(calibration, (), (), 0, total, None)
