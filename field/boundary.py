"""Observed playing-surface boundary in source-frame pixels."""

from __future__ import annotations

from dataclasses import dataclass
from collections import deque
from math import hypot
from statistics import median
from typing import Any


@dataclass(frozen=True)
class PitchBoundary:
    polygon: tuple[tuple[float, float], ...]
    frame_width: int
    frame_height: int
    area_fraction: float

    def contains(
        self, point: tuple[float, float], *, tolerance_px: float = 8.0
    ) -> bool:
        try:
            import cv2
            import numpy as np
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Pitch boundary checks require OpenCV") from exc
        contour = np.asarray(self.polygon, dtype=np.float32).reshape((-1, 1, 2))
        distance = cv2.pointPolygonTest(contour, point, True)
        return distance >= -tolerance_px


class TemporalPitchBoundarySmoother:
    """Median-smooth compatible quadrilaterals and reject area outliers."""

    def __init__(self, *, window_size: int = 5, max_area_change: float = 0.25) -> None:
        if window_size < 1 or not 0 < max_area_change < 1:
            raise ValueError("boundary smoothing settings are invalid")
        self._history: deque[PitchBoundary] = deque(maxlen=window_size)
        self._max_area_change = max_area_change

    def update(self, candidate: PitchBoundary | None) -> PitchBoundary | None:
        if candidate is not None and len(candidate.polygon) == 4:
            if self._history:
                reference_area = median(item.area_fraction for item in self._history)
                relative_change = abs(candidate.area_fraction - reference_area) / reference_area
                if relative_change <= self._max_area_change:
                    self._history.append(candidate)
            else:
                self._history.append(candidate)
        if not self._history:
            return None
        latest = self._history[-1]
        polygon = tuple(
            (
                median(item.polygon[index][0] for item in self._history),
                median(item.polygon[index][1] for item in self._history),
            )
            for index in range(4)
        )
        return PitchBoundary(
            polygon=polygon,
            frame_width=latest.frame_width,
            frame_height=latest.frame_height,
            area_fraction=median(item.area_fraction for item in self._history),
        )


def detect_pitch_boundary(frame: Any) -> PitchBoundary | None:
    """Estimate the largest green playing surface; return unknown on failure."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Pitch boundary detection requires OpenCV") from exc
    if frame is None or not hasattr(frame, "shape") or len(frame.shape) < 2:
        raise ValueError("frame must be an image array")
    height, width = frame.shape[:2]
    line_boundary = _boundary_from_touchlines(frame, width, height)
    if line_boundary is not None:
        return line_boundary
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, np.array((25, 35, 25)), np.array((100, 255, 255)))
    kernel = np.ones((17, 17), dtype=np.uint8)
    region = cv2.morphologyEx(green, cv2.MORPH_CLOSE, kernel)
    region = cv2.morphologyEx(region, cv2.MORPH_OPEN, np.ones((7, 7), dtype=np.uint8))
    row_counts = np.count_nonzero(region, axis=1)
    qualifying = np.flatnonzero(row_counts >= width * 0.50)
    if len(qualifying) < max(10, height * 0.10):
        return None
    runs: list[list[int]] = []
    for row in qualifying.tolist():
        if not runs or row - runs[-1][-1] > 3:
            runs.append([row])
        else:
            runs[-1].append(row)
    run = max(runs, key=len)
    top, bottom = run[0], run[-1]
    if bottom - top < height * 0.10:
        return None

    top_left, top_right = _green_span(region, top, min(bottom, top + 10))
    bottom_left, bottom_right = _green_span(region, max(top, bottom - 10), bottom)
    points = (
        (float(top_left), float(top)),
        (float(top_right), float(top)),
        (float(bottom_right), float(bottom)),
        (float(bottom_left), float(bottom)),
    )
    contour = np.asarray(points, dtype=np.float32).reshape((-1, 1, 2))
    area = float(cv2.contourArea(contour))
    frame_area = float(width * height)
    if area < frame_area * 0.15:
        return None
    return PitchBoundary(points, width, height, area / frame_area)


def _boundary_from_touchlines(
    frame: Any, width: int, height: int
) -> PitchBoundary | None:
    import cv2
    import numpy as np

    from .line_detection import detect_pitch_geometry

    geometry = detect_pitch_geometry(frame)
    horizontal = []
    for segment in geometry.line_segments:
        dx = segment.end[0] - segment.start[0]
        dy = segment.end[1] - segment.start[1]
        length = hypot(dx, dy)
        if length < width * 0.08 or abs(dy) > max(3.0, abs(dx) * 0.12):
            continue
        midpoint_y = (segment.start[1] + segment.end[1]) / 2
        if height * 0.05 <= midpoint_y <= height * 0.99:
            horizontal.append(segment)
    if len(horizontal) < 2:
        return None
    top = min(horizontal, key=lambda line: (line.start[1] + line.end[1]) / 2)
    bottom = max(horizontal, key=lambda line: (line.start[1] + line.end[1]) / 2)
    top_y = (top.start[1] + top.end[1]) / 2
    bottom_y = (bottom.start[1] + bottom.end[1]) / 2
    if bottom_y - top_y < height * 0.25:
        return None
    points = (
        (0.0, _extrapolated_y(top, 0.0)),
        (float(width - 1), _extrapolated_y(top, float(width - 1))),
        (float(width - 1), _extrapolated_y(bottom, float(width - 1))),
        (0.0, _extrapolated_y(bottom, 0.0)),
    )
    points = tuple((x, max(0.0, min(float(height - 1), y))) for x, y in points)
    contour = np.asarray(points, dtype=np.float32).reshape((-1, 1, 2))
    area_fraction = float(cv2.contourArea(contour)) / float(width * height)
    return (
        PitchBoundary(points, width, height, area_fraction)
        if area_fraction >= 0.15
        else None
    )


def _extrapolated_y(segment: Any, x: float) -> float:
    dx = segment.end[0] - segment.start[0]
    if abs(dx) < 1e-9:
        return (segment.start[1] + segment.end[1]) / 2
    ratio = (x - segment.start[0]) / dx
    return segment.start[1] + ratio * (segment.end[1] - segment.start[1])


def _green_span(region: Any, start_row: int, end_row: int) -> tuple[int, int]:
    import numpy as np

    columns = np.flatnonzero(np.any(region[start_row : end_row + 1] > 0, axis=0))
    if len(columns) == 0:
        return (0, region.shape[1] - 1)
    return (
        int(np.quantile(columns, 0.01)),
        int(np.quantile(columns, 0.99)),
    )
