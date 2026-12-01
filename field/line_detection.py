"""Conservative image-space pitch line and intersection candidates."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from typing import Any


@dataclass(frozen=True)
class LineDetectionSettings:
    min_line_length_px: int = 60
    max_line_gap_px: int = 20
    hough_threshold: int = 40
    intersection_tolerance_px: float = 15.0
    deduplication_radius_px: float = 12.0


@dataclass(frozen=True)
class LineSegment:
    start: tuple[float, float]
    end: tuple[float, float]


@dataclass(frozen=True)
class PitchGeometryCandidates:
    frame_width: int
    frame_height: int
    line_segments: tuple[LineSegment, ...]
    intersections: tuple[tuple[float, float], ...]
    status: str = "candidate_only"


def detect_pitch_geometry(
    frame: Any,
    settings: LineDetectionSettings = LineDetectionSettings(),
) -> PitchGeometryCandidates:
    """Detect unlabelled white-line geometry; never infer pitch coordinates."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "Pitch line detection requires OpenCV; install footballvision[video]."
        ) from exc
    if frame is None or not hasattr(frame, "shape") or len(frame.shape) < 2:
        raise ValueError("frame must be an image array")
    height, width = frame.shape[:2]
    if height < 2 or width < 2:
        raise ValueError("frame dimensions must be at least 2x2")

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, np.array((25, 30, 20)), np.array((100, 255, 255)))
    pitch_region = cv2.morphologyEx(
        green,
        cv2.MORPH_CLOSE,
        np.ones((21, 21), dtype=np.uint8),
    )
    pitch_region = cv2.dilate(pitch_region, np.ones((9, 9), dtype=np.uint8))
    white = cv2.inRange(hsv, np.array((0, 0, 145)), np.array((180, 100, 255)))
    markings = cv2.bitwise_and(white, pitch_region)
    markings = cv2.morphologyEx(
        markings,
        cv2.MORPH_OPEN,
        np.ones((3, 3), dtype=np.uint8),
    )
    edges = cv2.Canny(markings, 50, 150)
    raw_lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=settings.hough_threshold,
        minLineLength=settings.min_line_length_px,
        maxLineGap=settings.max_line_gap_px,
    )
    segments = () if raw_lines is None else tuple(
        LineSegment((float(x1), float(y1)), (float(x2), float(y2)))
        for x1, y1, x2, y2 in raw_lines[:, 0]
    )
    intersections = _candidate_intersections(segments, settings)
    return PitchGeometryCandidates(
        frame_width=width,
        frame_height=height,
        line_segments=segments,
        intersections=intersections,
    )


def _candidate_intersections(
    segments: tuple[LineSegment, ...], settings: LineDetectionSettings
) -> tuple[tuple[float, float], ...]:
    candidates: list[tuple[float, float]] = []
    for index, first in enumerate(segments):
        for second in segments[index + 1 :]:
            point = _intersection(first, second)
            if point is None:
                continue
            if not _near_segment(point, first, settings.intersection_tolerance_px):
                continue
            if not _near_segment(point, second, settings.intersection_tolerance_px):
                continue
            if all(
                hypot(point[0] - existing[0], point[1] - existing[1])
                >= settings.deduplication_radius_px
                for existing in candidates
            ):
                candidates.append(point)
    return tuple(candidates)


def _intersection(
    first: LineSegment, second: LineSegment
) -> tuple[float, float] | None:
    x1, y1 = first.start
    x2, y2 = first.end
    x3, y3 = second.start
    x4, y4 = second.end
    denominator = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denominator) < 1e-9:
        return None
    determinant_first = x1 * y2 - y1 * x2
    determinant_second = x3 * y4 - y3 * x4
    x = (
        determinant_first * (x3 - x4)
        - (x1 - x2) * determinant_second
    ) / denominator
    y = (
        determinant_first * (y3 - y4)
        - (y1 - y2) * determinant_second
    ) / denominator
    return (x, y)


def _near_segment(
    point: tuple[float, float], segment: LineSegment, tolerance: float
) -> bool:
    x, y = point
    xs = (segment.start[0], segment.end[0])
    ys = (segment.start[1], segment.end[1])
    return (
        min(xs) - tolerance <= x <= max(xs) + tolerance
        and min(ys) - tolerance <= y <= max(ys) + tolerance
    )
