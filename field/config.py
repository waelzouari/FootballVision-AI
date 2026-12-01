"""Load manual pitch correspondences from a small JSON document."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .calibration import PitchCalibration, Point, estimate_pitch_calibration


def load_pitch_calibration(path: str | Path) -> PitchCalibration:
    """Load, estimate and validate a calibration configuration."""
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read calibration JSON {source}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Calibration JSON must contain an object")
    pixel_points = _points(payload.get("pixel_points"), "pixel_points")
    pitch_points = _points(payload.get("pitch_points_m"), "pitch_points_m")
    max_error = payload.get("max_reprojection_error_m", 1.0)
    if not isinstance(max_error, (int, float)) or isinstance(max_error, bool):
        raise ValueError("max_reprojection_error_m must be a number")
    return estimate_pitch_calibration(
        pixel_points,
        pitch_points,
        max_reprojection_error_m=float(max_error),
    )


def _points(value: Any, name: str) -> tuple[Point, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list of [x, y] points")
    points: list[Point] = []
    for index, item in enumerate(value):
        if (
            not isinstance(item, list)
            or len(item) != 2
            or any(not isinstance(number, (int, float)) or isinstance(number, bool) for number in item)
        ):
            raise ValueError(f"{name}[{index}] must be a numeric [x, y] point")
        points.append((float(item[0]), float(item[1])))
    return tuple(points)
