"""Strict manual calibration profiles for camera-changing video."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .calibration import ManualPitchCalibration, Point2D

_PROFILE_FIELDS = {
    "frame_index",
    "pixel_points",
    "pitch_points_m",
    "max_reprojection_error_m",
}


@dataclass(frozen=True)
class CalibrationProfiles:
    """Exact-frame manual calibrations; profiles are never carried forward."""

    _by_frame: Mapping[int, ManualPitchCalibration] = field(
        default_factory=lambda: MappingProxyType({}), repr=False
    )

    @classmethod
    def from_json(cls, path: str | Path) -> "CalibrationProfiles":
        source = Path(path)
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except OSError as error:
            raise ValueError(f"Cannot read calibration profile {source}: {error}") from error
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Malformed calibration JSON in {source} at line {error.lineno}, "
                f"column {error.colno}: {error.msg}"
            ) from error
        return cls.from_data(payload)

    @classmethod
    def from_data(cls, payload: Any) -> "CalibrationProfiles":
        if not isinstance(payload, dict) or set(payload) != {"profiles"}:
            raise ValueError("Calibration JSON must contain only a top-level 'profiles' list")
        raw_profiles = payload["profiles"]
        if not isinstance(raw_profiles, list):
            raise ValueError("Calibration 'profiles' must be a list")

        profiles: dict[int, ManualPitchCalibration] = {}
        for index, raw in enumerate(raw_profiles):
            location = f"profiles[{index}]"
            if not isinstance(raw, dict) or set(raw) != _PROFILE_FIELDS:
                raise ValueError(
                    f"{location} must contain exactly: {', '.join(sorted(_PROFILE_FIELDS))}"
                )
            frame_index = raw["frame_index"]
            if isinstance(frame_index, bool) or not isinstance(frame_index, int) or frame_index < 0:
                raise ValueError(f"{location}.frame_index must be a nonnegative integer")
            if frame_index in profiles:
                raise ValueError(f"Duplicate calibration frame_index: {frame_index}")

            pixel_points = _parse_points(raw["pixel_points"], f"{location}.pixel_points")
            pitch_points = _parse_points(raw["pitch_points_m"], f"{location}.pitch_points_m")
            if len(pixel_points) != len(pitch_points):
                raise ValueError(f"{location} point lists must have equal lengths")

            threshold = raw["max_reprojection_error_m"]
            if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
                raise ValueError(f"{location}.max_reprojection_error_m must be a number")
            threshold = float(threshold)
            if not isfinite(threshold) or threshold < 0:
                raise ValueError(
                    f"{location}.max_reprojection_error_m must be finite and nonnegative"
                )
            profiles[frame_index] = ManualPitchCalibration.fit(
                pixel_points,
                pitch_points,
                max_reprojection_error_m=threshold,
            )
        return cls(_by_frame=MappingProxyType(profiles))

    def lookup(self, frame_index: int) -> ManualPitchCalibration:
        """Return only an exact-frame profile, otherwise an unvalidated calibration."""
        if isinstance(frame_index, bool) or not isinstance(frame_index, int) or frame_index < 0:
            raise ValueError("frame_index must be a nonnegative integer")
        return self._by_frame.get(frame_index, ManualPitchCalibration())


def _parse_points(value: Any, location: str) -> tuple[Point2D, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{location} must be a list of [x, y] pairs")
    points: list[Point2D] = []
    for index, point in enumerate(value):
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError(f"{location}[{index}] must be a two-number list")
        if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in point):
            raise ValueError(f"{location}[{index}] must contain only numbers")
        parsed = (float(point[0]), float(point[1]))
        if not all(isfinite(item) for item in parsed):
            raise ValueError(f"{location}[{index}] coordinates must be finite")
        points.append(parsed)
    return tuple(points)
