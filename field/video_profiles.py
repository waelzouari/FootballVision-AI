"""Offline generation of exact-frame calibration profiles from one manual seed."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .calibration import ManualPitchCalibration, Point2D
from .profiles import CalibrationProfiles
from .propagation import propagate_calibration


@dataclass(frozen=True)
class CalibrationProfileRecord:
    frame_index: int
    pixel_points: tuple[Point2D, ...]
    pitch_points_m: tuple[Point2D, ...]
    max_reprojection_error_m: float

    def to_dict(self) -> dict[str, object]:
        return {
            "frame_index": self.frame_index,
            "pixel_points": [list(point) for point in self.pixel_points],
            "pitch_points_m": [list(point) for point in self.pitch_points_m],
            "max_reprojection_error_m": self.max_reprojection_error_m,
        }


def propagate_video_profiles(
    frames: Mapping[int, Any] | Sequence[Any],
    *,
    seed_frame_index: int,
    seed_pixel_anchors: Sequence[Point2D],
    pitch_anchors_m: Sequence[Point2D],
    start_frame: int,
    end_frame: int,
    max_forward_backward_error_px: float,
    max_reprojection_error_m: float,
) -> tuple[CalibrationProfileRecord, ...]:
    """Propagate independently through consecutive frames on both sides of a seed."""
    _validate_bounds(seed_frame_index, start_frame, end_frame)
    seed_frame = _frame_at(frames, seed_frame_index)
    if seed_frame is None:
        raise ValueError(f"Seed frame {seed_frame_index} is missing")
    seed_pixels = tuple((float(x), float(y)) for x, y in seed_pixel_anchors)
    pitch = tuple((float(x), float(y)) for x, y in pitch_anchors_m)
    seed_calibration = ManualPitchCalibration.fit(
        seed_pixels, pitch, max_reprojection_error_m=max_reprojection_error_m
    )
    if not seed_calibration.state.validated:
        raise ValueError("Seed anchors do not produce a validated calibration")

    records: dict[int, CalibrationProfileRecord] = {
        seed_frame_index: _record(
            seed_frame_index, seed_pixels, pitch, max_reprojection_error_m
        )
    }
    _propagate_direction(
        frames,
        records,
        seed_frame_index,
        end_frame,
        1,
        seed_frame,
        seed_pixels,
        pitch,
        max_forward_backward_error_px,
        max_reprojection_error_m,
    )
    _propagate_direction(
        frames,
        records,
        seed_frame_index,
        start_frame,
        -1,
        seed_frame,
        seed_pixels,
        pitch,
        max_forward_backward_error_px,
        max_reprojection_error_m,
    )
    return tuple(records[index] for index in sorted(records))


def write_profiles_json(
    path: str | Path, records: Sequence[CalibrationProfileRecord]
) -> None:
    payload = {"profiles": [record.to_dict() for record in records]}
    CalibrationProfiles.from_data(payload)
    Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _propagate_direction(
    frames: Mapping[int, Any] | Sequence[Any],
    records: dict[int, CalibrationProfileRecord],
    seed_index: int,
    limit: int,
    step: int,
    previous_frame: Any,
    previous_pixels: tuple[Point2D, ...],
    pitch: tuple[Point2D, ...],
    fb_threshold: float,
    reprojection_threshold: float,
) -> None:
    index = seed_index + step
    while (index <= limit if step > 0 else index >= limit):
        current_frame = _frame_at(frames, index)
        if current_frame is None:
            return
        result = propagate_calibration(
            previous_frame,
            current_frame,
            previous_pixels,
            pitch,
            max_reprojection_error_m=reprojection_threshold,
            max_forward_backward_error_px=fb_threshold,
        )
        if not result.calibration.state.validated or result.tracked_count < 4:
            return
        records[index] = _record(
            index, result.pixel_anchors, result.pitch_anchors_m, reprojection_threshold
        )
        previous_frame = current_frame
        previous_pixels = result.pixel_anchors
        pitch = result.pitch_anchors_m
        index += step


def _frame_at(frames: Mapping[int, Any] | Sequence[Any], index: int) -> Any | None:
    if isinstance(frames, Mapping):
        return frames.get(index)
    return frames[index] if 0 <= index < len(frames) else None


def _record(
    frame_index: int,
    pixels: Sequence[Point2D],
    pitch: Sequence[Point2D],
    threshold: float,
) -> CalibrationProfileRecord:
    return CalibrationProfileRecord(frame_index, tuple(pixels), tuple(pitch), threshold)


def _validate_bounds(seed: int, start: int, end: int) -> None:
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (seed, start, end)):
        raise ValueError("Frame bounds must be integers")
    if start < 0 or start > seed or seed > end:
        raise ValueError("Require 0 <= start_frame <= seed_frame_index <= end_frame")


def _load_seed(path: Path, seed_frame: int) -> tuple[tuple[Point2D, ...], tuple[Point2D, ...]]:
    profiles = CalibrationProfiles.from_json(path)
    if not profiles.lookup(seed_frame).state.validated:
        raise ValueError(f"Seed profile at frame {seed_frame} is missing or invalid")
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw = next(item for item in payload["profiles"] if item["frame_index"] == seed_frame)
    pixels = tuple((float(point[0]), float(point[1])) for point in raw["pixel_points"])
    pitch = tuple((float(point[0]), float(point[1])) for point in raw["pitch_points_m"])
    return pixels, pitch


def _read_video_frames(path: Path, start: int, end: int) -> dict[int, Any]:
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Cannot open video: {path}")
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if count > 0 and end >= count:
        capture.release()
        raise ValueError(f"end_frame {end} exceeds video last frame {count - 1}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames: dict[int, Any] = {}
    try:
        for index in range(start, end + 1):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Cannot decode video frame {index}")
            frames[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    finally:
        capture.release()
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Propagate manual pitch calibration profiles")
    parser.add_argument("video", type=Path)
    parser.add_argument("seed_json", type=Path)
    parser.add_argument("output_json", type=Path)
    parser.add_argument("--seed-frame", type=int, required=True)
    parser.add_argument("--start-frame", type=int, required=True)
    parser.add_argument("--end-frame", type=int, required=True)
    parser.add_argument("--fb-threshold-px", type=float, required=True)
    parser.add_argument("--reprojection-threshold-m", type=float, required=True)
    args = parser.parse_args()
    _validate_bounds(args.seed_frame, args.start_frame, args.end_frame)
    pixels, pitch = _load_seed(args.seed_json, args.seed_frame)
    frames = _read_video_frames(args.video, args.start_frame, args.end_frame)
    records = propagate_video_profiles(
        frames,
        seed_frame_index=args.seed_frame,
        seed_pixel_anchors=pixels,
        pitch_anchors_m=pitch,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        max_forward_backward_error_px=args.fb_threshold_px,
        max_reprojection_error_m=args.reprojection_threshold_m,
    )
    write_profiles_json(args.output_json, records)


if __name__ == "__main__":
    main()
