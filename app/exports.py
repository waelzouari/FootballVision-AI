"""P0 output writers for observed tracking results.

The CSV writer is dependency-free.  The MP4 writer imports OpenCV only when it
is explicitly used, allowing the rest of the project to remain testable on
machines without video support.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from contracts.schemas import GameState, ObjectType, Team, TrackedObject


CSV_FIELDS = (
    "source_video_id",
    "frame_id",
    "timestamp",
    "object_id",
    "object_class",
    "team",
    "confidence",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "pitch_x_m",
    "pitch_y_m",
    "kit_r",
    "kit_g",
    "kit_b",
)


def export_observations_csv(
    destination: str | Path,
    source_video_id: str,
    frames: Iterable[tuple[int, GameState]],
) -> Path:
    """Write only observed tracked objects in the portable P0 CSV format."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for frame_id, state in frames:
            for obj in state.objects:
                writer.writerow(_csv_row(source_video_id, frame_id, state.timestamp_s, obj))
    return path


def _csv_row(
    source_video_id: str, frame_id: int, timestamp_s: float, obj: TrackedObject
) -> dict[str, str | int | float]:
    left, top, right, bottom = obj.xyxy
    pitch_x, pitch_y = obj.pitch_position_m or ("", "")
    kit_r, kit_g, kit_b = obj.kit_color_rgb or ("", "", "")
    return {
        "source_video_id": source_video_id,
        "frame_id": frame_id,
        "timestamp": timestamp_s,
        "object_id": obj.track_id,
        "object_class": obj.object_type.value,
        "team": obj.team.value,
        "confidence": obj.confidence,
        "bbox_x1": left,
        "bbox_y1": top,
        "bbox_x2": right,
        "bbox_y2": bottom,
        "pitch_x_m": pitch_x,
        "pitch_y_m": pitch_y,
        "kit_r": kit_r,
        "kit_g": kit_g,
        "kit_b": kit_b,
    }


class AnnotatedVideoWriter:
    """Write supplied observations over decoded frames; it never predicts data."""

    def __init__(
        self,
        destination: str | Path,
        *,
        fps: float,
        frame_size: tuple[int, int],
    ) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")
        try:
            import cv2
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "OpenCV is required for annotated MP4 output; install footballvision[video]."
            ) from exc
        self._cv2 = cv2
        self.destination = Path(destination)
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        self._writer = cv2.VideoWriter(
            str(self.destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size
        )
        if not self._writer.isOpened():
            self._writer.release()
            raise RuntimeError(f"Cannot create annotated video: {self.destination}")

    def write_frame(
        self,
        frame: Any,
        observations: Sequence[TrackedObject],
        *,
        pitch_polygon: Sequence[tuple[float, float]] = (),
    ) -> None:
        """Draw the supplied boxes and labels, then append one frame."""
        if len(pitch_polygon) >= 3:
            import numpy as np

            polygon = np.asarray(pitch_polygon, dtype=np.int32).reshape((-1, 1, 2))
            self._cv2.polylines(frame, [polygon], True, (255, 255, 0), 2, self._cv2.LINE_AA)
        occupied: list[tuple[int, int, int, int]] = []
        for observation in sorted(observations, key=lambda item: item.xyxy[1]):
            self._draw_observation(frame, observation, occupied)
        self._writer.write(frame)

    def close(self) -> None:
        self._writer.release()

    def __enter__(self) -> "AnnotatedVideoWriter":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _draw_observation(
        self,
        frame: Any,
        observation: TrackedObject,
        occupied: list[tuple[int, int, int, int]],
    ) -> None:
        left, top, right, bottom = (round(value) for value in observation.xyxy)
        color = _color_for(observation)
        label = f"{observation.object_type.value} {observation.confidence:.2f}"
        if observation.object_type is ObjectType.PLAYER:
            team = "?" if observation.team is Team.UNKNOWN else observation.team.value
            label = f"#{observation.track_id} {team} {observation.confidence:.2f}"
        elif observation.object_type is ObjectType.REFEREE:
            label = f"REF #{observation.track_id} {observation.confidence:.2f}"
        elif observation.object_type is ObjectType.COACH:
            label = f"COACH #{observation.track_id} {observation.confidence:.2f}"
        self._cv2.rectangle(frame, (left, top), (right, bottom), color, 1)
        (label_width, label_height), baseline = self._cv2.getTextSize(
            label, self._cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1
        )
        frame_height, frame_width = frame.shape[:2]
        label_box_width = label_width + 4
        label_box_height = label_height + baseline + 4
        candidates = (
            (left, top - label_box_height),
            (left, bottom + 2),
            (right + 2, top),
            (left - label_box_width - 2, top),
        )
        label_x, label_top = next(
            (
                (max(0, min(x, frame_width - label_box_width)), max(0, min(y, frame_height - label_box_height)))
                for x, y in candidates
                if not _overlaps_any(
                    (max(0, min(x, frame_width - label_box_width)), max(0, min(y, frame_height - label_box_height)),
                     max(0, min(x, frame_width - label_box_width)) + label_box_width,
                     max(0, min(y, frame_height - label_box_height)) + label_box_height),
                    occupied,
                )
            ),
            (max(0, min(left, frame_width - label_box_width)), max(0, min(top - label_box_height, frame_height - label_box_height))),
        )
        label_rect = (label_x, label_top, label_x + label_box_width, label_top + label_box_height)
        occupied.append(label_rect)
        self._cv2.rectangle(
            frame,
            (label_rect[0], label_rect[1]),
            (label_rect[2], label_rect[3]),
            (0, 0, 0),
            -1,
        )
        self._cv2.putText(
            frame,
            label,
            (label_x + 2, label_top + label_height + 1),
            self._cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            color,
            1,
            self._cv2.LINE_AA,
        )


def _color_for(observation: TrackedObject) -> tuple[int, int, int]:
    if observation.object_type is ObjectType.BALL:
        return (0, 255, 255)
    if observation.object_type is ObjectType.REFEREE:
        return (255, 255, 255)
    if observation.object_type is ObjectType.COACH:
        return (0, 165, 255)
    if observation.team is Team.A:
        return (255, 80, 80)
    if observation.team is Team.B:
        return (80, 80, 255)
    return (150, 150, 150)


def _overlaps_any(
    candidate: tuple[int, int, int, int],
    occupied: Sequence[tuple[int, int, int, int]],
) -> bool:
    left, top, right, bottom = candidate
    return any(
        left < other_right
        and right > other_left
        and top < other_bottom
        and bottom > other_top
        for other_left, other_top, other_right, other_bottom in occupied
    )
