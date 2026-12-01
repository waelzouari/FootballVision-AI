"""Render a basic top-down view from validated pitch observations."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from contracts.schemas import GameState, ObjectType, Team


def write_pitch_view(
    destination: str | Path,
    states: Sequence[GameState],
    *,
    pitch_size_m: tuple[float, float] = (105.0, 68.0),
    image_size: tuple[int, int] = (1050, 680),
) -> Path:
    """Write the latest validated state as a PNG top-down pitch view."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:  # pragma: no cover - depends on installation
        raise RuntimeError(
            "Pitch rendering requires OpenCV; install footballvision[video]."
        ) from exc
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = image_size
    pitch_length, pitch_width = pitch_size_m
    if width <= 0 or height <= 0 or pitch_length <= 0 or pitch_width <= 0:
        raise ValueError("pitch and image dimensions must be positive")
    canvas = np.full((height, width, 3), (45, 120, 45), dtype=np.uint8)
    white = (240, 240, 240)
    cv2.rectangle(canvas, (1, 1), (width - 2, height - 2), white, 2)
    cv2.line(canvas, (width // 2, 1), (width // 2, height - 2), white, 2)
    cv2.circle(canvas, (width // 2, height // 2), max(2, round(9.15 / pitch_length * width)), white, 2)

    latest = states[-1] if states else None
    if latest is not None and latest.calibration.validated:
        for observation in latest.objects:
            if observation.pitch_position_m is None:
                continue
            x_m, y_m = observation.pitch_position_m
            if not (0 <= x_m <= pitch_length and 0 <= y_m <= pitch_width):
                continue
            point = (round(x_m / pitch_length * (width - 1)), round(y_m / pitch_width * (height - 1)))
            color = _color(observation.object_type, observation.team)
            radius = 5 if observation.object_type is ObjectType.BALL else 8
            cv2.circle(canvas, point, radius, color, -1, lineType=cv2.LINE_AA)
            if observation.object_type is ObjectType.PLAYER:
                cv2.putText(
                    canvas,
                    str(observation.track_id),
                    (point[0] + 7, point[1] - 7),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    white,
                    1,
                    cv2.LINE_AA,
                )
    if not cv2.imwrite(str(path), canvas):
        raise RuntimeError(f"Cannot write pitch view: {path}")
    return path


def _color(object_type: ObjectType, team: Team) -> tuple[int, int, int]:
    if object_type is ObjectType.BALL:
        return (0, 255, 255)
    if object_type is ObjectType.REFEREE:
        return (255, 255, 255)
    if team is Team.A:
        return (255, 80, 80)
    if team is Team.B:
        return (80, 80, 255)
    return (160, 160, 160)
