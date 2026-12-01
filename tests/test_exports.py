from __future__ import annotations

import csv
import sys

import pytest

from app.exports import AnnotatedVideoWriter, export_observations_csv
from contracts.schemas import (
    BallState,
    BallVisibility,
    CalibrationState,
    CalibrationStatus,
    GameState,
    ObjectType,
    Team,
    TrackedObject,
)


def _state() -> GameState:
    return GameState(
        timestamp_s=1.25,
        objects=(
            TrackedObject(
                track_id=7,
                object_type=ObjectType.PLAYER,
                xyxy=(1.0, 2.0, 30.0, 40.0),
                confidence=0.91,
                timestamp_s=1.25,
                team=Team.A,
            ),
        ),
        ball=BallState(BallVisibility.LOST),
    )


def test_csv_contains_only_explicit_object_observations(tmp_path):
    path = export_observations_csv(tmp_path / "observations.csv", "clip.mp4", [(12, _state())])

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert rows == [{
        "source_video_id": "clip.mp4", "frame_id": "12", "timestamp": "1.25",
        "object_id": "7", "object_class": "player", "team": "A", "confidence": "0.91",
        "bbox_x1": "1.0", "bbox_y1": "2.0", "bbox_x2": "30.0", "bbox_y2": "40.0",
        "pixel_x": "", "pixel_y": "", "pitch_x_m": "", "pitch_y_m": "",
        "calibration_status": "unvalidated", "calibration_reprojection_error": "",
    }]


def test_csv_suppresses_pitch_metres_without_validated_calibration(tmp_path):
    obj = TrackedObject(
        7, ObjectType.PLAYER, (1, 2, 3, 4), 0.9, 1.0,
        pixel_position=(2.0, 4.0), pitch_position_m=(52.5, 34.0),
    )
    invalid = GameState(
        1.0, (obj,), BallState(BallVisibility.LOST),
        CalibrationState(CalibrationStatus.INVALID, 3.0),
    )
    valid = GameState(
        2.0, (obj,), BallState(BallVisibility.LOST),
        CalibrationState(CalibrationStatus.VALIDATED, 0.2),
    )
    path = export_observations_csv(tmp_path / "pitch.csv", "clip.mp4", [(1, invalid), (2, valid)])

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["pitch_x_m"] == ""
    assert rows[0]["calibration_status"] == "invalid"
    assert rows[1]["pitch_x_m"] == "52.5"
    assert rows[1]["pitch_y_m"] == "34.0"


def test_video_writer_reports_missing_opencv(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    with pytest.raises(RuntimeError, match="OpenCV"):
        AnnotatedVideoWriter("ignored.mp4", fps=25, frame_size=(1280, 720))
