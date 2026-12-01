from __future__ import annotations

import json

import cv2
import pytest

from app.pipeline import _with_pixel_anchor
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
from field.config import load_pitch_calibration
from field.pitch_view import write_pitch_view


def test_load_calibration_json_and_reject_malformed_points(tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({
        "pixel_points": [[0, 0], [10, 0], [10, 10], [0, 10]],
        "pitch_points_m": [[0, 0], [100, 0], [100, 60], [0, 60]],
        "max_reprojection_error_m": 0.5,
    }), encoding="utf-8")

    calibration = load_pitch_calibration(path)

    assert calibration.state.status is CalibrationStatus.VALIDATED
    path.write_text('{"pixel_points": [[0]], "pitch_points_m": []}', encoding="utf-8")
    with pytest.raises(ValueError, match=r"pixel_points\[0\]"):
        load_pitch_calibration(path)


def test_observed_bbox_anchor_depends_on_object_type():
    player = TrackedObject(1, ObjectType.PLAYER, (10, 20, 30, 60), 0.9, 0.0)
    ball = TrackedObject(0, ObjectType.BALL, (10, 20, 30, 60), 0.9, 0.0)

    assert _with_pixel_anchor(player).pixel_position == (20, 60)
    assert _with_pixel_anchor(ball).pixel_position == (20, 40)


def test_pitch_view_writes_latest_validated_positions(tmp_path):
    observation = TrackedObject(
        track_id=8,
        object_type=ObjectType.PLAYER,
        xyxy=(0, 0, 1, 1),
        confidence=0.9,
        timestamp_s=1.0,
        team=Team.A,
        pixel_position=(5, 5),
        pitch_position_m=(52.5, 34.0),
    )
    state = GameState(
        timestamp_s=1.0,
        objects=(observation,),
        ball=BallState(BallVisibility.LOST),
        calibration=CalibrationState(status=CalibrationStatus.VALIDATED),
    )

    path = write_pitch_view(tmp_path / "pitch.png", [state], image_size=(210, 136))
    image = cv2.imread(str(path))

    assert image is not None
    assert image.shape == (136, 210, 3)
