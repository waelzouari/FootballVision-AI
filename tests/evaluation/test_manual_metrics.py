from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from evaluation.manual_metrics import evaluate_manifest


def _write_fixture(tmp_path: Path, frames: list[dict[str, object]]) -> tuple[Path, Path]:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"source_id": "clip.mp4", "frames": frames}), encoding="utf-8"
    )
    csv_path = tmp_path / "observations.csv"
    fieldnames = [
        "source_video_id", "frame_id", "object_class", "team",
        "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
    ]
    rows = [
        ["clip.mp4", 0, "player", "A", 0, 0, 10, 10],
        ["clip.mp4", 0, "player", "B", 20, 20, 30, 30],
        ["clip.mp4", 0, "ball", "unknown", 40, 40, 44, 44],
        ["clip.mp4", 0, "referee", "unknown", 60, 60, 70, 80],
        ["clip.mp4", 1, "player", "B", 5, 5, 15, 15],
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fieldnames)
        writer.writerows(rows)
    return manifest_path, csv_path


def test_metrics_are_deterministic_and_do_not_invent_identity_scores(tmp_path: Path) -> None:
    frames = [
        {
            "frame_index": 0, "width": 100, "height": 100,
            "annotations": [
                {"object_class": "player", "bbox_xyxy": [0, 0, 10, 10], "team": "A"},
                {"object_class": "ball", "bbox_xyxy": [40, 40, 44, 44], "team": "unknown"},
                {"object_class": "referee", "bbox_xyxy": [60, 60, 70, 80], "team": "unknown", "ignore": True},
            ],
        },
        {
            "frame_index": 1, "width": 100, "height": 100,
            "annotations": [
                {"object_class": "player", "bbox_xyxy": [5, 5, 15, 15], "team": "unknown"},
                {"object_class": "ball", "bbox_xyxy": [80, 80, 84, 84], "team": "unknown"},
            ],
        },
    ]
    manifest, observations = _write_fixture(tmp_path, frames)

    report = evaluate_manifest(manifest, observations, iou_threshold=0.5)

    assert report["classes"]["player"] == {
        "tp": 2, "fp": 1, "fn": 0, "precision": pytest.approx(2 / 3), "recall": 1.0
    }
    assert report["classes"]["ball"]["tp"] == 1
    assert report["classes"]["ball"]["fn"] == 1
    assert report["classes"]["referee"]["fp"] == 1
    assert report["ball_frame_recall"]["recall"] == 0.5
    assert report["team"] == {
        "matched_known_ground_truth": 1,
        "correct": 1,
        "accuracy": 1.0,
        "unknown_ground_truth_excluded": 1,
    }
    assert report["ignored_ground_truth_count"] == 1
    assert report["identity"]["id_switches"] is None
    assert report["identity"]["idf1"] is None


def test_empty_annotation_manifest_is_rejected(tmp_path: Path) -> None:
    manifest, observations = _write_fixture(
        tmp_path, [{"frame_index": 0, "width": 10, "height": 10, "annotations": []}]
    )
    with pytest.raises(ValueError, match="still empty"):
        evaluate_manifest(manifest, observations)


def test_invalid_ground_truth_coordinates_are_rejected(tmp_path: Path) -> None:
    manifest, observations = _write_fixture(
        tmp_path,
        [{
            "frame_index": 0, "width": 10, "height": 10,
            "annotations": [{"object_class": "ball", "bbox_xyxy": [0, 0, 11, 2]}],
        }],
    )
    with pytest.raises(ValueError, match="outside frame"):
        evaluate_manifest(manifest, observations)


def test_invalid_optional_track_id_is_rejected(tmp_path: Path) -> None:
    manifest, observations = _write_fixture(
        tmp_path,
        [{
            "frame_index": 0, "width": 10, "height": 10,
            "annotations": [{
                "object_class": "player", "bbox_xyxy": [0, 0, 2, 2],
                "team": "A", "track_id": "player-1",
            }],
        }],
    )
    with pytest.raises(ValueError, match="track_id"):
        evaluate_manifest(manifest, observations)
