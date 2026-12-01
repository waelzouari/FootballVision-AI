import csv
import json

import pytest

from evaluation.evaluate import evaluate_annotations, intersection_over_union


def test_iou_for_overlapping_boxes():
    assert intersection_over_union((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert intersection_over_union((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_evaluation_matches_classes_and_ignored_regions(tmp_path):
    annotations = tmp_path / "annotations.json"
    annotations.write_text(json.dumps({
        "source_video": "clip.mp4",
        "status": "frozen",
        "coordinate_format": "xyxy_source_pixels",
        "frames": [
            {"frame_index": 0, "objects": [
                {"class": "player", "xyxy": [0, 0, 10, 10], "team": "A"},
                {"class": "player", "xyxy": [40, 40, 50, 50], "ignore": True},
                {"class": "referee", "xyxy": [20, 20, 30, 30]},
            ]},
            {"frame_index": 1, "objects": [{"class": "ball", "xyxy": [5, 5, 8, 8]}]},
        ],
    }), encoding="utf-8")
    predictions = tmp_path / "predictions.csv"
    fields = ["source_video_id", "frame_id", "object_class", "team", "confidence", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]
    rows = [
        ["clip.mp4", 0, "player", "A", 0.9, 1, 1, 9, 9],
        ["clip.mp4", 0, "player", "B", 0.8, 41, 41, 49, 49],
        ["clip.mp4", 0, "player", "B", 0.7, 60, 60, 70, 70],
        ["clip.mp4", 0, "referee", "unknown", 0.9, 20, 20, 30, 30],
    ]
    with predictions.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(rows)

    report = evaluate_annotations(annotations, predictions)

    assert report["classes"]["player"] == {
        "true_positive": 1, "false_positive": 1, "false_negative": 0,
        "precision": 0.5, "recall": 1.0,
    }
    assert report["classes"]["referee"]["recall"] == 1.0
    assert report["classes"]["ball"]["recall"] == 0.0
    assert report["ball_frame_recall"] == 0.0
    assert report["team_accuracy"] == 1.0


def test_evaluation_refuses_unfrozen_annotations(tmp_path):
    annotations = tmp_path / "annotations.json"
    annotations.write_text(json.dumps({"status": "unlabelled"}), encoding="utf-8")
    predictions = tmp_path / "predictions.csv"
    predictions.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="frozen"):
        evaluate_annotations(annotations, predictions)
