"""Compare frozen manual annotations with FootballVision observation CSV."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from typing import Any

Box = tuple[float, float, float, float]
CLASSES = ("player", "referee", "ball")


@dataclass(frozen=True)
class ClassMetrics:
    true_positive: int
    false_positive: int
    false_negative: int
    precision: float | None
    recall: float | None


def intersection_over_union(first: Box, second: Box) -> float:
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def evaluate_annotations(
    annotation_path: str | Path,
    prediction_csv: str | Path,
    *,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    if not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be in (0, 1]")
    annotations = _load_annotations(Path(annotation_path))
    predictions = _load_predictions(Path(prediction_csv), annotations)
    metrics: dict[str, ClassMetrics] = {}
    player_team_total = player_team_correct = 0
    matched_ball_frames: set[int] = set()
    ground_truth_ball_frames: set[int] = set()
    for object_class in CLASSES:
        true_positive = false_positive = false_negative = 0
        for frame in annotations["frames"]:
            frame_id = frame["frame_index"]
            ground_truth = [item for item in frame["objects"] if item["class"] == object_class and not item.get("ignore", False)]
            ignored = [item for item in frame["objects"] if item["class"] == object_class and item.get("ignore", False)]
            predicted = predictions.get((frame_id, object_class), [])
            matches = _greedy_matches(ground_truth, predicted, iou_threshold)
            true_positive += len(matches)
            false_negative += len(ground_truth) - len(matches)
            matched_prediction_indices = {prediction_index for _, prediction_index in matches}
            for prediction_index, prediction in enumerate(predicted):
                if prediction_index in matched_prediction_indices:
                    continue
                if any(intersection_over_union(prediction["xyxy"], item["xyxy"]) >= iou_threshold for item in ignored):
                    continue
                false_positive += 1
            if object_class == "player":
                for ground_truth_index, prediction_index in matches:
                    expected_team = ground_truth[ground_truth_index].get("team", "unknown")
                    if expected_team in ("A", "B"):
                        player_team_total += 1
                        player_team_correct += int(predicted[prediction_index].get("team") == expected_team)
            if object_class == "ball" and ground_truth:
                ground_truth_ball_frames.add(frame_id)
                if matches:
                    matched_ball_frames.add(frame_id)
        metrics[object_class] = ClassMetrics(
            true_positive,
            false_positive,
            false_negative,
            _ratio(true_positive, true_positive + false_positive),
            _ratio(true_positive, true_positive + false_negative),
        )
    return {
        "status": "evaluated",
        "source_video": annotations["source_video"],
        "iou_threshold": iou_threshold,
        "sampled_frames": len(annotations["frames"]),
        "classes": {name: asdict(value) for name, value in metrics.items()},
        "ball_frame_recall": _ratio(len(matched_ball_frames), len(ground_truth_ball_frames)),
        "team_accuracy": _ratio(player_team_correct, player_team_total),
        "team_evaluated_matches": player_team_total,
    }


def _greedy_matches(ground_truth: list[dict[str, Any]], predictions: list[dict[str, Any]], threshold: float) -> tuple[tuple[int, int], ...]:
    candidates = sorted(((intersection_over_union(expected["xyxy"], predicted["xyxy"]), expected_index, prediction_index) for expected_index, expected in enumerate(ground_truth) for prediction_index, predicted in enumerate(predictions)), reverse=True)
    used_ground_truth: set[int] = set()
    used_predictions: set[int] = set()
    matches: list[tuple[int, int]] = []
    for overlap, expected_index, prediction_index in candidates:
        if overlap < threshold:
            break
        if expected_index in used_ground_truth or prediction_index in used_predictions:
            continue
        used_ground_truth.add(expected_index)
        used_predictions.add(prediction_index)
        matches.append((expected_index, prediction_index))
    return tuple(matches)


def _load_annotations(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read annotation manifest {path}: {exc}") from exc
    if payload.get("status") != "frozen":
        raise ValueError("annotation manifest must have status 'frozen'")
    if payload.get("coordinate_format") != "xyxy_source_pixels":
        raise ValueError("unsupported annotation coordinate format")
    frames = payload.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("annotation manifest must contain frames")
    seen_frames: set[int] = set()
    for frame in frames:
        frame_id = frame.get("frame_index")
        if not isinstance(frame_id, int) or frame_id < 0 or frame_id in seen_frames:
            raise ValueError("frame_index values must be unique non-negative integers")
        seen_frames.add(frame_id)
        objects = frame.get("objects")
        if not isinstance(objects, list):
            raise ValueError("each frame must contain an objects list")
        for item in objects:
            if item.get("class") not in CLASSES:
                raise ValueError("annotation class must be player, referee or ball")
            item["xyxy"] = _box(item.get("xyxy"), "annotation xyxy")
            if item.get("team", "unknown") not in ("A", "B", "unknown"):
                raise ValueError("annotation team must be A, B or unknown")
            if not isinstance(item.get("ignore", False), bool):
                raise ValueError("annotation ignore must be boolean")
    return payload


def _load_predictions(path: Path, annotations: dict[str, Any]) -> dict[tuple[int, str], list[dict[str, Any]]]:
    sampled_frames = {frame["frame_index"] for frame in annotations["frames"]}
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = {}
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("source_video_id") != annotations["source_video"]:
                    continue
                frame_id, object_class = int(row["frame_id"]), row["object_class"]
                if frame_id not in sampled_frames or object_class not in CLASSES:
                    continue
                grouped.setdefault((frame_id, object_class), []).append({
                    "xyxy": _box([row["bbox_x1"], row["bbox_y1"], row["bbox_x2"], row["bbox_y2"]], "prediction xyxy"),
                    "team": row.get("team", "unknown"),
                    "confidence": float(row["confidence"]),
                })
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Cannot read prediction CSV {path}: {exc}") from exc
    return grouped


def _box(value: Any, name: str) -> Box:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{name} must contain four coordinates")
    try:
        box = tuple(float(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric coordinates") from exc
    if not all(isfinite(item) for item in box) or not (box[0] < box[2] and box[1] < box[3]):
        raise ValueError(f"{name} is invalid")
    return box  # type: ignore[return-value]


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate predictions against frozen labels.")
    parser.add_argument("annotations", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate_annotations(args.annotations, args.predictions, iou_threshold=args.iou)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"evaluation_report={args.output}")


if __name__ == "__main__":
    main()
