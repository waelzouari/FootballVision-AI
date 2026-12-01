"""Evaluate FootballVision CSV observations against manual box annotations."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

CLASSES = ("player", "referee", "ball")
TEAMS = ("A", "B", "unknown")


def _box(value: Any, *, width: int, height: int, context: str) -> tuple[float, float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{context} bbox must contain four coordinates")
    try:
        box = tuple(float(item) for item in value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{context} bbox coordinates must be numeric") from error
    left, top, right, bottom = box
    if not all(math.isfinite(item) for item in box) or not (0 <= left < right <= width) or not (
        0 <= top < bottom <= height
    ):
        raise ValueError(f"{context} bbox is invalid or outside frame dimensions")
    return box


def _iou(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def _match(
    ground_truth: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    threshold: float,
) -> list[tuple[int, int]]:
    candidates = [
        (_iou(gt["bbox"], pred["bbox"]), gt_index, pred_index)
        for gt_index, gt in enumerate(ground_truth)
        for pred_index, pred in enumerate(predictions)
    ]
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    matches: list[tuple[int, int]] = []
    for overlap, gt_index, pred_index in candidates:
        if overlap < threshold:
            break
        if gt_index not in used_gt and pred_index not in used_pred:
            used_gt.add(gt_index)
            used_pred.add(pred_index)
            matches.append((gt_index, pred_index))
    return matches


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def evaluate_manifest(
    manifest_path: str | Path,
    observations_path: str | Path,
    *,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    if not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be in (0, 1]")
    manifest_file = Path(manifest_path)
    observations_file = Path(observations_path)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("manifest root must be an object")
    frames = manifest.get("frames")
    source_id = manifest.get("source_id")
    if not isinstance(source_id, str) or not source_id or not isinstance(frames, list) or not frames:
        raise ValueError("manifest must contain a source_id and at least one frame")

    gt_by_key: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    frame_dimensions: dict[int, tuple[int, int]] = {}
    annotation_count = ignored_count = unknown_team_count = 0
    for frame in frames:
        if not isinstance(frame, dict):
            raise ValueError("each manifest frame must be an object")
        try:
            frame_index = int(frame["frame_index"])
            width, height = int(frame["width"]), int(frame["height"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("manifest frame metadata is invalid") from error
        if frame_index < 0 or width < 1 or height < 1 or frame_index in frame_dimensions:
            raise ValueError("frame indices must be unique/non-negative and dimensions positive")
        frame_dimensions[frame_index] = (width, height)
        annotations = frame.get("annotations")
        if not isinstance(annotations, list):
            raise ValueError("frame annotations must be a list")
        for position, annotation in enumerate(annotations):
            if not isinstance(annotation, dict):
                raise ValueError("annotations must be objects")
            object_class = annotation.get("object_class")
            if object_class not in CLASSES:
                raise ValueError(f"unsupported object_class: {object_class!r}")
            ignore = annotation.get("ignore", False)
            if not isinstance(ignore, bool):
                raise ValueError("annotation ignore must be boolean")
            team = annotation.get("team", "unknown")
            if team not in TEAMS:
                raise ValueError(f"unsupported team: {team!r}")
            if object_class != "player" and team != "unknown":
                raise ValueError("referee and ball annotations must use team unknown")
            track_id = annotation.get("track_id")
            if track_id is not None and (
                isinstance(track_id, bool) or not isinstance(track_id, int) or track_id < 0
            ):
                raise ValueError("optional track_id must be a non-negative integer")
            bbox = _box(
                annotation.get("bbox_xyxy"),
                width=width,
                height=height,
                context=f"frame {frame_index} annotation {position}",
            )
            annotation_count += 1
            if ignore:
                ignored_count += 1
                continue
            if object_class == "player" and team == "unknown":
                unknown_team_count += 1
            gt_by_key[(frame_index, object_class)].append({"bbox": bbox, "team": team})
    if annotation_count == 0:
        raise ValueError("manifest annotations are still empty")

    predictions_by_key: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    with observations_file.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {
            "source_video_id", "frame_id", "object_class", "team",
            "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("observations CSV is missing required columns")
        for row_number, row in enumerate(reader, start=2):
            if row["source_video_id"] != source_id:
                raise ValueError(f"CSV source mismatch on row {row_number}")
            try:
                frame_index = int(row["frame_id"])
            except ValueError as error:
                raise ValueError(f"invalid frame_id on CSV row {row_number}") from error
            if frame_index not in frame_dimensions:
                continue
            object_class = row["object_class"]
            if object_class not in CLASSES:
                continue
            team = row["team"]
            if team not in TEAMS:
                raise ValueError(f"unsupported prediction team on CSV row {row_number}")
            width, height = frame_dimensions[frame_index]
            bbox = _box(
                [row["bbox_x1"], row["bbox_y1"], row["bbox_x2"], row["bbox_y2"]],
                width=width,
                height=height,
                context=f"CSV row {row_number}",
            )
            predictions_by_key[(frame_index, object_class)].append({"bbox": bbox, "team": team})

    counts = {name: {"tp": 0, "fp": 0, "fn": 0} for name in CLASSES}
    team_matched_known = team_correct = 0
    ball_gt_frames: set[int] = set()
    ball_matched_frames: set[int] = set()
    for frame_index in frame_dimensions:
        for object_class in CLASSES:
            gt = gt_by_key[(frame_index, object_class)]
            predictions = predictions_by_key[(frame_index, object_class)]
            matches = _match(gt, predictions, iou_threshold)
            counts[object_class]["tp"] += len(matches)
            counts[object_class]["fn"] += len(gt) - len(matches)
            counts[object_class]["fp"] += len(predictions) - len(matches)
            if object_class == "ball" and gt:
                ball_gt_frames.add(frame_index)
                if matches:
                    ball_matched_frames.add(frame_index)
            if object_class == "player":
                for gt_index, prediction_index in matches:
                    gt_team = gt[gt_index]["team"]
                    if gt_team in ("A", "B"):
                        team_matched_known += 1
                        team_correct += int(predictions[prediction_index]["team"] == gt_team)

    class_metrics = {}
    for object_class, values in counts.items():
        class_metrics[object_class] = {
            **values,
            "precision": _ratio(values["tp"], values["tp"] + values["fp"]),
            "recall": _ratio(values["tp"], values["tp"] + values["fn"]),
        }
    return {
        "source_id": source_id,
        "iou_threshold": iou_threshold,
        "evaluated_frame_count": len(frame_dimensions),
        "ignored_ground_truth_count": ignored_count,
        "classes": class_metrics,
        "ball_frame_recall": {
            "matched_frames": len(ball_matched_frames),
            "ground_truth_frames": len(ball_gt_frames),
            "recall": _ratio(len(ball_matched_frames), len(ball_gt_frames)),
        },
        "team": {
            "matched_known_ground_truth": team_matched_known,
            "correct": team_correct,
            "accuracy": _ratio(team_correct, team_matched_known),
            "unknown_ground_truth_excluded": unknown_team_count,
        },
        "identity": {
            "id_switches": None,
            "idf1": None,
            "reason": "Identity trajectory evaluation is not implemented; box matches do not establish identity continuity.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("observations", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    args = parser.parse_args()
    try:
        report = evaluate_manifest(
            args.manifest, args.observations, iou_threshold=args.iou_threshold
        )
    except (FileNotFoundError, json.JSONDecodeError, OSError, ValueError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report={args.output}")


if __name__ == "__main__":
    main()
