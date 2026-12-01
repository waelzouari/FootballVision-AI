"""Generate separate, review-only annotation suggestions from local YOLO weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


CLASS_MAP = {"player": "player", "goalkeeper": "player", "referee": "referee", "ball": "ball"}


def _iou(first: list[float], second: list[float]) -> float:
    intersection_width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    intersection_height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    intersection = intersection_width * intersection_height
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def deduplicate_suggestions(
    suggestions: list[dict[str, object]], *, iou_threshold: float = 0.75
) -> list[dict[str, object]]:
    """Apply class-aware NMS after goalkeeper and player map to one class."""
    kept: list[dict[str, object]] = []
    for suggestion in sorted(
        suggestions, key=lambda item: float(item["confidence"]), reverse=True
    ):
        bbox = suggestion["bbox_xyxy"]
        if not isinstance(bbox, list):
            continue
        if any(
            other["object_class"] == suggestion["object_class"]
            and isinstance(other["bbox_xyxy"], list)
            and _iou(bbox, other["bbox_xyxy"]) > iou_threshold
            for other in kept
        ):
            continue
        kept.append(suggestion)
    return kept


def generate_suggestions(
    pack_dir: str | Path,
    model_path: str | Path,
    *,
    confidence: float = 0.15,
    image_size: int = 640,
    device: str | None = None,
) -> Path:
    if not 0 <= confidence <= 1 or image_size < 32:
        raise ValueError("invalid inference settings")
    pack = Path(pack_dir)
    weights = Path(model_path)
    if not weights.is_file():
        raise FileNotFoundError(f"Model not found: {weights}")
    manifest = json.loads((pack / "manifest.json").read_text(encoding="utf-8"))
    frames = manifest.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("manifest has no frames")
    from ultralytics import YOLO

    model = YOLO(str(weights))
    image_paths = [str(pack / frame["file"]) for frame in frames]
    results = model.predict(
        image_paths, conf=confidence, imgsz=image_size, device=device, verbose=False
    )
    output_frames: list[dict[str, object]] = []
    for frame, result in zip(frames, results, strict=True):
        suggestions = []
        for box in result.boxes:
            source_class = str(result.names[int(box.cls[0].item())]).casefold()
            object_class = CLASS_MAP.get(source_class)
            if object_class is None:
                continue
            suggestions.append(
                {
                    "object_class": object_class,
                    "source_class": source_class,
                    "bbox_xyxy": [round(float(value), 2) for value in box.xyxy[0].tolist()],
                    "confidence": round(float(box.conf[0].item()), 4),
                }
            )
        output_frames.append(
            {
                "frame_index": frame["frame_index"],
                "suggestions": deduplicate_suggestions(suggestions),
            }
        )
    destination = pack / "suggestions.json"
    destination.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "review_only": True,
                "model": weights.name,
                "confidence_threshold": confidence,
                "frames": output_frames,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack_dir", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--confidence", type=float, default=0.15)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device")
    args = parser.parse_args()
    try:
        path = generate_suggestions(
            args.pack_dir,
            args.model,
            confidence=args.confidence,
            image_size=args.imgsz,
            device=args.device,
        )
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(f"suggestions={path}")


if __name__ == "__main__":
    main()
