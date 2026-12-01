"""Prepare prediction-free video frames for manual ground-truth annotation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def select_frame_indices(total_frames: int, sample_count: int) -> tuple[int, ...]:
    """Select deterministic, evenly spaced source frames."""
    if total_frames < 1:
        raise ValueError("total_frames must be positive")
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    count = min(total_frames, sample_count)
    if count == 1:
        return (0,)
    return tuple(
        round(index * (total_frames - 1) / (count - 1))
        for index in range(count)
    )


def prepare_annotation_set(
    source: str | Path,
    output_dir: str | Path,
    *,
    sample_count: int = 12,
) -> Path:
    """Write clean sampled JPEGs and an empty JSON annotation manifest."""
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("Annotation preparation requires OpenCV") from exc
    source_path = Path(source)
    if not source_path.is_file():
        raise FileNotFoundError(f"Video not found: {source_path}")
    destination = Path(output_dir)
    frames_dir = destination / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Cannot open video: {source_path}")
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if total_frames < 1 or fps <= 0:
        capture.release()
        raise RuntimeError("Video metadata is invalid")
    entries = []
    try:
        for frame_index in select_frame_indices(total_frames, sample_count):
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Cannot decode frame {frame_index}")
            image_name = f"frame_{frame_index:06d}.jpg"
            if not cv2.imwrite(str(frames_dir / image_name), frame):
                raise RuntimeError(f"Cannot write {image_name}")
            entries.append({
                "frame_index": frame_index,
                "timestamp_s": frame_index / fps,
                "image_file": f"frames/{image_name}",
                "objects": [],
            })
    finally:
        capture.release()
    manifest = destination / "annotations.json"
    manifest.write_text(
        json.dumps({
            "source_video": source_path.name,
            "status": "unlabelled",
            "coordinate_format": "xyxy_source_pixels",
            "allowed_classes": ["player", "referee", "ball"],
            "allowed_teams": ["A", "B", "unknown"],
            "frames": entries,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare frames for manual annotation.")
    parser.add_argument("source", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-count", type=int, default=12)
    args = parser.parse_args()
    manifest = prepare_annotation_set(
        args.source,
        args.output_dir,
        sample_count=args.sample_count,
    )
    print(f"annotation_manifest={manifest}")


if __name__ == "__main__":
    main()
