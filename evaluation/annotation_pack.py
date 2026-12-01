"""Create deterministic, prediction-free frame packs for manual P0 annotation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence


def select_frame_indices(
    frame_count: int,
    requested_count: int,
    difficult_indices: Sequence[int] = (),
) -> tuple[int, ...]:
    """Select difficult frames first, then fill remaining slots evenly."""
    if frame_count < 1:
        raise ValueError("frame_count must be positive")
    if requested_count < 1:
        raise ValueError("requested_count must be positive")
    difficult = sorted(set(difficult_indices))
    if any(index < 0 or index >= frame_count for index in difficult):
        raise ValueError(f"difficult frame indices must be in [0, {frame_count - 1}]")
    target = min(requested_count, frame_count)
    if len(difficult) > target:
        raise ValueError("unique difficult frame count exceeds the requested pack size")

    if target == 1:
        evenly_spaced = [0]
    else:
        evenly_spaced = [
            round(position * (frame_count - 1) / (target - 1))
            for position in range(target)
        ]
    selected = set(difficult)
    for index in evenly_spaced:
        if len(selected) == target:
            break
        selected.add(index)
    # Rounding can collide only in defensive/nonstandard inputs. Fill gaps
    # deterministically rather than returning fewer frames than requested.
    for index in range(frame_count):
        if len(selected) == target:
            break
        selected.add(index)
    return tuple(sorted(selected))


def create_annotation_pack(
    source: str | Path,
    output_dir: str | Path,
    *,
    count: int,
    difficult_indices: Sequence[int] = (),
) -> Path:
    """Write sampled JPEGs and a manifest with empty annotation lists."""
    try:
        import cv2
    except ImportError as error:  # pragma: no cover - environment dependent
        raise RuntimeError("OpenCV is required to create an annotation pack") from error

    source_path = Path(source)
    if not source_path.is_file():
        raise FileNotFoundError(f"Video not found: {source_path}")
    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Cannot open video: {source_path}")
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if frame_count < 1 or fps <= 0 or width < 1 or height < 1:
            raise ValueError("Video metadata is incomplete or invalid")
        indices = select_frame_indices(frame_count, count, difficult_indices)
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        frames: list[dict[str, object]] = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            readable, image = capture.read()
            if not readable or image is None:
                raise ValueError(f"Cannot decode requested frame {index}")
            actual_height, actual_width = image.shape[:2]
            filename = f"frame_{index:06d}.jpg"
            if not cv2.imwrite(str(destination / filename), image):
                raise OSError(f"Cannot write JPEG for frame {index}")
            frames.append(
                {
                    "file": filename,
                    "source_id": source_path.name,
                    "frame_index": index,
                    "timestamp_s": index / fps,
                    "width": int(actual_width),
                    "height": int(actual_height),
                    "annotations": [],
                }
            )
    finally:
        capture.release()

    manifest_path = destination / "manifest.json"
    manifest = {
        "schema_version": 1,
        "source_id": source_path.name,
        "source_frame_count": frame_count,
        "source_fps": fps,
        "frames": frames,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="local video to sample")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True, help="maximum number of frames")
    parser.add_argument(
        "--difficult-frame",
        type=int,
        action="append",
        default=[],
        help="zero-based frame index to include; repeat as needed",
    )
    args = parser.parse_args()
    try:
        manifest = create_annotation_pack(
            args.source,
            args.output_dir,
            count=args.count,
            difficult_indices=args.difficult_frame,
        )
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(f"manifest={manifest}")


if __name__ == "__main__":
    main()
