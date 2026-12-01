"""Small OpenCV interface for manual FootballVision ground-truth boxes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


LABEL_KEYS = {
    ord("1"): ("player", "A"),
    ord("2"): ("player", "B"),
    ord("3"): ("player", "unknown"),
    ord("r"): ("referee", "unknown"),
    ord("b"): ("ball", "unknown"),
}


def add_annotation(
    frame: dict[str, Any],
    start: tuple[int, int],
    end: tuple[int, int],
    *,
    object_class: str,
    team: str = "unknown",
    ignore: bool = False,
) -> dict[str, Any]:
    if object_class not in {"player", "referee", "ball"}:
        raise ValueError("unsupported annotation class")
    if team not in {"A", "B", "unknown"}:
        raise ValueError("unsupported team")
    if object_class != "player":
        team = "unknown"
    left, right = sorted((int(start[0]), int(end[0])))
    top, bottom = sorted((int(start[1]), int(end[1])))
    if right - left < 2 or bottom - top < 2:
        raise ValueError("annotation box must be at least 2x2 pixels")
    annotation = {
        "class": object_class,
        "xyxy": [left, top, right, bottom],
        "team": team,
        "ignore": bool(ignore),
    }
    frame.setdefault("objects", []).append(annotation)
    return annotation


def freeze_manifest(path: str | Path) -> None:
    manifest_path = Path(path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames = payload.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("manifest has no frames")
    empty = [frame.get("frame_index") for frame in frames if not frame.get("objects")]
    if empty:
        raise ValueError(f"cannot freeze: frames without annotations: {empty}")
    payload["status"] = "frozen"
    _save(manifest_path, payload)


def annotate_manifest(path: str | Path) -> None:  # pragma: no cover - interactive GUI
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Interactive annotation requires OpenCV") from exc
    manifest_path = Path(path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("status") == "frozen":
        raise ValueError("frozen annotations cannot be edited")
    frames = payload.get("frames", [])
    if not frames:
        raise ValueError("manifest has no frames")
    payload["status"] = "draft"
    state: dict[str, Any] = {
        "index": 0,
        "label": ("player", "A"),
        "ignore": False,
        "drag_start": None,
        "drag_end": None,
    }
    window = "FootballVision annotation"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    def mouse(event: int, x: int, y: int, _flags: int, _parameter: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            state["drag_start"] = (x, y)
            state["drag_end"] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and state["drag_start"] is not None:
            state["drag_end"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and state["drag_start"] is not None:
            try:
                object_class, team = state["label"]
                add_annotation(
                    frames[state["index"]],
                    state["drag_start"],
                    (x, y),
                    object_class=object_class,
                    team=team,
                    ignore=state["ignore"],
                )
            except ValueError:
                pass
            state["drag_start"] = state["drag_end"] = None

    cv2.setMouseCallback(window, mouse)
    try:
        while True:
            frame_entry = frames[state["index"]]
            image_path = manifest_path.parent / frame_entry["image_file"]
            image = cv2.imread(str(image_path))
            if image is None:
                raise RuntimeError(f"Cannot read annotation image: {image_path}")
            _draw_annotations(cv2, image, frame_entry.get("objects", []))
            if state["drag_start"] is not None and state["drag_end"] is not None:
                cv2.rectangle(image, state["drag_start"], state["drag_end"], (0, 255, 255), 2)
            object_class, team = state["label"]
            title = (
                f"frame {state['index'] + 1}/{len(frames)} | {object_class}:{team} "
                f"| ignore={state['ignore']} | 1=A 2=B 3=? r=ref b=ball i=ignore u=undo n/p=frame s=save q=quit"
            )
            cv2.setWindowTitle(window, title)
            cv2.imshow(window, image)
            key = cv2.waitKey(20) & 0xFF
            if key in LABEL_KEYS:
                state["label"] = LABEL_KEYS[key]
            elif key == ord("i"):
                state["ignore"] = not state["ignore"]
            elif key == ord("u") and frame_entry.get("objects"):
                frame_entry["objects"].pop()
            elif key == ord("n"):
                state["index"] = min(len(frames) - 1, state["index"] + 1)
            elif key == ord("p"):
                state["index"] = max(0, state["index"] - 1)
            elif key == ord("s"):
                _save(manifest_path, payload)
            elif key == ord("q") or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        _save(manifest_path, payload)
        cv2.destroyAllWindows()


def _draw_annotations(cv2: Any, image: Any, annotations: list[dict[str, Any]]) -> None:
    colors = {"player": (255, 80, 80), "referee": (255, 255, 255), "ball": (0, 255, 255)}
    for item in annotations:
        left, top, right, bottom = (round(value) for value in item["xyxy"])
        color = (120, 120, 120) if item.get("ignore") else colors[item["class"]]
        label = item["class"]
        if item["class"] == "player":
            label += f":{item.get('team', 'unknown')}"
        if item.get("ignore"):
            label += ":ignore"
        cv2.rectangle(image, (left, top), (right, bottom), color, 2)
        cv2.putText(image, label, (left, max(12, top - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def _save(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Manually annotate FootballVision frames.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--freeze", action="store_true", help="validate and freeze completed labels")
    args = parser.parse_args()
    if args.freeze:
        freeze_manifest(args.manifest)
        print(f"frozen_manifest={args.manifest}")
    else:
        annotate_manifest(args.manifest)


if __name__ == "__main__":
    main()
