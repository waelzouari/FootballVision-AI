"""Render contact sheets for visual QA of an annotation manifest."""

from __future__ import annotations

import json
import math
from pathlib import Path


def render_review_sheets(pack_dir: str | Path) -> tuple[Path, ...]:
    import cv2
    import numpy as np

    pack = Path(pack_dir)
    manifest = json.loads((pack / "manifest.json").read_text(encoding="utf-8"))
    output = pack / "review_sheets"
    output.mkdir(exist_ok=True)
    colors = {"player": (60, 220, 80), "referee": (255, 255, 255), "ball": (0, 220, 255)}
    paths: list[Path] = []
    for page in range(math.ceil(len(manifest["frames"]) / 8)):
        tiles = []
        for frame in manifest["frames"][page * 8 : (page + 1) * 8]:
            image = cv2.imread(str(pack / frame["file"]))
            scale_x, scale_y = 320 / frame["width"], 180 / frame["height"]
            image = cv2.resize(image, (320, 180))
            for annotation in frame["annotations"]:
                left, top, right, bottom = annotation["bbox_xyxy"]
                cv2.rectangle(
                    image,
                    (round(left * scale_x), round(top * scale_y)),
                    (round(right * scale_x), round(bottom * scale_y)),
                    colors[annotation["object_class"]],
                    1,
                )
            provenance = "HUMAN" if frame.get("review_status") == "reviewed_by_user" else "MODEL"
            label = f"frame {frame['frame_index']} | {len(frame['annotations'])} | {provenance}"
            cv2.rectangle(image, (0, 0), (320, 18), (0, 0, 0), -1)
            cv2.putText(image, label, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
            tiles.append(image)
        while len(tiles) < 8:
            tiles.append(np.zeros((180, 320, 3), dtype=np.uint8))
        canvas = np.vstack((np.hstack(tiles[:4]), np.hstack(tiles[4:])))
        path = output / f"sheet_{page + 1}.jpg"
        cv2.imwrite(str(path), canvas)
        paths.append(path)
    return tuple(paths)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack_dir", type=Path)
    args = parser.parse_args()
    for sheet in render_review_sheets(args.pack_dir):
        print(sheet.resolve())
