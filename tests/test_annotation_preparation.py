import json

import cv2
import numpy as np
import pytest

from evaluation.prepare_annotations import prepare_annotation_set, select_frame_indices


def test_select_frame_indices_is_even_and_bounded():
    assert select_frame_indices(10, 4) == (0, 3, 6, 9)
    assert select_frame_indices(3, 10) == (0, 1, 2)
    with pytest.raises(ValueError):
        select_frame_indices(0, 2)


def test_prepare_annotation_set_writes_clean_frames_and_empty_manifest(tmp_path):
    video = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (64, 48)
    )
    for value in range(5):
        writer.write(np.full((48, 64, 3), value * 20, dtype=np.uint8))
    writer.release()

    manifest_path = prepare_annotation_set(video, tmp_path / "labels", sample_count=3)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert [frame["frame_index"] for frame in payload["frames"]] == [0, 2, 4]
    assert all(frame["objects"] == [] for frame in payload["frames"])
    assert all((manifest_path.parent / frame["image_file"]).is_file() for frame in payload["frames"])
