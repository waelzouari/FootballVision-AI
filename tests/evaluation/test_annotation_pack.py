from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.annotation_pack import create_annotation_pack, select_frame_indices


def test_selection_prioritizes_difficult_frames_and_is_deterministic() -> None:
    selected = select_frame_indices(20, 5, [9, 9, 18])

    assert selected == (0, 5, 9, 10, 18)
    assert select_frame_indices(20, 5, [18, 9]) == selected


@pytest.mark.parametrize(
    ("frame_count", "count", "difficult"),
    [(0, 1, []), (5, 0, []), (5, 2, [-1]), (5, 2, [5]), (5, 1, [1, 2])],
)
def test_selection_rejects_invalid_inputs(
    frame_count: int, count: int, difficult: list[int]
) -> None:
    with pytest.raises(ValueError):
        select_frame_indices(frame_count, count, difficult)


def test_create_pack_writes_real_frames_and_empty_annotations(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    source = tmp_path / "synthetic_fixture.avi"
    writer = cv2.VideoWriter(
        str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (32, 24)
    )
    assert writer.isOpened()
    for index in range(6):
        writer.write(np.full((24, 32, 3), index * 20, dtype=np.uint8))
    writer.release()

    manifest_path = create_annotation_pack(
        source, tmp_path / "pack", count=4, difficult_indices=[2]
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert [frame["frame_index"] for frame in manifest["frames"]] == [0, 2, 3, 5]
    assert all(frame["annotations"] == [] for frame in manifest["frames"])
    assert all(frame["source_id"] == source.name for frame in manifest["frames"])
    assert all(frame["width"] == 32 and frame["height"] == 24 for frame in manifest["frames"])
    assert all((manifest_path.parent / frame["file"]).is_file() for frame in manifest["frames"])
