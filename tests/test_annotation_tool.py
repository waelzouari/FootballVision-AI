import json

import pytest

from evaluation.annotate import add_annotation, freeze_manifest


def test_add_annotation_normalizes_box_and_non_player_team():
    frame = {"frame_index": 0, "objects": []}

    player = add_annotation(frame, (20, 30), (10, 5), object_class="player", team="B")
    referee = add_annotation(frame, (1, 2), (5, 8), object_class="referee", team="A")

    assert player["xyxy"] == [10, 5, 20, 30]
    assert player["team"] == "B"
    assert referee["team"] == "unknown"


def test_freeze_requires_every_frame_to_have_annotations(tmp_path):
    path = tmp_path / "annotations.json"
    payload = {"status": "draft", "frames": [
        {"frame_index": 0, "objects": [{"class": "ball", "xyxy": [1, 1, 3, 3]}]},
        {"frame_index": 1, "objects": []},
    ]}
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="frames without annotations"):
        freeze_manifest(path)

    payload["frames"][1]["objects"] = [{"class": "player", "xyxy": [1, 1, 4, 5]}]
    path.write_text(json.dumps(payload), encoding="utf-8")
    freeze_manifest(path)
    assert json.loads(path.read_text(encoding="utf-8"))["status"] == "frozen"
