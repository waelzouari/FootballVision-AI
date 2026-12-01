import json

import pytest

from evaluation.annotation_ui import save_manifest_atomic, validate_manifest


def _pack(tmp_path):
    (tmp_path / "frame.jpg").write_bytes(b"jpeg")
    manifest = {
        "schema_version": 1,
        "source_id": "clip.mp4",
        "frames": [{
            "file": "frame.jpg", "frame_index": 1, "timestamp_s": 0.04,
            "width": 100, "height": 80, "annotations": [],
        }],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def test_valid_annotation_saves_atomically_and_preserves_backup(tmp_path):
    manifest = _pack(tmp_path)
    manifest["frames"][0]["annotations"] = [{
        "object_class": "player", "bbox_xyxy": [1, 2, 20, 30], "ignore": False,
        "track_id": 7, "team": "A",
    }]
    save_manifest_atomic(tmp_path, manifest)
    assert json.loads((tmp_path / "manifest.json").read_text())["frames"][0]["annotations"]
    assert (tmp_path / "manifest.backup.json").is_file()


@pytest.mark.parametrize("annotation", [
    {"object_class":"ball","bbox_xyxy":[1,2,20,30],"ignore":False,"track_id":None,"team":"A"},
    {"object_class":"player","bbox_xyxy":[20,2,1,30],"ignore":False,"track_id":None,"team":"A"},
    {"object_class":"coach","bbox_xyxy":[1,2,20,30],"ignore":False,"track_id":None,"team":"unknown"},
])
def test_invalid_annotations_are_rejected(tmp_path, annotation):
    manifest = _pack(tmp_path)
    manifest["frames"][0]["annotations"] = [annotation]
    with pytest.raises(ValueError):
        validate_manifest(manifest, tmp_path)
