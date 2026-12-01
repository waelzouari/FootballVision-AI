import json

import pytest

from contracts.schemas import CalibrationStatus
from field.profiles import CalibrationProfiles


def _profile(frame_index: int = 12) -> dict[str, object]:
    return {
        "frame_index": frame_index,
        "pixel_points": [[100, 50], [500, 50], [500, 250], [100, 250]],
        "pitch_points_m": [[0, 0], [105, 0], [105, 68], [0, 68]],
        "max_reprojection_error_m": 0.01,
    }


def test_json_profile_loads_and_lookup_is_exact_frame_only(tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"profiles": [_profile()]}), encoding="utf-8")

    profiles = CalibrationProfiles.from_json(path)

    exact = profiles.lookup(12)
    assert exact.state.status is CalibrationStatus.VALIDATED
    assert exact.project((300.0, 150.0)) == pytest.approx((52.5, 34.0))
    assert profiles.lookup(11).state.status is CalibrationStatus.UNVALIDATED
    assert profiles.lookup(13).project((300.0, 150.0)) is None


def test_duplicate_frame_indices_are_rejected():
    with pytest.raises(ValueError, match="Duplicate calibration frame_index: 12"):
        CalibrationProfiles.from_data({"profiles": [_profile(), _profile()]})


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({}, "top-level 'profiles' list"),
        ({"profiles": {}}, "must be a list"),
        ({"profiles": [{**_profile(), "extra": True}]}, "must contain exactly"),
        ({"profiles": [{**_profile(), "frame_index": -1}]}, "nonnegative integer"),
        ({"profiles": [{**_profile(), "pixel_points": [[0, 0, 1]]}]}, "two-number list"),
        ({"profiles": [{**_profile(), "max_reprojection_error_m": True}]}, "must be a number"),
    ],
)
def test_malformed_schema_is_rejected_with_actionable_error(payload, message):
    with pytest.raises(ValueError, match=message):
        CalibrationProfiles.from_data(payload)


def test_malformed_json_reports_location(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text('{"profiles": [', encoding="utf-8")

    with pytest.raises(ValueError, match=r"Malformed calibration JSON.*line 1, column"):
        CalibrationProfiles.from_json(path)


def test_geometrically_invalid_profile_loads_but_remains_gated():
    profile = _profile()
    profile["pixel_points"] = [[0, 0], [1, 1], [2, 2], [3, 3]]

    calibration = CalibrationProfiles.from_data({"profiles": [profile]}).lookup(12)

    assert calibration.state.status is CalibrationStatus.INVALID
    assert calibration.project((1.0, 1.0)) is None


def test_lookup_rejects_invalid_frame_index():
    profiles = CalibrationProfiles.from_data({"profiles": []})

    with pytest.raises(ValueError, match="nonnegative integer"):
        profiles.lookup(-1)
