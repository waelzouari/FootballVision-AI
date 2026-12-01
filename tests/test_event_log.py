import json

from app.event_log import collect_event_candidates, export_event_candidates_jsonl
from contracts.schemas import (
    BallState,
    BallVisibility,
    CalibrationState,
    CalibrationStatus,
    GameState,
)


def _state(timestamp, *, validated=False):
    calibration = (
        CalibrationState(CalibrationStatus.VALIDATED, 0.2)
        if validated
        else CalibrationState()
    )
    return GameState(timestamp, (), BallState(BallVisibility.LOST), calibration)


def test_collection_skips_fully_uncalibrated_windows_but_records_local_uncertainty():
    candidates = collect_event_candidates(
        (_state(0.0), _state(1.0, validated=True), _state(2.0))
    )

    assert candidates
    assert all(candidate.status.value == "indeterminate" for candidate in candidates)
    assert any(candidate.event_type == "card_candidate" for candidate in candidates)


def test_jsonl_export_is_typed_and_reproducible(tmp_path):
    candidates = collect_event_candidates((_state(0.0), _state(1.0, validated=True)))
    path = export_event_candidates_jsonl(tmp_path / "events.jsonl", candidates)

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows
    assert set(rows[0]) == {"event_type", "timestamp_s", "confidence", "status", "evidence"}
    assert rows[0]["status"] == "indeterminate"
