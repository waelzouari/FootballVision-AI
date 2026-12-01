"""Conservative JSONL export for temporal event candidates."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

from contracts.schemas import EventCandidate, GameState
from events import (
    card_candidate,
    contact_risk_candidate,
    corner_candidate,
    cross_candidate,
    goal_candidate,
    high_pass_candidate,
    pass_candidate,
)


def collect_event_candidates(states: Sequence[GameState]) -> tuple[EventCandidate, ...]:
    """Evaluate only windows adjacent to explicit calibration evidence."""
    candidates: list[EventCandidate] = []
    for previous, current in zip(states, states[1:], strict=False):
        if not (previous.calibration.validated or current.calibration.validated):
            continue
        for evaluator in (
            goal_candidate,
            corner_candidate,
            pass_candidate,
            cross_candidate,
            high_pass_candidate,
        ):
            candidate = evaluator(previous, current)
            if candidate is not None:
                candidates.append(candidate)
    for state in states:
        if not state.calibration.validated:
            continue
        risk = contact_risk_candidate(state)
        if risk is not None:
            candidates.append(risk)
        candidates.append(card_candidate(state))
    return tuple(candidates)


def export_event_candidates_jsonl(
    destination: str | Path, candidates: Iterable[EventCandidate]
) -> Path:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for candidate in candidates:
            handle.write(
                json.dumps(
                    {
                        "event_type": candidate.event_type,
                        "timestamp_s": candidate.timestamp_s,
                        "confidence": candidate.confidence,
                        "status": candidate.status.value,
                        "evidence": list(candidate.evidence),
                    }
                )
                + "\n"
            )
    return path
