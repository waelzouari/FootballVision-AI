"""Dependency-free dashboard summaries for the P0 analysis pipeline.

This module deliberately accepts already-produced :class:`GameState` values.
It does not infer a ball location or a team assignment when the pipeline has
not observed one.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from math import ceil
from statistics import fmean
from typing import Sequence

from contracts.schemas import (
    BallVisibility,
    CalibrationState,
    EventCandidate,
    GameState,
    ObjectType,
    Team,
)


@dataclass(frozen=True)
class PipelineMetrics:
    """Measured processing timings supplied by the pipeline."""

    frames_processed: int
    elapsed_s: float
    latencies_ms: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.frames_processed < 0:
            raise ValueError("frames_processed must be non-negative")
        if self.elapsed_s < 0:
            raise ValueError("elapsed_s must be non-negative")
        if any(latency < 0 for latency in self.latencies_ms):
            raise ValueError("latencies_ms must contain non-negative values")

    @property
    def fps(self) -> float | None:
        """Processing rate, or ``None`` when no duration was measured."""
        if self.elapsed_s == 0:
            return None
        return self.frames_processed / self.elapsed_s

    @property
    def mean_latency_ms(self) -> float | None:
        return fmean(self.latencies_ms) if self.latencies_ms else None

    @property
    def p95_latency_ms(self) -> float | None:
        if not self.latencies_ms:
            return None
        ordered = sorted(self.latencies_ms)
        return ordered[ceil(0.95 * len(ordered)) - 1]


@dataclass(frozen=True)
class DashboardSnapshot:
    """A display-ready view of the most recent observed game state."""

    timestamp_s: float | None
    player_count: int
    referee_count: int
    team_a_count: int
    team_b_count: int
    team_unknown_count: int
    ball_visibility: BallVisibility | None
    metrics: PipelineMetrics


def build_snapshot(
    states: Sequence[GameState], metrics: PipelineMetrics
) -> DashboardSnapshot:
    """Build a snapshot from the latest state without filling unknown values."""
    if not states:
        return DashboardSnapshot(
            timestamp_s=None,
            player_count=0,
            referee_count=0,
            team_a_count=0,
            team_b_count=0,
            team_unknown_count=0,
            ball_visibility=None,
            metrics=metrics,
        )

    latest = states[-1]
    players = [obj for obj in latest.objects if obj.object_type is ObjectType.PLAYER]
    referees = [obj for obj in latest.objects if obj.object_type is ObjectType.REFEREE]
    return DashboardSnapshot(
        timestamp_s=latest.timestamp_s,
        player_count=len(players),
        referee_count=len(referees),
        team_a_count=sum(player.team is Team.A for player in players),
        team_b_count=sum(player.team is Team.B for player in players),
        team_unknown_count=sum(player.team is Team.UNKNOWN for player in players),
        ball_visibility=latest.ball.visibility,
        metrics=metrics,
    )


def render_text(snapshot: DashboardSnapshot) -> str:
    """Render a compact, dependency-free status panel."""
    fps = "unmeasured" if snapshot.metrics.fps is None else f"{snapshot.metrics.fps:.2f}"
    latency = (
        "unmeasured"
        if snapshot.metrics.mean_latency_ms is None
        else f"{snapshot.metrics.mean_latency_ms:.2f} ms"
    )
    timestamp = "unavailable" if snapshot.timestamp_s is None else f"{snapshot.timestamp_s:.3f} s"
    ball = "unknown" if snapshot.ball_visibility is None else snapshot.ball_visibility.value
    return "\n".join(
        (
            f"Timestamp: {timestamp}",
            f"Players: {snapshot.player_count} (A={snapshot.team_a_count}, B={snapshot.team_b_count}, unknown={snapshot.team_unknown_count})",
            f"Referees: {snapshot.referee_count}",
            f"Ball: {ball}",
            f"FPS: {fps}",
            f"Latency mean: {latency}",
        )
    )


def render_html(
    states: Sequence[GameState],
    metrics: PipelineMetrics,
    *,
    source_video: str,
    annotated_video: str,
    calibration: CalibrationState,
    events: Sequence[EventCandidate] = (),
) -> str:
    """Render a self-contained results page referencing the local MP4."""
    observations = [item for state in states for item in state.objects]
    players = [item for item in observations if item.object_type is ObjectType.PLAYER]
    referees = [item for item in observations if item.object_type is ObjectType.REFEREE]
    player_ids = {item.track_id for item in players}
    visible_ball_frames = sum(
        state.ball.visibility is BallVisibility.VISIBLE for state in states
    )
    fps = "unmeasured" if metrics.fps is None else f"{metrics.fps:.2f}"
    latency = (
        "unmeasured"
        if metrics.mean_latency_ms is None
        else f"{metrics.mean_latency_ms:.1f} ms"
    )
    calibration_label = (
        f"validated ({calibration.reprojection_error_m:.3f} m RMS)"
        if calibration.validated and calibration.reprojection_error_m is not None
        else calibration.status.value
    )
    event_rows = "".join(
        "<tr>"
        f"<td>{escape(event.event_type)}</td>"
        f"<td>{event.timestamp_s:.2f}s</td>"
        f"<td>{escape(event.status.value)}</td>"
        f"<td>{event.confidence:.2f}</td>"
        "</tr>"
        for event in events
    ) or '<tr><td colspan="4">No event candidates emitted.</td></tr>'
    limitations = (
        "Metric positions and direction-dependent events are disabled until calibration is validated."
        if not calibration.validated
        else "Events remain candidates and are not official referee decisions."
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FootballVision — {escape(source_video)}</title>
<style>
:root{{color-scheme:dark;font-family:Inter,Segoe UI,sans-serif;background:#07120d;color:#edf7f0}}
body{{max-width:1200px;margin:auto;padding:28px}}h1{{margin-bottom:4px}}.muted{{color:#9bb3a4}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:24px 0}}
.card{{background:#10241a;border:1px solid #28543a;border-radius:12px;padding:16px}}.value{{font-size:1.6rem;font-weight:700}}
video{{width:100%;border-radius:12px;background:#000}}table{{width:100%;border-collapse:collapse;margin-top:12px}}
th,td{{text-align:left;padding:10px;border-bottom:1px solid #28543a}}.warning{{background:#33280e;border-left:4px solid #f1c75b;padding:14px;margin-top:20px}}
</style></head><body>
<h1>FootballVision analysis</h1><div class="muted">Source: {escape(source_video)}</div>
<div class="grid">
<div class="card"><div class="muted">Frames</div><div class="value">{metrics.frames_processed}</div></div>
<div class="card"><div class="muted">Processing FPS</div><div class="value">{fps}</div></div>
<div class="card"><div class="muted">Mean latency</div><div class="value">{latency}</div></div>
<div class="card"><div class="muted">Player observations</div><div class="value">{len(players)}</div></div>
<div class="card"><div class="muted">Unique player IDs</div><div class="value">{len(player_ids)}</div></div>
<div class="card"><div class="muted">Referee observations</div><div class="value">{len(referees)}</div></div>
<div class="card"><div class="muted">Ball-visible frames</div><div class="value">{visible_ball_frames}</div></div>
<div class="card"><div class="muted">Calibration</div><div class="value">{escape(calibration_label)}</div></div>
</div>
<video controls preload="metadata" src="{escape(annotated_video)}"></video>
<h2>Event candidates</h2><table><thead><tr><th>Type</th><th>Time</th><th>Status</th><th>Confidence</th></tr></thead><tbody>{event_rows}</tbody></table>
<div class="warning"><strong>Limitations:</strong> {escape(limitations)} Accuracy is unmeasured without frozen manual labels.</div>
</body></html>"""
