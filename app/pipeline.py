"""Executable pipeline for a locally supplied YOLO model and MP4 source."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import fmean

from contracts.schemas import BallState, CalibrationState, Detection, GameState, ObjectType, Team, TrackedObject
from detection.yolo import YoloDetector
from ingestion.video import OpenCVVideoReader
from teams.jersey import (
    JerseyTeamClassifier,
    TemporalRoleSmoother,
    TemporalTeamSmoother,
    extract_jersey_crop,
)
from tracking.bytetrack import ByteTrackPlayerTracker, ByteTrackSettings
from tracking.simple import BallTracker
from field.calibration import PitchCalibration
from field.boundary import (
    PitchBoundary,
    TemporalPitchBoundarySmoother,
    detect_pitch_boundary,
)
from field.config import load_pitch_calibration
from field.line_detection import PitchGeometryCandidates, detect_pitch_geometry
from field.pitch_view import write_pitch_view
from events.ball_actions import detect_ball_action_candidates
from events.discipline import detect_contact_candidates
from events.goal_line import detect_goal_line_candidates
from events.offside import detect_offside_candidates

from .dashboard import PipelineMetrics, build_snapshot, render_html, render_text
from .exports import AnnotatedVideoWriter, export_observations_csv


@dataclass(frozen=True)
class PipelineConfig:
    source: Path
    model_path: Path
    output_dir: Path
    confidence_threshold: float = 0.15
    ball_confidence_threshold: float = 0.05
    image_size: int = 960
    device: str | None = None
    max_frames: int | None = None
    calibration_path: Path | None = None
    detect_pitch_geometry_candidates: bool = False
    team_a_attack_direction: int | None = None
    person_exclusion_zones: tuple[tuple[float, float, float, float], ...] = ()
    include_coaches: bool = False
    draw_pitch_boundary: bool = False
    max_ball_box_fraction: float = 0.025

    def __post_init__(self) -> None:
        if not self.source.is_file():
            raise FileNotFoundError(f"Video not found: {self.source}")
        if not self.model_path.is_file():
            raise FileNotFoundError(f"YOLO weights not found: {self.model_path}")
        if not 0 <= self.confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be in [0, 1]")
        if not 0 <= self.ball_confidence_threshold <= 1:
            raise ValueError("ball_confidence_threshold must be in [0, 1]")
        if self.image_size < 32:
            raise ValueError("image_size must be at least 32")
        if self.max_frames is not None and self.max_frames < 1:
            raise ValueError("max_frames must be positive when supplied")
        if self.calibration_path is not None and not self.calibration_path.is_file():
            raise FileNotFoundError(f"Calibration file not found: {self.calibration_path}")
        if self.team_a_attack_direction not in (None, -1, 1):
            raise ValueError("team_a_attack_direction must be -1, 1 or None")
        if any(
            not (0 <= left < right <= 1 and 0 <= top < bottom <= 1)
            for left, top, right, bottom in self.person_exclusion_zones
        ):
            raise ValueError("person exclusion zones must be normalized xyxy boxes")
        if not 0 < self.max_ball_box_fraction <= 1:
            raise ValueError("max_ball_box_fraction must be in (0, 1]")


@dataclass(frozen=True)
class PipelineRun:
    source: str
    frames_processed: int
    elapsed_s: float
    fps: float | None
    mean_latency_ms: float | None
    p95_latency_ms: float | None
    player_observations: int
    ball_observations: int
    ball_visible_frames: int
    annotated_video: str
    observations_csv: str
    model_path: str
    model_classes: tuple[str, ...]
    calibration_status: str
    calibration_reprojection_error_m: float | None
    calibration_reason: str | None
    pitch_view: str | None
    pitch_geometry_candidates: str | None
    pitch_line_count: int
    pitch_intersection_count: int
    pitch_boundary: str | None
    event_log: str
    event_candidate_count: int
    dashboard_html: str


def run_pipeline(config: PipelineConfig) -> PipelineRun:
    """Process each decoded frame and export only actual observed results."""
    reader = OpenCVVideoReader(config.source)
    info = reader.info()
    detector = YoloDetector(
        config.model_path,
        confidence_threshold=config.confidence_threshold,
        class_confidence_thresholds={
            ObjectType.BALL: config.ball_confidence_threshold,
        },
        image_size=config.image_size,
        device=config.device,
    )
    player_tracker = ByteTrackPlayerTracker(
        settings=ByteTrackSettings(
            track_high_thresh=max(config.confidence_threshold, 0.30),
            track_low_thresh=min(0.10, config.confidence_threshold),
            new_track_thresh=max(config.confidence_threshold, 0.30),
            track_buffer=50,
            match_thresh=0.90,
        )
    )
    ball_tracker = BallTracker()
    calibration = (
        load_pitch_calibration(config.calibration_path)
        if config.calibration_path is not None
        else PitchCalibration(CalibrationState())
    )
    classifier = JerseyTeamClassifier(
        max_distance=95.0,
        ambiguity_margin=8.0,
        min_calibration_samples=20,
        min_brightness=20.0,
        referee_reference_color=(145.0, 65.0, 80.0),
        referee_color_distance=50.0,
    )
    smoother = TemporalTeamSmoother(
        window_size=7,
        min_observations=3,
        switch_observations=6,
    )
    role_smoother = TemporalRoleSmoother(
        window_size=7,
        min_observations=4,
        switch_observations=7,
    )
    boundary_smoother = TemporalPitchBoundarySmoother(
        window_size=5,
        max_area_change=0.25,
    )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    annotated_path = config.output_dir / "annotated.mp4"
    csv_path = config.output_dir / "observations.csv"
    states: list[tuple[int, GameState]] = []
    latencies_ms: list[float] = []
    player_observations = ball_observations = ball_visible_frames = 0
    pitch_geometry: PitchGeometryCandidates | None = None
    first_pitch_boundary: PitchBoundary | None = None
    pitch_boundary: PitchBoundary | None = None
    started = time.perf_counter()

    with AnnotatedVideoWriter(
        annotated_path, fps=info.fps, frame_size=(info.width, info.height)
    ) as writer:
        for video_frame in reader.frames():
            if config.max_frames is not None and len(states) >= config.max_frames:
                break
            frame_started = time.perf_counter()
            if config.detect_pitch_geometry_candidates and pitch_geometry is None:
                pitch_geometry = detect_pitch_geometry(video_frame.image)
            if video_frame.packet.frame_index % 10 == 0 or pitch_boundary is None:
                detected_boundary = detect_pitch_boundary(video_frame.image)
                pitch_boundary = boundary_smoother.update(detected_boundary)
            if first_pitch_boundary is None and pitch_boundary is not None:
                first_pitch_boundary = pitch_boundary
            detections = detector.detect(video_frame.image, video_frame.packet.timestamp_s)
            detections = _without_overlay_detections(
                detections,
                frame_width=video_frame.packet.width,
                frame_height=video_frame.packet.height,
                exclusion_zones=config.person_exclusion_zones,
            )
            detections = _without_implausible_ball_boxes(
                detections,
                frame_height=video_frame.packet.height,
                max_box_fraction=config.max_ball_box_fraction,
            )
            players = player_tracker.update(detections)
            players = _with_teams(
                video_frame.image,
                players,
                classifier,
                smoother,
                role_smoother,
                pitch_boundary,
                config.include_coaches,
            )
            ball_state, selected_ball = ball_tracker.update_observation(
                detections, video_frame.packet.timestamp_s
            )
            ball = _observed_ball(selected_ball)
            objects = players + ((ball,) if ball is not None else ())
            objects = tuple(calibration.project_object(_with_pixel_anchor(obj)) for obj in objects)
            state = GameState(
                timestamp_s=video_frame.packet.timestamp_s,
                objects=objects,
                ball=ball_state,
                calibration=calibration.state,
            )
            writer.write_frame(
                video_frame.image,
                objects,
                pitch_polygon=(
                    pitch_boundary.polygon
                    if config.draw_pitch_boundary and pitch_boundary
                    else ()
                ),
            )
            states.append((video_frame.packet.frame_index, state))
            latencies_ms.append((time.perf_counter() - frame_started) * 1000)
            player_observations += len(players)
            ball_observations += int(ball is not None)
            ball_visible_frames += int(ball_state.visibility.value == "visible")

    elapsed_s = time.perf_counter() - started
    export_observations_csv(csv_path, config.source.name, states)
    pitch_geometry_path = None
    if pitch_geometry is not None:
        pitch_geometry_path = config.output_dir / "pitch_geometry.json"
        pitch_geometry_path.write_text(
            json.dumps(asdict(pitch_geometry), indent=2) + "\n",
            encoding="utf-8",
        )
    pitch_boundary_path = None
    if first_pitch_boundary is not None:
        pitch_boundary_path = config.output_dir / "pitch_boundary.json"
        pitch_boundary_path.write_text(
            json.dumps(asdict(first_pitch_boundary), indent=2) + "\n",
            encoding="utf-8",
        )
    pitch_view_path = None
    if calibration.state.validated and states:
        pitch_view_path = write_pitch_view(
            config.output_dir / "pitch_view.png",
            [state for _, state in states],
        )
    state_values = [state for _, state in states]
    attack_directions = None
    if config.team_a_attack_direction is not None:
        attack_directions = {
            Team.A: config.team_a_attack_direction,
            Team.B: -config.team_a_attack_direction,
        }
    event_candidates = list(detect_goal_line_candidates(state_values))
    event_candidates.extend(
        detect_ball_action_candidates(
            state_values,
            attack_directions=attack_directions,
        )
    )
    if attack_directions is not None:
        event_candidates.extend(
            detect_offside_candidates(
                state_values,
                attack_directions=attack_directions,
            )
        )
    event_candidates.extend(detect_contact_candidates(state_values))
    event_candidates.sort(key=lambda event: event.timestamp_s)
    event_log_path = config.output_dir / "events.json"
    event_log_path.write_text(
        json.dumps([asdict(event) for event in event_candidates], indent=2) + "\n",
        encoding="utf-8",
    )
    metrics = PipelineMetrics(
        frames_processed=len(states), elapsed_s=elapsed_s, latencies_ms=tuple(latencies_ms)
    )
    if states:
        (config.output_dir / "dashboard.txt").write_text(
            render_text(build_snapshot([state for _, state in states], metrics)) + "\n",
            encoding="utf-8",
        )
    dashboard_html_path = config.output_dir / "dashboard.html"
    dashboard_html_path.write_text(
        render_html(
            state_values,
            metrics,
            source_video=config.source.name,
            annotated_video=annotated_path.name,
            calibration=calibration.state,
            events=event_candidates,
            observations_csv=csv_path.name,
            event_log=event_log_path.name,
            run_summary="run.json",
        ),
        encoding="utf-8",
    )
    model_classes = _model_classes(detector)
    run = PipelineRun(
        source=str(config.source),
        frames_processed=len(states),
        elapsed_s=elapsed_s,
        fps=metrics.fps,
        mean_latency_ms=metrics.mean_latency_ms,
        p95_latency_ms=metrics.p95_latency_ms,
        player_observations=player_observations,
        ball_observations=ball_observations,
        ball_visible_frames=ball_visible_frames,
        annotated_video=str(annotated_path),
        observations_csv=str(csv_path),
        model_path=str(config.model_path),
        model_classes=model_classes,
        calibration_status=calibration.state.status.value,
        calibration_reprojection_error_m=calibration.state.reprojection_error_m,
        calibration_reason=calibration.state.reason,
        pitch_view=str(pitch_view_path) if pitch_view_path is not None else None,
        pitch_geometry_candidates=(
            str(pitch_geometry_path) if pitch_geometry_path is not None else None
        ),
        pitch_line_count=(len(pitch_geometry.line_segments) if pitch_geometry else 0),
        pitch_intersection_count=(len(pitch_geometry.intersections) if pitch_geometry else 0),
        pitch_boundary=(
            str(pitch_boundary_path) if pitch_boundary_path is not None else None
        ),
        event_log=str(event_log_path),
        event_candidate_count=len(event_candidates),
        dashboard_html=str(dashboard_html_path),
    )
    (config.output_dir / "run.json").write_text(
        json.dumps(asdict(run), indent=2) + "\n", encoding="utf-8"
    )
    return run


def _with_teams(
    frame: object,
    players: tuple[TrackedObject, ...],
    classifier: JerseyTeamClassifier,
    smoother: TemporalTeamSmoother,
    role_smoother: TemporalRoleSmoother,
    pitch_boundary: PitchBoundary | None,
    include_coaches: bool,
) -> tuple[TrackedObject, ...]:
    crops = [extract_jersey_crop(frame, player.xyxy) for player in players]
    if not classifier.calibrated:
        classifier.calibrate(crops)
    labelled: list[TrackedObject] = []
    for player, crop in zip(players, crops, strict=True):
        role_candidate, team_candidate, color = classifier.classify_appearance(crop)
        foot_point = ((player.xyxy[0] + player.xyxy[2]) / 2, player.xyxy[3])
        if (
            pitch_boundary is not None
            and not pitch_boundary.contains(foot_point, tolerance_px=10.0)
            and role_candidate is not ObjectType.REFEREE
        ):
            if not include_coaches:
                continue
            role_candidate = ObjectType.COACH
            team_candidate = Team.UNKNOWN
        role = role_smoother.update(player.track_id, role_candidate)
        team = (
            smoother.update(player.track_id, team_candidate)
            if role is ObjectType.PLAYER
            else Team.UNKNOWN
        )
        rgb = tuple(round(channel) for channel in color) if color is not None else None
        labelled.append(
            replace(player, object_type=role, team=team, kit_color_rgb=rgb)
        )
    return tuple(labelled)


def _observed_ball(observed: Detection | None) -> TrackedObject | None:
    if observed is None:
        return None
    return TrackedObject(
        track_id=0,
        object_type=ObjectType.BALL,
        xyxy=observed.xyxy,
        confidence=observed.confidence,
        timestamp_s=observed.timestamp_s,
        team=Team.UNKNOWN,
    )


def _without_overlay_detections(
    detections: tuple[Detection, ...],
    *,
    frame_width: int,
    frame_height: int,
    exclusion_zones: tuple[tuple[float, float, float, float], ...],
) -> tuple[Detection, ...]:
    """Remove person centres inside explicitly configured broadcast overlays."""
    kept: list[Detection] = []
    for detection in detections:
        if detection.object_type is not ObjectType.PLAYER:
            kept.append(detection)
            continue
        left, top, right, bottom = detection.xyxy
        center = ((left + right) / 2 / frame_width, (top + bottom) / 2 / frame_height)
        excluded = any(
            zone_left <= center[0] <= zone_right
            and zone_top <= center[1] <= zone_bottom
            for zone_left, zone_top, zone_right, zone_bottom in exclusion_zones
        )
        if not excluded:
            kept.append(detection)
    return tuple(kept)


def _without_implausible_ball_boxes(
    detections: tuple[Detection, ...],
    *,
    frame_height: int,
    max_box_fraction: float,
) -> tuple[Detection, ...]:
    """Reject ball boxes too large to be plausible in this camera profile."""
    maximum_dimension = frame_height * max_box_fraction
    return tuple(
        detection
        for detection in detections
        if detection.object_type is not ObjectType.BALL
        or max(
            detection.xyxy[2] - detection.xyxy[0],
            detection.xyxy[3] - detection.xyxy[1],
        )
        <= maximum_dimension
    )


def _with_pixel_anchor(observation: TrackedObject) -> TrackedObject:
    """Attach an anchor derived only from the current observed bounding box."""
    left, top, right, bottom = observation.xyxy
    if observation.object_type is ObjectType.BALL:
        anchor = ((left + right) / 2, (top + bottom) / 2)
    else:
        anchor = ((left + right) / 2, bottom)
    return replace(observation, pixel_position=anchor)


def _model_classes(detector: YoloDetector) -> tuple[str, ...]:
    """Expose labels after the detector's lazy predictor has been initialised."""
    predictor = detector._predictor  # noqa: SLF001 - integration metadata only
    model = getattr(predictor, "_model", None)
    names = getattr(model, "names", {})
    return tuple(str(names[index]) for index in sorted(names)) if isinstance(names, dict) else ()
