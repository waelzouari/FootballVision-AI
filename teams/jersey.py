"""Conservative, calibration-driven jersey colour classification."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable
from math import sqrt
from typing import Any, Literal, TypeAlias

from contracts.schemas import ObjectType, Team

Color: TypeAlias = tuple[float, float, float]
ColorExtractor: TypeAlias = Callable[[Any], Color | None]


def _tuple_extractor(crop: Any) -> Color | None:
    """Accept an RGB triple for lightweight integrations and tests only."""
    if not isinstance(crop, tuple) or len(crop) != 3:
        return None
    if not all(isinstance(value, (int, float)) for value in crop):
        return None
    return (float(crop[0]), float(crop[1]), float(crop[2]))


def extract_jersey_crop(
    frame: Any,
    xyxy: tuple[float, float, float, float],
    *,
    upper_body_fraction: float = 0.55,
) -> Any | None:
    """Return a bounds-checked upper-body crop from an observed player box.

    The input frame is expected to be an OpenCV-style HWC array.  Invalid,
    off-screen, or too-small boxes return ``None`` rather than a fabricated
    crop.  The crop starts below the head to reduce face/grass contamination.
    """
    if not 0 < upper_body_fraction <= 1:
        raise ValueError("upper_body_fraction must be in (0, 1]")
    shape = getattr(frame, "shape", None)
    if not isinstance(shape, tuple) or len(shape) < 3 or shape[2] < 3:
        return None
    try:
        left, top, right, bottom = (float(value) for value in xyxy)
    except (TypeError, ValueError):
        return None
    if not left < right or not top < bottom:
        return None
    frame_height, frame_width = int(shape[0]), int(shape[1])
    x1, x2 = max(0, int(left)), min(frame_width, int(-(-right // 1)))
    y1, y2 = max(0, int(top)), min(frame_height, int(-(-bottom // 1)))
    if x2 - x1 < 2 or y2 - y1 < 3:
        return None
    height = y2 - y1
    width = x2 - x1
    horizontal_inset = int(width * 0.20)
    if width - 2 * horizontal_inset >= 2:
        x1 += horizontal_inset
        x2 -= horizontal_inset
    jersey_top = y1 + max(1, int(height * 0.18))
    jersey_bottom = min(y2, jersey_top + max(1, int(height * upper_body_fraction)))
    if jersey_bottom <= jersey_top:
        return None
    return frame[jersey_top:jersey_bottom, x1:x2, :3]


def dominant_color(
    crop: Any, *, color_order: Literal["BGR", "RGB"] = "BGR"
) -> Color | None:
    """Return the mean jersey colour as an RGB triple, if a crop is valid."""
    if color_order not in {"BGR", "RGB"}:
        raise ValueError("color_order must be BGR or RGB")
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - environment dependent
        return None
    array = np.asarray(crop)
    if array.ndim != 3 or array.shape[0] == 0 or array.shape[1] == 0 or array.shape[2] < 3:
        return None
    values = array[..., :3].reshape(-1, 3)
    if not np.isfinite(values).all():
        return None
    channels = tuple(float(value) for value in np.median(values, axis=0))
    return channels[::-1] if color_order == "BGR" else channels


def _default_extractor(crop: Any) -> Color | None:
    return _tuple_extractor(crop) or dominant_color(crop)


def _distance(left: Color, right: Color) -> float:
    return sqrt(sum((a - b) ** 2 for a, b in zip(left, right, strict=True)))


def _cluster_colors(
    colors: list[Color], cluster_count: int
) -> tuple[list[Color] | None, list[list[Color]] | None]:
    if len(colors) < cluster_count:
        return (None, None)
    centers = [colors[0]]
    while len(centers) < cluster_count:
        candidate = max(
            colors,
            key=lambda color: min(_distance(color, center) for center in centers),
        )
        if min(_distance(candidate, center) for center in centers) <= 1e-6:
            return (None, None)
        centers.append(candidate)
    clusters: list[list[Color]] = []
    for _ in range(12):
        clusters = [[] for _ in centers]
        for color in colors:
            index = min(
                range(len(centers)),
                key=lambda candidate_index: _distance(color, centers[candidate_index]),
            )
            clusters[index].append(color)
        if any(not cluster for cluster in clusters):
            return (None, None)
        centers = [
            tuple(
                sum(color[channel] for color in cluster) / len(cluster)
                for channel in range(3)
            )
            for cluster in clusters
        ]
    return (centers, clusters)


class JerseyTeamClassifier:
    """Assign ``A``/``B`` only after two distinguishable jersey colours exist.

    A production colour extractor can be supplied by the caller. This class never
    guesses a team for absent colours, colours too far from calibration, or a tie.
    """

    def __init__(
        self,
        color_extractor: ColorExtractor | None = None,
        *,
        max_distance: float = 80.0,
        ambiguity_margin: float = 5.0,
        min_calibration_samples: int = 2,
        min_brightness: float = 0.0,
        referee_max_brightness: float | None = None,
        learn_referee_cluster: bool = False,
        referee_reference_color: Color | None = None,
        referee_color_distance: float = 45.0,
    ) -> None:
        if (
            max_distance <= 0
            or ambiguity_margin < 0
            or min_calibration_samples < 2
            or not 0 <= min_brightness <= 255
            or (
                referee_max_brightness is not None
                and not 0 <= referee_max_brightness <= 255
            )
            or referee_color_distance <= 0
        ):
            raise ValueError("Colour thresholds must be non-negative and max_distance positive")
        self._extract = color_extractor or _default_extractor
        self._max_distance = max_distance
        self._ambiguity_margin = ambiguity_margin
        self._min_calibration_samples = min_calibration_samples
        self._min_brightness = min_brightness
        self._referee_max_brightness = referee_max_brightness
        self._learn_referee_cluster = learn_referee_cluster
        self._referee_reference_color = referee_reference_color
        self._referee_color_distance = referee_color_distance
        self._calibration_colors: list[Color] = []
        self._team_a: Color | None = None
        self._team_b: Color | None = None
        self._referee: Color | None = None

    @property
    def calibrated(self) -> bool:
        return self._team_a is not None and self._team_b is not None

    def calibrate(self, crops: Iterable[Any]) -> bool:
        """Record the first two distinct observable jersey colours as teams A/B."""
        self._calibration_colors.extend(
            color
            for crop in crops
            if (color := self._extract(crop)) is not None
            and max(color) >= self._min_brightness
            and not self._matches_referee_reference(color)
        )
        colors = self._calibration_colors
        if len(colors) < self._min_calibration_samples:
            return False
        cluster_count = 3 if self._learn_referee_cluster else 2
        centers, clusters = _cluster_colors(colors, cluster_count)
        if centers is None or clusters is None:
            return False
        ranked = sorted(
            zip(centers, clusters, strict=True),
            key=lambda item: len(item[1]),
            reverse=True,
        )
        self._team_a, self._team_b = ranked[0][0], ranked[1][0]
        self._referee = ranked[2][0] if self._learn_referee_cluster else None
        return True

    def classify(self, crop: Any) -> Team:
        color = self._extract(crop)
        return self._classify_color(color)

    def classify_appearance(
        self, crop: Any
    ) -> tuple[ObjectType, Team, Color | None]:
        """Return observed clothing colour with a conservative role label."""
        color = self._extract(crop)
        if color is None:
            return (ObjectType.PLAYER, Team.UNKNOWN, None)
        if (
            self._referee_max_brightness is not None
            and max(color) <= self._referee_max_brightness
        ):
            return (ObjectType.REFEREE, Team.UNKNOWN, color)
        if self._matches_referee_reference(color):
            return (ObjectType.REFEREE, Team.UNKNOWN, color)
        if self._referee is not None:
            distances = (
                _distance(color, self._team_a),
                _distance(color, self._team_b),
                _distance(color, self._referee),
            )
            if distances[2] == min(distances) and distances[2] <= self._max_distance:
                return (ObjectType.REFEREE, Team.UNKNOWN, color)
        return (ObjectType.PLAYER, self._classify_color(color), color)

    def _matches_referee_reference(self, color: Color) -> bool:
        return (
            self._referee_reference_color is not None
            and _distance(color, self._referee_reference_color)
            <= self._referee_color_distance
        )

    def _classify_color(self, color: Color | None) -> Team:
        if color is None or max(color) < self._min_brightness or not self.calibrated:
            return Team.UNKNOWN
        assert self._team_a is not None and self._team_b is not None
        distance_a = _distance(color, self._team_a)
        distance_b = _distance(color, self._team_b)
        if min(distance_a, distance_b) > self._max_distance:
            return Team.UNKNOWN
        if abs(distance_a - distance_b) <= self._ambiguity_margin:
            return Team.UNKNOWN
        return Team.A if distance_a < distance_b else Team.B

    def classify_many(self, crops: Iterable[Any]) -> tuple[Team, ...]:
        return tuple(self.classify(crop) for crop in crops)


class TemporalTeamSmoother:
    """Conservative per-track smoothing for already-classified player crops."""

    def __init__(
        self,
        *,
        window_size: int = 5,
        min_observations: int = 2,
        switch_observations: int | None = None,
    ) -> None:
        switch = switch_observations or min_observations
        if (
            window_size < 1
            or not 1 <= min_observations <= window_size
            or not min_observations <= switch <= window_size
        ):
            raise ValueError("min_observations must be between 1 and window_size")
        self._window_size = window_size
        self._min_observations = min_observations
        self._switch_observations = switch
        self._history: dict[int, deque[Team]] = {}
        self._stable: dict[int, Team] = {}

    def update(self, track_id: int, candidate: Team) -> Team:
        """Return a stable A/B label only after an unambiguous local majority."""
        if candidate is Team.UNKNOWN:
            return self._stable.get(track_id, Team.UNKNOWN)
        history = self._history.setdefault(track_id, deque(maxlen=self._window_size))
        history.append(candidate)
        counts = {team: sum(value is team for value in history) for team in (Team.A, Team.B)}
        stable = self._stable.get(track_id)
        best_count = max(counts.values())
        if best_count < self._min_observations or counts[Team.A] == counts[Team.B]:
            return stable or Team.UNKNOWN
        winner = Team.A if counts[Team.A] > counts[Team.B] else Team.B
        if stable is None or winner is stable or best_count >= self._switch_observations:
            self._stable[track_id] = winner
        return self._stable.get(track_id, Team.UNKNOWN)


class TemporalRoleSmoother:
    """Require repeated clothing evidence before labelling a referee."""

    def __init__(
        self,
        *,
        window_size: int = 7,
        min_observations: int = 4,
        switch_observations: int | None = None,
    ) -> None:
        switch = switch_observations or min_observations
        if (
            window_size < 1
            or not 1 <= min_observations <= window_size
            or not min_observations <= switch <= window_size
        ):
            raise ValueError("role smoothing settings are invalid")
        self._window_size = window_size
        self._minimum = min_observations
        self._switch = switch
        self._history: dict[int, deque[ObjectType]] = {}
        self._stable: dict[int, ObjectType] = {}

    def update(self, track_id: int, candidate: ObjectType) -> ObjectType:
        history = self._history.setdefault(track_id, deque(maxlen=self._window_size))
        history.append(candidate)
        roles = (ObjectType.PLAYER, ObjectType.REFEREE, ObjectType.COACH)
        counts = {role: sum(value is role for value in history) for role in roles}
        best_count = max(counts.values())
        winners = [role for role, count in counts.items() if count == best_count]
        if best_count >= self._minimum and len(winners) == 1:
            stable = self._stable.get(track_id)
            if stable is None or winners[0] is stable or best_count >= self._switch:
                self._stable[track_id] = winners[0]
        return self._stable.get(track_id, ObjectType.PLAYER)
