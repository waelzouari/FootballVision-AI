from __future__ import annotations

import cv2
import numpy as np

from field.boundary import PitchBoundary, TemporalPitchBoundarySmoother, detect_pitch_boundary


def test_detects_green_playing_surface_and_classifies_points():
    frame = np.zeros((240, 400, 3), dtype=np.uint8)
    polygon = np.array([[30, 60], [370, 60], [399, 230], [0, 230]], dtype=np.int32)
    cv2.fillPoly(frame, [polygon], (35, 130, 35))

    boundary = detect_pitch_boundary(frame)

    assert boundary is not None
    assert boundary.area_fraction > 0.5
    assert boundary.contains((200, 150))
    assert not boundary.contains((200, 20), tolerance_px=0)


def test_returns_unknown_when_green_region_is_too_small():
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    cv2.rectangle(frame, (0, 180), (20, 199), (35, 130, 35), -1)

    assert detect_pitch_boundary(frame) is None


def test_temporal_boundary_uses_median_and_rejects_area_outlier():
    smoother = TemporalPitchBoundarySmoother(window_size=3, max_area_change=0.25)
    first = PitchBoundary(((0, 10), (100, 10), (100, 90), (0, 90)), 100, 100, 0.80)
    second = PitchBoundary(((0, 12), (100, 12), (100, 88), (0, 88)), 100, 100, 0.76)
    outlier = PitchBoundary(((0, 40), (100, 40), (100, 60), (0, 60)), 100, 100, 0.20)

    assert smoother.update(first) == first
    smoothed = smoother.update(second)
    assert smoothed is not None
    assert smoothed.polygon[0][1] == 11
    rejected = smoother.update(outlier)
    assert rejected == smoothed
