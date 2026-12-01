from __future__ import annotations

import cv2
import numpy as np
import pytest

from field.line_detection import (
    LineDetectionSettings,
    LineSegment,
    _candidate_intersections,
    detect_pitch_geometry,
)


def test_detects_line_and_intersection_candidates_on_synthetic_pitch():
    frame = np.full((360, 640, 3), (30, 130, 30), dtype=np.uint8)
    cv2.rectangle(frame, (50, 40), (590, 320), (255, 255, 255), 5)
    cv2.line(frame, (320, 40), (320, 320), (255, 255, 255), 5)

    result = detect_pitch_geometry(
        frame,
        LineDetectionSettings(min_line_length_px=80, hough_threshold=50),
    )

    assert result.status == "candidate_only"
    assert result.frame_width == 640
    assert result.frame_height == 360
    assert len(result.line_segments) >= 5
    assert len(result.intersections) >= 4


def test_parallel_segments_do_not_create_keypoint_candidate():
    result = _candidate_intersections(
        (
            LineSegment((0, 0), (100, 0)),
            LineSegment((0, 10), (100, 10)),
        ),
        LineDetectionSettings(),
    )

    assert result == ()


def test_invalid_frame_is_rejected():
    with pytest.raises(ValueError, match="image array"):
        detect_pitch_geometry(None)
