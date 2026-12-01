import cv2
import numpy as np

from contracts.schemas import CalibrationStatus
from field.profiles import CalibrationProfiles
from field.video_profiles import propagate_video_profiles, write_profiles_json


BASE_PIXELS = ((25.0, 25.0), (95.0, 25.0), (95.0, 75.0), (25.0, 75.0))
PITCH = ((0.0, 0.0), (105.0, 0.0), (105.0, 68.0), (0.0, 68.0))


def _base_frame() -> np.ndarray:
    frame = np.zeros((120, 140), dtype=np.uint8)
    for index, (x, y) in enumerate(BASE_PIXELS):
        center = (int(x), int(y))
        cv2.circle(frame, center, 6, 180 + index * 15, -1)
        cv2.line(frame, (center[0] - 8, center[1]), (center[0] + 8, center[1]), 255, 1)
        cv2.line(frame, (center[0], center[1] - 8), (center[0], center[1] + 8), 255, 1)
    return frame


def _translated_frames() -> list[np.ndarray]:
    base = _base_frame()
    return [
        cv2.warpAffine(base, np.float32([[1, 0, 2 * i], [0, 1, i]]), (140, 120))
        for i in range(5)
    ]


def test_seed_propagates_both_directions_across_successful_range(tmp_path):
    frames = _translated_frames()
    seed_pixels = tuple((x + 4, y + 2) for x, y in BASE_PIXELS)

    records = propagate_video_profiles(
        frames,
        seed_frame_index=2,
        seed_pixel_anchors=seed_pixels,
        pitch_anchors_m=PITCH,
        start_frame=0,
        end_frame=4,
        max_forward_backward_error_px=0.2,
        max_reprojection_error_m=0.05,
    )

    assert [record.frame_index for record in records] == [0, 1, 2, 3, 4]
    for record in records:
        expected = tuple((x + 2 * record.frame_index, y + record.frame_index) for x, y in BASE_PIXELS)
        np.testing.assert_allclose(record.pixel_points, expected, atol=0.06)

    output = tmp_path / "propagated.json"
    write_profiles_json(output, records)
    loaded = CalibrationProfiles.from_json(output)
    assert all(loaded.lookup(index).state.status is CalibrationStatus.VALIDATED for index in range(5))


def test_failure_stops_direction_and_does_not_bridge_later_frame():
    frames = _translated_frames()
    frames[3] = np.zeros_like(frames[3])
    seed_pixels = tuple((x + 2, y + 1) for x, y in BASE_PIXELS)

    records = propagate_video_profiles(
        frames,
        seed_frame_index=1,
        seed_pixel_anchors=seed_pixels,
        pitch_anchors_m=PITCH,
        start_frame=0,
        end_frame=4,
        max_forward_backward_error_px=0.01,
        max_reprojection_error_m=0.05,
    )

    assert [record.frame_index for record in records] == [0, 1, 2]


def test_missing_frame_index_stops_without_bridging_gap():
    sequence = _translated_frames()
    frames = {0: sequence[0], 1: sequence[1], 3: sequence[3]}

    records = propagate_video_profiles(
        frames,
        seed_frame_index=0,
        seed_pixel_anchors=BASE_PIXELS,
        pitch_anchors_m=PITCH,
        start_frame=0,
        end_frame=3,
        max_forward_backward_error_px=0.2,
        max_reprojection_error_m=0.05,
    )

    assert [record.frame_index for record in records] == [0, 1]
