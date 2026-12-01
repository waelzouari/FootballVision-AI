import numpy as np

from contracts.schemas import Team
from teams.jersey import (
    JerseyTeamClassifier,
    TemporalTeamSmoother,
    TemporalRoleSmoother,
    dominant_color,
    extract_jersey_crop,
)


def test_extract_jersey_crop_clamps_to_frame_and_uses_upper_body():
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    frame[3:12, 0:10] = (10, 20, 200)  # BGR red jersey region

    crop = extract_jersey_crop(frame, (-4, 0, 10, 18))

    assert crop is not None
    assert crop.shape[1] == 6
    assert dominant_color(crop) == (200.0, 20.0, 10.0)
    assert extract_jersey_crop(frame, (7, 2, 7, 10)) is None


def test_ndarray_crops_calibrate_and_keep_missing_colours_unknown():
    red_bgr = np.full((4, 4, 3), (5, 15, 210), dtype=np.uint8)
    blue_bgr = np.full((4, 4, 3), (210, 15, 5), dtype=np.uint8)
    classifier = JerseyTeamClassifier(max_distance=30, ambiguity_margin=2)

    assert classifier.calibrate((red_bgr, blue_bgr))
    assert classifier.classify(red_bgr) is Team.A
    assert classifier.classify(blue_bgr) is Team.B
    assert classifier.classify(None) is Team.UNKNOWN


def test_temporal_smoother_requires_evidence_then_retains_stable_label():
    smoother = TemporalTeamSmoother(window_size=3, min_observations=2)

    assert smoother.update(7, Team.A) is Team.UNKNOWN
    assert smoother.update(7, Team.A) is Team.A
    assert smoother.update(7, Team.B) is Team.A
    assert smoother.update(7, Team.UNKNOWN) is Team.A


def test_temporal_smoother_corrects_label_when_opposite_wins_window():
    smoother = TemporalTeamSmoother(window_size=3, min_observations=2)

    assert smoother.update(9, Team.A) is Team.UNKNOWN
    assert smoother.update(9, Team.A) is Team.A
    assert smoother.update(9, Team.B) is Team.A
    assert smoother.update(9, Team.B) is Team.B
    assert smoother.update(9, Team.B) is Team.B


def test_dark_clothing_requires_repeated_evidence_for_referee_role():
    from contracts.schemas import ObjectType

    classifier = JerseyTeamClassifier(
        referee_max_brightness=60,
        min_brightness=50,
    )
    classifier.calibrate([(200, 200, 200), (20, 120, 220)])
    role, team, color = classifier.classify_appearance((20, 20, 20))
    smoother = TemporalRoleSmoother(min_observations=2)

    assert role is ObjectType.REFEREE
    assert team is Team.UNKNOWN
    assert color == (20.0, 20.0, 20.0)
    assert smoother.update(5, role) is ObjectType.PLAYER
    assert smoother.update(5, role) is ObjectType.REFEREE
    assert smoother.update(6, ObjectType.COACH) is ObjectType.PLAYER
    assert smoother.update(6, ObjectType.COACH) is ObjectType.COACH

    assert smoother.update(6, ObjectType.PLAYER) is ObjectType.COACH
    assert smoother.update(6, ObjectType.PLAYER) is ObjectType.COACH
    assert smoother.update(6, ObjectType.PLAYER) is ObjectType.PLAYER


def test_small_third_clothing_cluster_is_learned_as_referee():
    from contracts.schemas import ObjectType

    classifier = JerseyTeamClassifier(
        learn_referee_cluster=True,
        min_calibration_samples=7,
        max_distance=60,
        ambiguity_margin=2,
    )
    assert classifier.calibrate(
        [(20, 120, 220)] * 3 + [(25, 25, 25)] * 3 + [(220, 30, 150)]
    )

    role, team, _ = classifier.classify_appearance((218, 32, 148))
    assert role is ObjectType.REFEREE
    assert team is Team.UNKNOWN
    assert classifier.classify((24, 24, 24)) in (Team.A, Team.B)


def test_explicit_referee_colour_is_excluded_from_team_calibration():
    from contracts.schemas import ObjectType

    classifier = JerseyTeamClassifier(
        referee_reference_color=(145, 65, 80),
        referee_color_distance=30,
        min_calibration_samples=4,
    )
    assert classifier.calibrate(
        [(180, 220, 205), (175, 215, 200), (60, 85, 40), (65, 90, 45), (145, 65, 80)]
    )
    role, team, _ = classifier.classify_appearance((150, 70, 85))

    assert role is ObjectType.REFEREE
    assert team is Team.UNKNOWN
