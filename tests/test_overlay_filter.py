from contracts.schemas import Detection, ObjectType
from app.pipeline import _without_implausible_ball_boxes, _without_overlay_detections


def test_configured_overlay_zone_removes_logo_but_keeps_nearby_person():
    logo = Detection(ObjectType.PLAYER, (1092, 605, 1135, 687), 0.3, 1.0)
    assistant_referee = Detection(ObjectType.PLAYER, (1060, 610, 1086, 690), 0.6, 1.0)
    ball = Detection(ObjectType.BALL, (1110, 630, 1120, 640), 0.5, 1.0)

    filtered = _without_overlay_detections(
        (logo, assistant_referee, ball),
        frame_width=1280,
        frame_height=720,
        exclusion_zones=((0.855, 0.80, 0.90, 0.97),),
    )

    assert logo not in filtered
    assert assistant_referee in filtered
    assert ball in filtered


def test_ball_size_gate_keeps_small_ball_and_rejects_overlay_fragment():
    small = Detection(ObjectType.BALL, (100, 100, 109, 110), 0.08, 1.0)
    large = Detection(ObjectType.BALL, (200, 100, 230, 120), 0.08, 1.0)
    player = Detection(ObjectType.PLAYER, (0, 0, 50, 100), 0.8, 1.0)

    filtered = _without_implausible_ball_boxes(
        (small, large, player), frame_height=720, max_box_fraction=0.025
    )

    assert filtered == (small, player)
