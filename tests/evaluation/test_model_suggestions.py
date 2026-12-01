from evaluation.model_suggestions import CLASS_MAP, deduplicate_suggestions


def test_specialist_classes_map_to_annotation_schema():
    assert CLASS_MAP == {
        "player": "player",
        "goalkeeper": "player",
        "referee": "referee",
        "ball": "ball",
    }


def test_deduplicates_player_and_goalkeeper_after_class_mapping():
    suggestions = [
        {
            "object_class": "player",
            "source_class": "player",
            "bbox_xyxy": [10.0, 10.0, 30.0, 50.0],
            "confidence": 0.8,
        },
        {
            "object_class": "player",
            "source_class": "goalkeeper",
            "bbox_xyxy": [10.1, 10.1, 30.1, 50.1],
            "confidence": 0.6,
        },
        {
            "object_class": "referee",
            "source_class": "referee",
            "bbox_xyxy": [10.1, 10.1, 30.1, 50.1],
            "confidence": 0.7,
        },
    ]

    deduplicated = deduplicate_suggestions(suggestions)

    assert len(deduplicated) == 2
    assert [item["object_class"] for item in deduplicated] == ["player", "referee"]
