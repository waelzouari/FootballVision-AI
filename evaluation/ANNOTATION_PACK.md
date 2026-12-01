# Manual annotation pack

Create a deterministic pack from a local, licensed video:

```powershell
python -m evaluation.annotation_pack data\videos\clip.mp4 `
  --output-dir evaluation\packs\clip `
  --count 40 `
  --difficult-frame 75 `
  --difficult-frame 210
```

The requested count is a maximum. Unique difficult frames are always included,
then remaining slots are sampled evenly across the video. Indices are zero-based,
deduplicated and sorted. The command rejects missing/unreadable videos, invalid
metadata, out-of-range difficult indices, non-positive counts, and more unique
difficult frames than available pack slots.

Each JPEG has a corresponding manifest record with `source_id`, `frame_index`,
`timestamp_s`, `width`, `height`, and an empty `annotations` list. The tool never
copies detector output into the manifest.

## Annotation schema

Annotators add objects to `annotations` using this shape:

```json
{
  "object_class": "player",
  "bbox_xyxy": [100.0, 50.0, 140.0, 150.0],
  "ignore": false,
  "track_id": 12,
  "team": "A"
}
```

- `object_class` is `player`, `referee`, or `ball`.
- `bbox_xyxy` is a tight box in original-frame pixels: left, top, right, bottom.
- `ignore` is true for ambiguous or severely occluded objects. Never invent an
  unseen ball or position.
- `track_id` is optional and only used when a human can reliably follow identity.
- `team` is `A`, `B`, or `unknown` for players. Referees and balls must remain
  `unknown`.

Freeze annotations before comparing variants. Keep every frame from the same
source video in exactly one of train, validation, or test; never split frames
from one match/video across those partitions.
