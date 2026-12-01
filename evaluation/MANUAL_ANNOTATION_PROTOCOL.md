# Small P0 manual annotation protocol

## Sampling

Select 30–50 frames before reviewing predictions: regular time intervals plus
predeclared difficult cases (small ball, occlusion, motion blur, crowded boxes,
camera movement). Prefer a clean licensed clip without baked annotations.
Keep all frames from one video in only one of train, validation or test.

## Labels

For every visible player, referee and ball, draw a tight source-pixel `xyxy`
box. Mark heavily occluded or ambiguous objects as `ignore`; do not invent an
unseen ball. Assign stable player identity only when a human can follow it.
Record jersey team as A, B or unknown; referees are never assigned A/B.

Each manifest object uses:

```json
{"class": "player", "xyxy": [100, 120, 140, 220], "team": "A", "ignore": false}
```

Use class `player`, `referee`, or `ball`. Set the top-level manifest `status`
to `frozen` only after review; evaluation refuses unlabelled or draft files.

## Review and comparison

Have a second reviewer check all ball labels and a 20% sample of other boxes.
Freeze the annotation file before comparing variants on identical frames.
Report detection precision/recall by class, ball frame recall, and team metrics
only for non-ignored ground truth. Report ID switches/IDF1 only where identity
tracks were annotated. Separately report observed ball rows, fragmentation
proxies, processing FPS and latency; none substitutes for accuracy.

Run:

```bash
python -m evaluation.evaluate annotations.json observations.csv --output evaluation.json
```

Interactive annotation:

```bash
python -m evaluation.annotate annotations.json
python -m evaluation.annotate annotations.json --freeze
```

Drag with the left mouse button. Keys: `1` player A, `2` player B, `3`
player unknown, `r` referee, `b` ball, `i` toggle ignore, `u` undo, `n`/`p`
change frame, `s` save and `q` quit.
