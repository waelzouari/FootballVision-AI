# Manual P0 metrics

Evaluate a completed annotation-pack manifest against a pipeline CSV:

```powershell
python -m evaluation.manual_metrics evaluation\packs\clip\manifest.json `
  outputs\clip\observations.csv `
  --output evaluation\packs\clip\metrics.json `
  --iou-threshold 0.5
```

For each annotated frame and class (`player`, `referee`, `ball`), predictions
are paired one-to-one with non-ignored ground-truth boxes. Candidate pairs are
ordered by highest IoU, with stable ground-truth/prediction order as the tie
breaker. The report contains TP, FP, FN, precision, and recall per class.
Predictions on annotated frames that do not match non-ignored ground truth are
false positives. Ignored ground truth is excluded from scoring.

Ball frame recall is the fraction of frames containing non-ignored ball ground
truth that have at least one matched ball. Team accuracy uses only matched
player ground truth labelled A or B. Ground-truth `unknown` teams are excluded
and explicitly counted. A null metric means its denominator was zero.

ID switches and IDF1 are deliberately null: greedy box matching does not prove
identity continuity, and this evaluator does not implement trajectory matching.
Do not interpret observation counts or fragmentation proxies as accuracy.
