# Ball detection improvement

Measured on the same 150-frame local clip.

| Configuration | Ball observations |
| --- | ---: |
| Shared 0.15 confidence threshold | 3 |
| Independent 0.05 ball threshold | 25 |
| + 2.5%-height size gate | 19 |
| + motion-gated association | 18 |

The final output retains two coherent nine-frame ball sequences and rejects the visually confirmed false candidate on frame 2. Person confidence remains 0.15; only the ball class uses 0.05. Large boxes and implausible adjacent-frame jumps do not update ball state or appear in CSV/video.

These are observation and consistency measurements, not precision/recall. Frozen manual ball labels are still required for an accuracy claim.
