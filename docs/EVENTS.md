# Temporal event candidates

The runtime writes `events.json` after processing a clip. All entries are candidates from observed temporal evidence, never official referee decisions.

- `goal`: probable only when an observed ball crosses a goal line within the goal mouth in validated pitch coordinates.
- `corner`: indeterminate because last touch is unknown.
- `pass`: probable after possession changes between two known players of the same visual team.
- `high_pass`: indeterminate when a pass includes a ball-visibility gap; height is not reconstructed.
- `cross`: probable wide-to-central pass in the attacking final third. Requires `--team-a-attacks left|right`.
- `offside`: always indeterminate. It checks only geometric offside position at a candidate pass frame and requires an explicit attack direction.
- `foul`: always indeterminate. It spots rapid opponent convergence, not physical contact or an infringement.
- `yellow_card` / `red_card`: always indeterminate and API-only. A `CardVisualObservation` from an external card detector is required; player/referee proximity is never treated as a card.

All metric logic is disabled when calibration is not validated. Team A/B are visual groups, not club identities. These heuristics have deterministic tests but no measured accuracy without licensed ground truth.
