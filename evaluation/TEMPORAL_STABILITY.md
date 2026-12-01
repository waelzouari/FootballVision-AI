# Temporal stability preview

Evaluated on the same 150-frame local clip.

- Original permanent-role model: 8 initial role changes, 0 repeat-flip tracks; wrong established roles could never recover.
- First correctable rolling model: 21 role changes, 5 repeat-flip tracks.
- Final hysteresis model: 11 role changes, 2 repeat-flip tracks.

The retained model uses a seven-observation window. Four votes establish a role, while all seven must agree to change an established role. Team changes require six of seven. Pitch-boundary coordinates use a five-update median and reject area jumps above 25%.

This measures output consistency, not semantic correctness. Labelled person roles and pitch polygons are still required to determine whether a correction is right.
