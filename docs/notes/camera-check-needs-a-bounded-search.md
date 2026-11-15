Summary: To tell whether the camera or maze moved between videos of a batch, compare median pictures with a shift search limited to a few dozen pixels; an unbounded search (phase correlation) matched the tail-suspension box one compartment over, and no method is reliable when the animals never leave the picture.

Measured 2026-11-15 on the owner's videos (`vole.batch.camera_check`, median of 15 frames, edges, 640 pixels wide):

- Phase correlation over the whole picture: plus maze and Y-maze fine (within 0.3 px), but the two later tail-suspension videos came out shifted by 231 and 483 px with a weak peak. The box has four identical compartments, so the best match is one compartment over.
- Normalised correlation searched only within +/-32 px of the shrunk picture (about +/-64 px of a 1280-wide video): plus maze 0.0-0.2 px (match 0.98), Y-maze 0.1-0.2 px (match 0.97), a plus-maze video against a Y-maze video rejected (match 0.19, limit 0.5). On a synthetic video copied with a known shift of (6, -4) px the shift comes back within 0.7 px.
- Tail suspension: 1 px and 7 px for the two later videos (match 0.66 and 0.58), but different parts of the picture without mice gave shifts from -8 to +7 px. The mice hang in place for the whole video and the name cards differ, so the median picture is not the empty set-up. Treat the check as unreliable there.

Why it matters: the arena is reused as drawn on every video of a batch, and a 3-pixel shift of the plus-maze outline changed open-arm entries by one of four (`arena-fit-moves-plus-maze-numbers.md`). The check reports "moved" above 3 px.

It also confirms what `eval/tools/epm_real.py` and `ymaze_real.py` assumed: the owner's three videos of each maze are framed identically, so one fit serves all three.
