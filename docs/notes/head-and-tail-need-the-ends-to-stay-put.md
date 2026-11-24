Summary: head and tail were the wrong way round on 4.4% (open field) and 8.3% (plus maze) of real frames against DeepLabCut, mostly as quick swaps; linking neighbouring frames by where the two ends are, and trusting that link far more than one frame's look, brings it to 0.35% and 2.3%.

**Found 2026-11-24 (second review; the owner saw the nose and tail swap quickly on some videos).** Until then
the head/tail decision over the whole video (`tracking/classical/tracker.py`, `_resolve_head_tail`) had been
measured only on single labelled frames (1.9% wrong, gap 2b); the whole-video pass had never been measured on
real consecutive frames.

**Measured** (`eval/tools/head_tail_sturman.py`): Vole's nose and tail base against DeepLabCut's on every frame of
Sturman et al.'s 20 open-field and 24 plus-maze videos, where DeepLabCut is sure of both (likelihood > 0.9) and
they lie at least a third of a body length apart. DeepLabCut was trained by that lab on those set-ups: a strong
reference, not ground truth; Vole's general pose model agrees with it on 98.4% (open field) and 99.9% (plus maze)
of such frames, so DeepLabCut's ends are rarely the wrong ones.

| | open field, frames wrong | swaps a minute (under 1 s) | plus maze, frames wrong | swaps a minute |
|---|---|---|---|---|
| before | 4.4% | 5.1 (4.6) | 8.3% | 8.3 (7.7) |
| now | 0.35% | 0.8 (0.8) | 2.3% | 2.3 (2.1) |

(Re-decided offline from each frame's shape before the decision, dumped with `VOLE_SHAPE_DUMP`; the product
function on the dumps gives the same numbers as the experiment, `eval/spikes/head_tail/run.py`.)

**Why it swapped.** Neighbouring frames were linked only by the agreement of their body axes' directions, at a
weight (4) close to one frame's own evidence (2 for the narrower end and a visible tail, 2 for moving nose
first). When the outline is rounded (rearing seen from above, grooming, curled, a mouse touching the wall) its
axis can turn a quarter round between frames, the link falls to zero, and each frame decides by its weak own
evidence: a quick back-and-forth.

**What changed.** The link is now the stronger of the axes' agreement and `end_link`: whether this frame's nose
lies near the last frame's nose (and tail near tail) rather than the other way round, in units of half a body
length. A nose tip barely moves in 33 ms however the outline's axis turns. Its weight is 32 against 1 for a
frame's own look (chosen on the open field; the plus maze was the check, not used for the choice). Things tried
that did not help: linking across gaps up to 1.5 s; deciding the elongated frames first and carrying the ends
through rounded ones; more or less weight on moving nose-first.

**What remains** (plus maze): stretches of 1-5 s decided the wrong way as a whole, where the outline shows no tail
(found on 26% of the wrong frames, 41% of all) and its two ends look alike; the chain breaks where the mouse is
briefly lost or round, and nothing on the stretch says which end is the head. A pose model sees the head (its
ends are wrong on 0.14% of plus-maze frames); its own ends are now also kept in order from frame to frame and
against the tracker's (`pose/run.py`, `ends_in_order`).

Measured again end to end after re-tracking all 44 videos with the new decision: 0.35% and 2.3%, as offline;
body centres and every zone measure identical to the record. One plus-maze video (EPM_3) stays at 30% (29%
before): not yet looked at whether Vole or DeepLabCut has that mouse backwards.

Several animals use the same decision per animal (`multi.py`), including the pictures learned identity trains on.
Rechecked with the change: DAMM's five clips and UDMT's three mice give the same results as recorded in sessions
17-18 (none unlisted; UDMT 8 of 117 contacts listed), and the drawn tests miss the same bars.
