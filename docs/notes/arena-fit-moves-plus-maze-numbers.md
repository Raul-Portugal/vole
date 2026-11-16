Summary: Moving the plus-maze template by 3 pixels (a third of a centimetre) changes open-arm entries by one and centre time by up to 5 s on the owner's videos; where the centre square's edges sit matters, where the arms end does not.

Measured 2026-11-13 from the same tracks of the owner's three plus-maze videos (5 minutes each,
8.9 pixels per cm, default entry rule), recomputing the measures with a slightly different
template (`eval/out/assay_dev/sensitivity.py`, not in git; results below are open-arm time,
centre time, open-arm entries):

| Template | MIR369 | MIR370 | MIR372 |
|---|---|---|---|
| As fitted | 16.3 s, 75.0 s, 4 | 29.3 s, 47.0 s, 4 | 2.8 s, 35.7 s, 1 |
| Shifted 3 px (worst of four directions) | 18.0 s, 71.8 s, 3 or 5 | 31.9 s, 52.2 s, 5 | 4.0 s, 34.6 s, 1 |
| Arms 4 px narrower (smaller centre square) | 21.2 s, 67.8 s, 5 | 32.2 s, 43.1 s, 5 | 4.7 s, 33.5 s, 1 |
| Arms 4 px wider | 14.3 s, 78.3 s, 3 | 28.3 s, 55.4 s, 4 | 2.7 s, 37.0 s, 1 |
| Closed arms ended at the floor instead of the wall tops | no change | no change | no change |
| Open arms 10 px shorter | 14.8 s, 76.7 s, 3 | 29.3 s, 51.8 s, 4 | 2.8 s, 35.8 s, 1 |

Closed-arm entries changed in one case only (13 → 14). Distance changes only when the open-arm
length changes, because that length sets the scale (10 px shorter: +5%).

**Why.** These mice spend a quarter of the test at the centre square, much of it standing
across an edge. Every measure that depends on which side of an edge the body centre is on moves
with the edge. The far ends of the arms are different: no animal can be beyond them, so drawing
an arm too long costs nothing, while drawing it too short leaves floor outside the maze.

**How to apply.**
- The Arena step must say that the centre square's edges are what matters, and that an arm
  drawn a little too long is harmless. (Its first text said "fit the floor, not the tops of the
  walls", which contradicted the fit used for the validated results; corrected the same day.)
- Report this sensitivity with any plus-maze result, next to the entry-rule comparison. A
  planned addition to the Results step: recompute the measures with the template moved a few
  pixels each way and show the range.
- One arena is used for all videos of a batch, so the same shift applies to every animal; it
  biases group means equally but still adds noise near thresholds (an entry count of 3, 4 or 5).
- An independent reviewer once mistook a change of tracker version for an effect of arm length.
  When two result sets differ, check the code revision in their run records before explaining it.

**Confirmed on 24 more videos (session 9, 2026-11-16, measured).** Sturman et al.'s plus maze,
10 minutes each, 11.5 pixels per cm, arena from the median of DeepLabCut's arena points, body
centre 2 cm in. Moving that outline 0.3 cm (3.5 px) in each of four directions gives these ranges
(median over videos, worst video), against the gap between Vole and DeepLabCut on the same outline
(`eval/tools/epm_open_arm_gap/5_arena_shift.py`, output `eval/results/sturman_dlc/arena_shift.txt`):

| Measure | Range from moving the outline 0.3 cm | Vole against DeepLabCut |
|---|---|---|
| Open-arm time | 9.1 s (worst 28.2 s) | 5.8 s (worst 18.2 s) |
| Centre time | 17.6 s (worst 78.8 s) | 4.3 s (worst 25.6 s) |
| Closed-arm time | 8.2 s (worst 76.4 s) | 6.3 s (worst 27.2 s) |
| Open-arm entries | 2 (worst 5) | 1 (worst 5) |
| Closed-arm entries | 1 (worst 3) | 0 (worst 2) |

So where the outline is drawn moves the numbers more than which of two good trackers is used,
centre time by four times as much. The fix for this is not in the tracker: it is a more exact
outline (snapping the drawn template to the maze's visible edges is the obvious candidate, not
started) and reporting the range, which the Results step already does.
