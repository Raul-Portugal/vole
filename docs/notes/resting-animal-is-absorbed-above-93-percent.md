Summary: An animal that stays in one spot for more than about 93% of a video is absorbed into the learned background and reported "not found"; widening the percentile rule fixes it but breaks other cases, so it was not kept.

**What happened (2026-11-13).** The first full five-minute synthetic plus maze with a mouse that
settles in one closed arm after 20 s (`standard_plus_maze_5min_resting`) gave: animal found in
5% of frames, 268 of 300 s reported as "time not accounted for". Nothing wrong was reported as
fact: the frames are "not found" and the time is "unknown", so a user would see it. The 12-second
scenarios, including `long_still` (70% resting), never showed it.

**Why.** `build_background()` treats a pixel as "floor part of the time, animal part of the
time" when its samples spread widely between the 5th and 95th percentile, and then uses the
floor's group. When the animal covers a pixel in more than about 95 samples of 100, the 95th
percentile is animal too, the spread looks small, and the pixel takes the animal's grey as floor.

**Tried and withdrawn** (same day; numbers from `eval/out/assay_dev/variants.py`, not kept in git):

| Spread measured between | Resting 5 min: found | Y-maze 12 s | Dark-on-dark 12 s: centre error, head/tail wrong |
|---|---|---|---|
| 5th–95th percentile (kept) | 5% | passes | 4.5 mm, 0.3% |
| 5th–98th | 100% (but centre error 4.2 mm, over the 2 mm bar) | unchanged | 8.8 mm, 15% |
| 2nd–98th | 100% | distance ratio 1.028, 8.6 cm/min credited at rest | 8.8 mm, 21% |

The wider rule lets anything that brightens a pixel in 2–5% of samples count as "floor". In the
dark-on-dark scenario the animal is lighter than the closed-arm floor, so its own passage did that.

**Idea not yet tried.** Two passes: track once, then rebuild the background leaving out, for
each sampled frame, the pixels under the animal found in that frame. That uses where the animal
was instead of guessing from the spread of grey levels, and works for any resting share as long
as the animal was somewhere else at least a few sampled frames. Also cheap and safe: use the
empty seconds before the animal is placed (the owner's plus-maze videos have them) as the
background outright, which `background_from_empty_frames()` already supports but the tracker
does not yet call on its own.

**How to apply.**
- The scenario stays in the `assay` suite as a standard case, and its bars fail until this is fixed.
- A video where the animal is found in few frames must be flagged to the user before any measure
  is shown (the interface does not exist yet; make this part of the Check tracking and Results steps).
- Short test videos hide whole classes of failure. Any rule with a "holds until X% of samples"
  limit needs a test at full assay length.
