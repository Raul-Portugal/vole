Summary: An animal that stays in one spot for most of a video used to be absorbed into the learned background and lost; it is now recovered from where the animal was, not from grey-level statistics, and only full-length test videos showed the problem.

**What happened (2026-11-13).** The first full five-minute synthetic plus mazes gave, for a mouse
that settles in one closed arm after 20 s: animal found in 5% of frames, 268 of 300 s reported as
"time not accounted for". Nothing wrong was reported as fact (the frames were "not found"), but
the result was unusable. The 12-second scenarios, including one with 70% resting, never showed it.

**Why.** `build_background()` treats a pixel as "floor part of the time, animal part of the
time" when its samples spread widely between the 5th and 95th percentile, and then uses the
floor's group. When the animal covers a pixel in more than about 95 samples of 100, the spread
looks small and the pixel takes the animal's grey as floor.

**Tried and withdrawn.** Widening the percentiles (5th–98th, 2nd–98th) recovered the animal but
let anything that brightens a pixel in a few samples count as "floor": Y-maze distance and the
dark-animal scenario got clearly worse (centre error 4.5 → 8.8 mm, head and tail wrong 0.3 → 15–21%).

**What works (in `tracker._learn_background`).** Three steps, each using where things are instead
of how grey levels are spread:
1. The two-groups rule applies on the *floor only*. Beyond the floor edge nothing is known about
   which side is lighter: a grey animal's head over a black surround is the lighter of the two,
   and the rule kept the head as background, leaving a permanent false "animal" there.
2. `_uncover_resting_animal`: an absorbed animal leaves a *ghost*. In the few sampled frames
   where the animal was elsewhere, its resting spot shows an animal-sized patch differing from
   the background the wrong way round. Where such a patch lies on the floor in at least two
   sampled frames, the background takes what those frames show. Frames with a hand in view are
   not used.
3. `_relearn_beyond_the_floor`: the band just beyond the floor edge (wall tops) is learned from
   the sampled frames in which the animal, found on the floor, was more than 0.75 body lengths
   away.

**Measured.** Both resting five-minute videos: found 5–6% → 100% of frames; zone times within
0.1% of the test; all entries right. The 17 short scenarios: unchanged or slightly better. Real
open-field nose test: identical. The owner's three plus-maze videos: every measure within 0.05 s
and 0.2 cm of before, entries identical, blind zone check still 104 of 104.

**Limits.** The ghost needs at least two sampled frames (of about 100) with the animal
elsewhere, so an animal in one spot for more than about 98% of the video is still lost. A ghost
mostly beyond the floor edge is ignored on purpose.

**How to apply.**
- Short test videos hide whole classes of failure. Any rule with a "holds until X% of samples"
  limit needs a test at full assay length (`vole-eval run --suite assay`).
- When grey-level statistics give the same picture for two situations with opposite right
  answers, stop tuning thresholds and use other knowledge: position, shape, the user's own input.
- A video where the animal is found in few frames must be flagged before any measure is shown
  (the Review step does this above 5% not found).
