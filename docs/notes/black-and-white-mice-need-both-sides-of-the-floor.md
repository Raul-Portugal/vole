A black and a white mouse together (the usual resident-intruder pairing) cannot be tracked by looking only for animals darker, or only lighter, than the floor; with polarity "both" the animal is wherever the picture differs from the empty arena either way, the resting-animal repairs choose the floor by closeness to the floor around it, and the sign of the difference names the mice at every contact.

Session 18 (2026-11-20). Code: `Polarity` "both" in `src/vole/tracking/classical/background.py`, `segment.py`
(`difference` returns the size of the difference; `Candidate.signed` / `tone()` keep its sign), `tracker.py`
(`_uncover_resting_either_coat`), `multi.py` (`_Detection.look`: the signed tone is what the appearance rule
compares). Application: the Check step's third choice, shown for several animals only. Evidence:
`eval/tools/damm_real.py`, `eval/results/damm/`, tests in `tests/tracking/test_multi.py`.

**Why it came up.** DAMM's five tracking clips (Kaul et al. 2024, CC BY 4.0, a person's outline and name on every
frame) were meant as a check of the tracker on other labs. Four of the five turned out to pair a darker and a lighter
mouse (home cage, operant chamber, CalMS21 resident-intruder, an infrared cage); with "dark" the light mouse was
found only where it happened to differ the right way (infrared clip with "dark": found 55%).

**What had to change besides the difference.**
- *The two-group rule for a resting animal* keeps, where a pixel's samples fall into two groups, the group on the
  floor's known side. With both coats there is no known side: the floor is now the group nearer the plain level of
  nearby one-group pixels (normalised box blur, a sixth of the picture). A drawn white mouse that rested by the
  black one stayed in the learned floor without this (found 52% for it, 76% in all; now over 98%).
- *An animal resting in nearly every sampled frame* gives one group only, so the rule cannot see it (CalMS21's
  black resident by one wall). The ghost repair of one coat looks for patches differing "the wrong way", which
  means nothing here. Instead: an animal-sized patch of the smoothed learned floor more than 30 grey levels from
  the floor around it (median over a sixth of the picture) takes the median of the sampled frames in which the
  floor shows there (smoothed value within 30 of the floor around it on at least half the patch, in 3 or more
  frames). Bedding grain is smoothed away; a static mark never shows the floor, so it stays.
- *Names.* The contrast the appearance rule compares is signed: a black mouse is about +90, a white one -90, with
  spreads of a few grey levels, so contacts are decided by appearance far beyond the 10-spread rule.

**Results against the person (identity off, one video each, nothing tuned on them except the floor drawn by eye;
the 30-grey-level ghost threshold was set looking at CalMS21):**
| clip | "both" without the resting rules: found / names right | "both" now: found / names right | contacts listed | unlisted name changes |
|---|---|---|---|---|
| home cage, 49 s | 86% / 94% | 94% / 90% | 0 of 13 | 0 |
| operant chamber, 14 s | 49% / 39% | 91% / 87% | 0 of 1 | 0 |
| CalMS21, 65 s | 62% / 42% | 87% / 88% | 3 of 15 | 0 |
| infrared, 37 s | 71% / 59% ("dark": 55% / 55%) | 75% / 73% | 5 of 6 | 0 |
"Names right" counts found frames whose position is within half a body length of the right mouse, so it also
falls with position misses. What is still missed: a white mouse on white bedding (infrared clip: 0.2 grey levels of
contrast on average), a mouse under the wheel or bars, the head-stage cable taken into the resident's outline.

**Not trackable by brightness:** DAMM's three white mice on white bedding filmed with a phone (contrast 3-18 grey
levels, tint rather than brightness): nothing found. Recorded, not chased.

Dark and light are unchanged by construction (every new path is behind `polarity == "both"`); the single-animal
and several-animal harness suites gave the same results.
