Summary: Real animal silhouettes have a soft rim and thin head parts; find the tail as a long thin ridge, not as "whatever is thin outside the body".

**What happened (2026-11-12).** Shape analysis passed every test on drawn silhouettes, then named head and tail the wrong way round in 20% of real labelled frames (DeepLabCut open-field set). Looking at the failures showed three causes that drawn shapes never have:

1. A soft rim of shadow and blur surrounds the whole body. "Silhouette minus body" is then a thin ring, which looked like a tail attached everywhere.
2. The snout and ears stick out of the width-filtered body as short thin pieces.
3. A tail inside a wide shadow (or doubled by motion blur) is not thin in the silhouette.

**What fixed it.** Thin parts are taken from the whole silhouette (a width filter on body-plus-rim), a tail must be at least 40% of body length, and thin dark ridges in the grey-level difference count as tail even inside a shadow. Wrong-way-round rate fell from 20% to 2.1%; gross nose errors from 17% to 3%.

**It happened again the next day (2026-11-13).** Changes made to pass synthetic scenarios (lower threshold, smoothing, rules on tail direction) left every synthetic number fine and raised the real wrong-way rate from 2% to 12%. Withdrawing the tail rules and making the silhouette threshold relative to the animal's own contrast (`loose_fraction = 0.2` in `segment.py`) brought it back to 1.9%.

**How to apply.**
- After **any** change to background, segmentation or shape code, rerun `eval/spikes/nose_feasibility/run.py` as well as the harness, and compare with `eval/results/nose_feasibility.json`. The harness alone is not enough.
- Thresholds on the silhouette should scale with the animal's contrast, not be fixed grey levels.
- Tests on drawn or synthetic shapes show the code does what was intended. They do not show it works on animals. Run on real labelled frames before believing any shape method.
- The synthetic generator should draw a soft rim, a shadow and ears, or it will keep passing methods that fail on real video.
- When a real-data number is bad, look at twenty failures before changing a threshold.
- Keep the recordings never inspected (`m3s1, m3s2, m4s1`) as an untouched check; do not open their failure cases while tuning.
