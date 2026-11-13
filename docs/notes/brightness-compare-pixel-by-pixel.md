Summary: Correct a frame's overall brightness by the typical pixel-by-pixel ratio to the background, never by comparing median grey levels.

**What happened (2026-11-13).** Brightness was first corrected with `median(background) / median(frame)` over the arena floor. On the plus maze, where open and closed arms have two different floor greys, the median sits between two groups of pixels and jumps from one group to the other as the animal moves. The whole frame was then rescaled by a large factor, the entire floor looked "darker than background", and the animal was found in 7% of frames.

**Fix.** `brightness_gain()` in `tracking/classical/background.py` takes the median of `reference / frame` over a thinned grid of pixels. Each pixel is compared with its own background value, so the number of floor colours does not matter.

**How to apply.** Any statistic meant to describe "the picture's brightness" must be computed against a per-pixel reference. The same applies when normalising the sampled frames before the background is built.
