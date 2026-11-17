A light reflected on a water maze that flickers dimmer looks like a large dark patch and made the tracker refuse half the frames as "a hand in view"; a region too big for an animal but much fainter than the animal-sized one beside it is now taken for lighting.

**What happened (session 10, 2026-11-17).** The first drawn water maze with a ceiling light
reflected on the water (`glare_water_maze_60s`: white water, a bright patch of radius 35 px whose
brightness changes from frame to frame) found the mouse in 50.5% of frames. The same pool without
the reflection: 100%.

**Why.** Where the reflection is, the water is pure white (255, clipped) in 38-62% of the sampled
frames. The background learner saw two groups of values there (white, and a little less white when the
light dimmed) and, as it does for a resting animal, took the brighter group as the floor; the spread
of a clipped group is zero, so the pixel's noise was learned as 1 grey level. Whenever the light
dimmed, a patch of about 1,500-2,400 pixels (5-9 mice) looked darker than the background, and
anything that large is refused as a hand: the frame gives no position.

**What the patch looks like next to the mouse.** Contrast 10-15 grey levels; the mouse 86. A gloved
hand is about as dark as the animal (that is how it was seen on the owner's videos).

**Fix (`_foreign` in `tracker.py`).** A region more than 3 animals large no longer counts as foreign
when an animal-sized region in the same frame is at least three times as strong (`FAINT_SHARE`). With
no animal-sized region in view (a hand over the animal), anything that large still counts. Result:
found 50.5% -> 99.8% on the drawn pool with the reflection.
Checked after the change: harness `single` and `assay` identical on every earlier scenario; real-frame
nose test, the owner's plus-maze and Y-maze videos, Sturman's open field and plus maze against
DeepLabCut all identical; the light/dark box video: box C found 95.3% -> 96.6% of its window (its
start 0.8 s later), box A within 0.2 s, blind agreement unchanged (147 of 149).

**Tried and set aside.** Treating pixels clipped in 20-80% of samples as lit (no resting-animal split,
noise estimated as for a normal distribution cut at 255) fixed the clipped centre but not the bright
unclipped halo around it, which the resting-animal split still divided; found stayed at 50.9%. The
patch is kept in `eval/out/ldb_fix/clip.patch` (not in git). The underlying weakness remains: the
resting-animal split can take a flickering light for an animal (see
`resting-animal-and-the-learned-background.md`).

**How to apply.** Lighting changes are large and faint; animals and hands are compact and strong.
When a size rule refuses frames, compare the refused region's contrast with the animal's before
widening the size limit.
