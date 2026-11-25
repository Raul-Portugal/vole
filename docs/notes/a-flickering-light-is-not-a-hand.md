A light reflected on a water maze that flickers dimmer looks like a large dark patch and made the tracker refuse half the frames as "a hand in view"; a region too big for an animal but much fainter than the animal-sized one beside it is now taken for lighting. Around an elevated maze the room's light shifting on the ground does the same in the watched band; there faint change is still "something in view" (a white sleeve on a white floor looks the same) but no longer costs the animal's position.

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


**The same in the watched band (session 22, 2026-11-25).** BehaviorDEPOT's plus maze (demo 3: elevated, seen at an
angle, a tethered mouse) lost the mouse for 43 s of 496, mostly resting at closed-arm ends in plain view: 54.5 of the
56 s lost were frames called "something reaching in". The ground around the maze, inside the watched band, turned
lighter over large areas (the room's light or the camera's exposure shifting; the brightness correction is worked out
on the arms, which do not change the same way). Huge but faint: the mouse 105-135 grey levels from the floor, this a
small fraction of that.
* **Tried and withdrawn: treating faint crossing change as lighting outright.** On Sturman's plus maze the white sleeve
  placing the mouse on a white floor is as faint, and trial starts moved 6-32 s earlier into the placing.
* **Tried and withdrawn: judging the crossing on body-thick change only** (so an implant cable cannot join a patch to
  the band's outer line): found 88.7 -> 89.3% on demo 3 only, and a DAMM clip of a black and a white mouse got worse
  (found 87.3 -> 85.6%, names right 87.7 -> 86.5%).
* **Kept (`_pick` in `tracker.py`, `FrameScan.outside_parts` in `segment.py`):** each crossing patch carries its own
  strength; when the only crossing change is fainter than a third of an animal-sized region in view, the frame stays
  marked as having something in view (the trial start still waits for it to go, background learning still skips it,
  the several-animal tracker is unchanged) but the animal's position is read. Demo 3: found 88.7 -> 97.9%, time not
  accounted for 43 -> 5 s, closed-arm time 130 -> 154 s (BehaviorDEPOT 157 s), open-arm 265 -> 277 s (theirs 264 s).
  Checked: harness `single` and `assay` identical; real-frame nose test identical (170 numbers); the owner's plus-maze
  videos identical in every zone measure (distance within 0.3 cm), run record reproduces; Sturman's 44 videos: found
  shares up slightly (EPM_15 92.7 -> 98.0%), a few trial starts up to 1.6 s earlier (looked at: the mouse alone on
  the maze), agreement with DeepLabCut unchanged (every r the same); light/dark box, DAMM's five clips and UDMT's three
  mice identical; BehaviorDEPOT's novel object (found 99.4 -> 99.97%) and T-maze (the trial without a choice now has
  one) better.
