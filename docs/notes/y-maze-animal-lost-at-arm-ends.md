Summary: On the owner's Y-maze videos the tracker loses the mouse at the far ends of arms B and C for up to 1.5 s at a time (found in 96.0-98.4% of the test); lengthening the arena outline to the end-wall top did not help, so the cause is still open.

Measured on 2026-11-14 (`eval/tools/ymaze_real.py`): 565, 244 and 226 frames not found in the 8-minute window of the three videos; nearly all runs begin with the body centre near (320, 130) or (955, 125), the last 5 cm of arms C and B, where the mouse sniffs at the holes in the end wall. Almost none at the bottom of arm A, although that arm's end is cut off by the picture.

What was tried: the walls lean outward in the picture, so a mouse at the end wall has its head over the wall, beyond a floor outline. The plus-maze closed arms had needed their outline drawn out to the wall tops for this reason. Lengthening arms B and C by 32 pixels changed the found share from 95.95% to 95.97% on the first video and nothing on the others. So the outline is not the cause (the longer outline was kept; it does no harm).

Not yet looked at: what the tracker sees on those frames (`vole.pipeline.preview`). Candidates, none tested: the rule that rejects things touching the arena edge (made for the experimenter's hand); the dark holes in the end wall merging with the mouse; the mouse rearing against the wall and changing shape and size.

Effect on results: the order of arm entries is unchanged (after a gap the animal reappears in the same arm, which is not an entry); 2.4-7.3 s per video are reported as "time not accounted for" instead of arm time.

Before touching the tracker read the other notes, and afterwards run the harness (`single`, `assay`), the real-frame nose test and both real-video tools (`epm_real.py`, `ymaze_real.py`).
