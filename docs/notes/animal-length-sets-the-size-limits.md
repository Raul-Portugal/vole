Summary: the animal length the user types sets the tracker's size limits (0.3 to 3 times the expected area); typed about twice too long, the animal is lost, so the Check step now estimates the animal's length and says so.

**What was measured (2026-11-18, session 12).** The owner's first plus-maze video, whole video, only the typed length changed: found in 98.5% of frames at 9 cm and at 14 cm, 31% at 18 cm, 0% at 25 cm. At 4 cm the Check step found the mouse on 0 of 12 frames: a mouse 2.4 times longer than expected is "too big" and is taken for a hand.

**Why the lower limit was not changed.** Step 6 of the plan asked whether the lower limit (`min_area_ratio`) should be judged against the animal's own measured size, as the upper one is since session 5. It cannot help in the failure that matters: the own size is only learned from regions that already passed the limits, so with a length far too long it is never learned. The upper limit's fix worked because there the animal was accepted most of the time.

**What was done instead.** `FramePreview.seen_length_cm`: on each frame the Check step looks at, the most animal-like region's length from its area (`sqrt(area / 0.27)`, the tracker's own body-shape constant), whether or not it passed the limits, ignoring regions over 12 times the expected area (a hand). `length_mismatch` takes the median over at least 3 frames and reports it when it differs from the typed length by more than a factor 1.6. On the plus-maze video the estimate is 9.2-9.9 cm whatever length is typed (4 to 25 cm). No false alarm at 9 cm on the three Y-maze videos (12.8-13.0 cm, see below) or the four OpenBehavior light/dark boxes (9.7-10.8 cm). Tracking itself is unchanged.

**Side finding, unverified.** With the Y-maze's assumed 50 cm arms the mouse looks 13 cm long, 1.4 times the plus-maze mouse with its assumed 30 cm arms. One of the two assumed sizes is probably wrong (the Y-maze arms may be nearer 35-40 cm). Distances on the owner's Y-maze videos should not be trusted until the owner gives the real arm length.

**How to apply.** A size rule that depends on a user setting needs a check the user sees before running. If the factor 1.6 proves too strict for rats (longer tails, more stretching), widen it rather than move the tracker's limits.

**A real case (session 22, 2026-11-25).** BehaviorDEPOT's demo 3 plus maze came with a stored calibration
of 23 px/cm that is wrong for that video (arms would be 12-15 cm). Used as the arena's scale, it made the
expected mouse about three times its real size in the picture: found on 6.6% of frames; with the scale
from the mouse, 88.7%. A wrong scale fails the same way as a wrong typed length, so the Check step's
length warning is the guard (`behaviordepot-demos-object-tmaze-plus-maze.md`).
