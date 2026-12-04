Summary: against a person on iMOSS's 16 mice (another lab, never used to choose anything), tail-suspension immobility with the shipped threshold 3.5 gives r 0.94 and a mean error of 16 s per mouse (17.5 s held out), but a force sensor gets 3.4 s; the errors come from the passive swing reading higher than small real movements, so no single threshold on the outline signal can fix them.

**Data** (`eval/tools/tst_imoss.py`, `eval/data/imoss/`, results `eval/results/tst_imoss/`): iMOSS release V1.0.0
(MIT), 4 videos 1920x1080 at 30 fps, 4 black mice each on a white background, yellow tape, tails in a climbing tube.
A person's totals for all 16 mice and frame-by-frame scoring for M05-M08 (xlsx: the frame numbers are OpenCV frame
indices; the 6-minute window starts at the first frame marked and runs 360 s of the camera clock in the `cam` csv).
Load cell per mouse at 80 Hz with the same clock (`Millis`).

**The sensor as a second reference.** iMOSS-AS re-implemented (band-pass 1-20 Hz, |g| > 0.792 g is a spike, spikes
under 1.8 s apart make the time between mobile; automatic start from the load) reproduces the paper: mean absolute
error 3.4 s against the person's totals, r 0.999; its start is 0.3 s after the person's. So the 12 mice without
frame-by-frame scoring use the sensor's window.

**Results** (per mouse, 360 s window): threshold 3.5 r 0.942, bias -5.0 s, limits -52 to +42 s, mean abs. error
15.9 s; chosen on the other three videos (3.5 three times, 4.0 once): r 0.909, bias -2.1 s, limits -60 to +55 s,
17.5 s, largest 86 s. The threshold chosen on the author's videos against AI labels turned out to be the best here
too. Seconds agreeing on the 4 frame-scored mice 91.7%. Worse: `shape_change` (held out r 0.80, 27 s) and frames
0.2 s apart (`changed_share_lagged`, r 0.74, 32 s; best near 1.5-2.0). The lag that helped freezing does not help
here (not explained; a guess: a struggling mouse's outline barely overlaps itself 0.2 s later, so the signal
saturates and struggle and swing look alike).

**Why the errors.** On the four frame-scored mice, seconds only Vole calls immobile have a smoothed signal of about
2.8 body areas per second (small real movements: the sensor calls 72% and 82% of them mobile on M06 and M07), while
seconds only the person calls immobile sit at 4.1-4.4 (the passive swing: the sensor calls 65-92% of them
immobile). Swinging moves more of the outline than a paw does, so the two cross over: lowering the threshold to catch
the small movements loses more swing, and raising it does the opposite. M07 (imipramine) is called 59 s too
immobile in 14 stretches over 2 s: an antidepressant's effect would be underestimated. A force sensor does not have
the problem (a steady swing hardly changes the load).

**Start.** Vole's start (present 5 s) is 0 s for all 16 mice: they sit on a shelf in the compartment before it is
pulled away. The owner's rig (mice hung one by one) does not show this. The window must start at release, not at
presence.

**How to apply.** A better signal must tell swing from movement (plan step T2: rigid move with rotation, and the
swing's regularity), not move the threshold. Judge any change on this benchmark (`score --signal NAME`), held out by
video, and against the sensor as well as the person. The rig moves a little between sessions; the person's TST2 boxes
held every mouse in all four.
