Summary: forced swim version 3 measures the motion inside the mouse with its drift taken out (`flow_residual`, threshold 0.225): on Sturman et al.'s 10 videos, held out, floating time within 10.4 s of four people's mean (largest 20 s, r 0.987; version 2's outline 20.0 s, largest 35 s, r 0.943) and 93.8% of seconds with their majority (people with each other 89.2%).

(Earlier summary, version 2: on 10 Sturman et al. (2020) forced-swim videos the outline-change signal with threshold 1.75 agrees with four people's majority on 92.6% of seconds (people with each other 89.2%); the tail-suspension threshold (3.5) would be far off.)

**Set-up.** Top view (left half of each 1280 x 480 video), one compartment around the beaker (`BEAKER` in `eval/tools/fst_sturman.py`, the same place in all ten), dark mouse on white water, the compartment tracker with polarity dark. Found in 100% of every window, ~20 s per video.

**Labels.** `eval/data/sturman_labels/AllFSTLables.csv`: "Floating" bouts and start/end marks spelled three ways (`Start_End`, `Start/End`, `StartEnd`). Two files lack an end mark (Oliver on FST_1 and FST_3); a person whose marks do not span 300 s is left out of that video, not given a window of a few seconds. People differ a lot: one person's total is on average 29 s from the other three's mean (largest 91 s).

**Threshold.** Error in floating time against the people's mean is lowest at 1.75-2.0 share of the body per second (14.2 s at 1.75 over all ten) and rises fast either side (35 s at 2.5, 111 s at 3.5). Chosen with each video left out it is 1.75 or 2.0, mean absolute error 20.1 s, r = 0.94. Water shimmer and swimming strokes change the outline less than a struggling hanging mouse does, hence the lower value.

**Last 4 minutes** (session 10). Many labs score only minutes 2-6. Over that part alone, with the same
held-out thresholds (chosen on the whole 6 minutes): software against the people's mean 15.8 s on
average (mean +2.6 s, largest 33.6 s, r = 0.944), seconds agreeing with the majority 90.8%; each person
against the other three 24.9 s. Both forced swim and tail suspension now export "last 4 minutes"
measures (`from_s=120` on an immobility measure) beside the whole window.

**How to apply.** Forced swim uses `vole.measures.forced_swim` (threshold 1.75). Another camera, beaker or frame rate needs its own check against a person. In the application, forced swim must not inherit the tail-suspension threshold.

**Version 3 (session 33, T6).** The tail-suspension flow signal on the same ten videos (`fst_sturman.py --signal
flow_residual`, results `eval/results/fst_sturman/summary_flow_residual.json`): held out by video, threshold 0.225
chosen every time; floating time mean abs. error 10.4 s (bias -1.0 s, largest 20.3 s, r 0.987), 93.8% of seconds with
the majority; last 4 minutes 9.9 s (largest 19.4 s, r 0.979), 92.0%. The error rises fast away from 0.225 (0.20 and
0.25: 15 s; 0.15 and 0.30: 40 s), sharper than tail suspension's. The 1/30 s outline (`changed_share_30`) gains little
(18.1 s). Tracking with the flow: 25-41 s per 6-minute video (was about 20 s). The forced swim's drift is the swing's
counterpart: the rigid move is taken out, so a floating mouse carried by the water counts as floating.
