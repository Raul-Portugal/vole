Summary: tail-suspension immobility is now measured from the motion inside the mouse with its rigid swing taken out (version 4, `flow_residual`, threshold 0.30): against a person on iMOSS's 16 mice (another lab) held out r 0.988, 8.2 s per mouse, limits -21 to +23 s, 97% of seconds, where the outline signal of versions 1-3 was 17.5 s with limits -60 to +55 s; the outline cannot separate a passive swing from small movements, the flow can.

(Earlier summary, versions 1-3: against a person on iMOSS's 16 mice (another lab, never used to choose anything), tail-suspension immobility with the shipped threshold 3.5 gives r 0.94 and a mean error of 16 s per mouse (17.5 s held out), but a force sensor gets 3.4 s; the errors come from the passive swing reading higher than small real movements, so no single threshold on the outline signal can fix them; lining the swing up, filling holes or cutting the tail off does not either (session 33, T2), and a person differs from another person by about two thirds as much. What does separate them is the motion inside the mouse once its rigid swing is taken out (optical flow): 10.9 s held out, and 96.5% of seconds.)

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

**Frame rate (T1, session 33).** Consecutive frames make the threshold depend on the frame rate: the same iMOSS videos
at 15 fps read 17.9 s more immobile per mouse on average (3 to 54 s) at 3.5; the matching threshold at 15 fps is 2.8.
The outline's edge flickers once per comparison, so per second it grows with the frame rate. Tail suspension now uses
`changed_share_30`: each frame against the last distinct frame about 1/30 s before (at 60 fps, two frames back), and
under 30 fps the rate scaled by (gap x 30)^0.32 (exponent fitted on iMOSS halved): 15 fps then within 3.4 s per mouse
of 30 fps (largest 13 s); 60 and 120 fps give the 30 fps value on drawn tests. Frames 1/15 s apart at every rate would
be exact (0.6 s) but cost accuracy at 30 fps (held out 18.9 s against 16.5 s). At 30 fps the signal equals
`changed_share`, so every iMOSS number above is unchanged. Tail suspension definition version 3; old track files
without the signal fall back to `changed_share`.

**Repeated frames.** The owner's camera repeats a frame now and then (near-duplicates, not bit-identical: comparing
pixels found none). A frame where every compartment's outline is unchanged, after one where something changed, needs
two or more compartments to be told from a still mouse; it is left out (189, 0 and 267 frames on the three videos;
-4.7 to 0 s per mouse; blind check held out 88.1, 90.0, 86.7% from 86.4, 90.0, 85.0). With one compartment a repeat
cannot be told from stillness. Hysteresis and a minimum mobile stretch gained nothing (totals 15.7-17.5 s against
15.9 s) and were dropped.

**Swing (T2, negative).** `eval/tools/tst_features.py extract|analyse`, results `features_analysis.json`. Held out by
video, mean abs. error per mouse: outline as today 16.5 s; outline after lining the previous frame up by shift and
rotation 17.0; holes filled 19.3; tail and tube cut off 29.0; rigid move from moments 27.2; area change (DBscorer's
signal) 24.6; limbs only 36.3; brightness change inside the mouse 15.6 (best single, small gain). A swinging mouse
also bends and turns its head, so lining it up leaves as much change as a paw moving under the body. A logistic
combination of eight signals trained on the load cell's labels of the other videos reaches 12.6 s (r 0.961, limits
-39 to +38 s) but M07 stays +53 s: trained on an instrument of one lab, not shipped. The swing is not in the outline;
what tells it apart is time (a regular back-and-forth that decays), not yet tried.

**People against people.** TST Score Helper (Triplett et al. 2026, CC BY 4.0) publishes two people's frame scoring of
two trials (`eval/data/tstscorehelper/`): 91.9% and 93.9% of seconds agree (kappa 0.84, 0.63), totals 11.4 and 5.3 s
apart; on 109 trials two scorers differ with limits -30 to +39 s. Vole against the iMOSS person: 91.7% of seconds,
limits -60 to +55 s: seconds as close as two people, totals about 1.6 times as wide. Their rule counts "pendulum
swinging from momentum" as immobile too. Their two movies are streamed only; not fetched.

**Outside review, acted on (session 33, day 2).** Three fixes: a comparison across a jump in the video's clock (more
than 2.5 usual frame times) is left out (it would divide a bounded change by a long time and read a moving mouse as
still; the owner's videos have none); a warning under 12 fps (`changed_share_30` on iMOSS with frames dropped: 15 fps
3.5 s per mouse from 30 fps, 10 fps 6.5 s, 7.5 fps 9.1 s, 5 fps 15 s too immobile); the speck size (40 px) now for a
picture 720 rows tall and scaled by area (iMOSS 1080 rows: 90 px; 15.9 -> 16.1 s, nothing else moved; old records keep
40). Pendulum rhythm (`tst_features.py rhythm`: the acceleration of the centre or the body's angle fitted as a
pendulum over 1 s, more outline change allowed when the rest is small): no gain (held out 14.4 s with the angle, 15.7
s with the centre, against 14.4 s for the outline on the same grid).

**Optical flow inside the mouse works** (`tst_features.py flow`, `flow-owner`; results
`eval/results/tst_imoss/outside_review.json`). Dense flow (OpenCV DIS, fast preset, compartment at half size) from
the previous frame, inside the previous outline; the best rigid move of the whole mouse (shift and turn) fitted and
subtracted; the mean of what is left, in body sizes, per second, 1 s mean (`flow_res`). Held out by video on iMOSS:
r 0.976, mean abs. error 10.9 s, limits -31 to +29 s (outline 0.94, 14.4 s, -46 to +48 on the same frames); seconds
96.5% with the person (kappa 0.90; outline 91.7%, 0.77) and 96.3% with the sensor; M07 +5 s (was +59), worst M01 -20
s (was -54). Thresholds chosen 0.113-0.141. On the owner's blind strips, chosen on the other two videos: 89.8, 93.3,
95.0% (kappa 0.80, 0.87, 0.90; shipped 88.1, 90.0, 86.7), thresholds 0.09-0.12: one default looks possible across
the two labs. Why: the outline sees a swing as a big change and a paw under the body as a small one; flow sees the
paw as motion that the rigid fit cannot explain, and the swing as motion it can. Flow of the whole mouse without the
rigid fit is worse than the outline (20.5 s): the subtraction is what matters. At 15 fps: 9.6 s against the person,
but 6 s more immobile than at 30 fps on average (4 of 16 mice over 2 points, largest 34 s): needs its own frame-rate
check before shipping. Cost: 150-490 s per 6-minute video on the processor for the flow alone (other jobs running);
cropping to the mouse would cut it. Not yet in the application.

**In the tracker (T2b, version 4).** `vole.tracking.compartments.flow_residual`: the same frame pairs as
`changed_share_30` (about 1/30 s apart, repeats skipped, clock jumps left out), DIS on a crop around the mouse (its
box widened by 0.3 of its size) at half size, rigid fit, residual over the size and the time, slower videos x
(gap x 30)^0.2 (iMOSS at 15 fps then within 2.0 s per mouse of 30 fps; fitted on those same videos). The crop puts the
values higher than the whole-compartment experiment (best threshold 0.30 instead of 0.12): thresholds of the two do
not mix. iMOSS, product tracker, held out by video: r 0.988, bias +1.1 s, limits -20.6 to +22.9 s, mean abs. error
8.2 s, largest 27 s (thresholds chosen 0.30-0.32); at 0.30 7.5 s, 97.4% of seconds (kappa 0.90), 8.3 s against the
sensor. Owner's blind strips at 0.30 (chosen on iMOSS only, never on these): 91.6% (kappa 0.83), where version 3's
3.5 (chosen on these strips) gets 89.4%; 0.20 to 0.40 all give 90.5-93.9%; held out within the owner's videos 89.8,
95.0, 93.3%. The owner's mice move -7.5 to +7.7 points; latencies under 2 s from five mice to one. Time: about 310 s
per iMOSS video (4 mice, 1080 rows) against about 210 s without the flow. Only tail suspension computes it
(`CompartmentParams.flow`, asked for by the pipeline when the test's rule uses it; part of the batch's reuse key).
Tracks made before it fall back to version 3's rule (`changed_share_30` at 3.5) with a warning in the results. A drawn
test shows the reversal on a mouse-sized block (outline: swing 3.08 against paw 0.48; flow 0.066 against 0.127) but
not on a larger one: the real videos are the evidence, not the drawing.

**The start at the release (T4, tail suspension version 5).** iMOSS's mice sit on a shelf until it is pulled away; the
owner's are held by a gloved hand at first. Both join the mouse's dark outline: the start (present for 5 s) came
6-9 s too early on iMOSS, up to 4 s on the owner's (17 s for one mouse, where an arm in the compartment started it).
`compartments.release_time`: within a minute of the presence start, the first moment the centre drops by 0.3 of the
mouse's size and stays down for 3 s, while the dark area in the second before was over 1.2 times the area 0.5-3 s
after. A struggling mouse dropping back after curling up drops as far but has no such extra area (at most 1.12 times
on 51 such drops on both sets); a test with only the drop rule took struggles for releases. iMOSS: 14 of 16 within
0.9 s of the load cell's start (median 0.73 s early), 0.4-0.5 s before the person's first mark on 3 of the 4
frame-scored mice; the 2 others (one of them the fourth scored mouse) show no extra area (6.6 and 9.5 s early, as before). Immobile time in Vole's own window against the
person, at 0.30: 8.2 s per mouse, bias +0.6 s (was 9.5 s, +4.3 s: the seconds on the shelf counted as immobile). Owner's
12 mice: every moved start looked at on the frames, each where the glove leaves; immobile 0.0 to +2.1 points, latencies
2-4 s shorter (MIR359 1.8 -> 62.4 s: the hand-held seconds had been its first immobile stretch). Old records reproduce
with the presence start (`start_at_release` False when the record lacks it); only tail suspension moves the start.

**Climbing (T4).** No public video with a mouse climbing its tail was found (iMOSS used tubes). The flag is the
plan's rule, measured only for false alarms: the outline's height (`body_height`, a new track signal) under half its
usual for over 2 s, `shortened_time` per mouse, a warning over 10 s. iMOSS: at most 0.2 s on any mouse; the owner's 12:
0 s. Whether it catches a real climb is not shown.

**Calibration and borderline (T3).** Validate's "Suggest a threshold from my scoring" (`vole.calibration`): every
threshold of the box tried on the mice scored by hand, 1.5 s around each change the person marked left out, best
mean agreement over the mice; with two mice or more each is checked with the threshold chosen on the others; the
threshold is kept with the study (it is the rule's threshold). Review says, per mouse, the seconds within 20% of the
threshold and the immobile time at both ends (owner's MIR357: 43 s near it; 167 to 206 s against 188 s). Nobody has
scored a mouse with it: tests and a stand-in scoring only.
