# Tail suspension: review of the immobility engine and a plan to improve it

Written in session 33 (2026-12-04) at the owner's request. Status: **approved by the owner (session 33);
T0 done** (section 10). The engine is unchanged so far.

## 1. Outcome first

The engine works: it finds every mouse in 98-100% of its window, the 1-second immobility calls agree
with a blind labelling on 85-90% of 4-second moments when the threshold is chosen on other videos, and
it runs about 2.8 times faster than real time for four mice. **But its accuracy has never been measured
against a person**, it does not do what the design promised (take passive swinging out before
measuring), and its threshold depends on the frame rate and the set-up without the program helping
the user choose one. One public set of tail-suspension videos with a person's scoring exists (iMOSS,
2026: 16 mice, one lab, with a force sensor under each mouse), so a first real measurement is
possible. The plan below fixes these in order: first that yardstick, then the signal,
then swinging, then calibration on the user's own set-up, then (only if the bars are still missed) a
learned classifier.

## 2. How it works today

`vole.tracking.compartments` (tracker) and `vole.measures.immobility` (rule), the `tail_suspension`
definition in `vole.measures.definitions`:

1. The empty compartment is learned as each pixel's 90th-percentile brightness over 60 frames
   (brightness = largest colour value, so red tape is background).
2. The mouse is the pixels darker than half the empty compartment, cleaned of specks; "not found"
   under 0.4% of the compartment.
3. The movement signal `changed_share`: pixels that are mouse in this frame and not the previous one
   or the other way round, divided by the larger area, divided by the time between the frames
   (body areas per second).
4. Averaged over 1 s centred on each frame; immobile below **3.5**; immobile stretches under 1 s
   count as movement. Each mouse's window starts when it has been present for 5 s without a break.
5. Measures: time and % immobile over the whole window and the last 4 minutes, latency, longest
   stretch, number of stretches, time not accounted for.

## 3. Review

### 3.1 Validity (does it measure what people score?)

- **No person has scored a single second.** The threshold 3.5 was chosen against an AI model's
  labels of 180 strips of 8 still pictures 0.5 s apart from the owner's three videos (one labeller
  per video, 38 of 180 called borderline). Stills half a second apart cannot show a paw twitch, and
  they cannot tell a passive swing from a struggle, which is exactly the decision that matters. The
  85-90% figure is agreement with that labeller, not accuracy. (Measured: forced swim, which uses the
  same signal, agrees with four people on 92.6% of seconds; freezing with one person on 85-88%. Tail
  suspension has no equivalent.)
- **Passive swinging counts as movement.** The convention (Steru et al. 1985; Can et al. 2012) is that
  a mouse hanging passively is immobile. `docs/DESIGN.md` section 6.5 promises that "the body swinging
  as a whole, without changing shape, is removed first". It is not: the swing-free signal
  (`shape_change`, which only shifts the previous outline by whole pixels and ignores rotation) was
  tried, did not agree better with the AI labels, and is not used. The threshold was instead raised
  until most swinging fell under it (3.5 body areas per second, against a still mouse's 0.2-1). The
  price is that small real movements (a hind-paw kick, a head turn while hanging) under that level
  are called immobile. Nobody has measured how much this is.
- **Tail climbing is not seen.** Some strains (C57BL/6 in particular) climb their own tail; labs either
  put a tube over the tail or leave such mice out. A mouse that has climbed and holds still reads as
  immobile. The program neither flags nor counts climbing.
- **The start of each mouse's window** is "present for 5 s". The experimenter's hand counts as mouse
  if it is dark; five of twelve mice have a latency to the first immobility under 2 s (0.0-1.8 s),
  either a real still moment after release or the hand's release not being seen. Not checked, and
  latency is a reported measure.
- **Bout counts are unstable.** A single threshold with a 1 s average flickers around the threshold
  (MIR357: 22 stretches). Latency and longest stretch inherit this; DBscorer found the longest bout
  its weakest measure against people (r² 0.52).

### 3.2 Accuracy

- What is known: found in 97.9-100% of each window; held-out agreement with the AI labels 86.4, 90.0,
  85.0% (kappa 0.73, 0.80, 0.70); immobile 44-63% of the window (55-90% in the last 4 minutes), in
  the usual range for mice. The DESIGN bar ("r ≥ 0.90 against a person") cannot be judged.
- What the signal looks like (measured this session on the stored tracks of the three videos, body
  areas per second, per mouse): 10th percentile 0.1-0.9, median 2.0-3.4, 90th 7.4-11. The threshold
  sits near each mouse's median, inside the bulk of the distribution, not in a valley between still
  and moving: small changes in the threshold move the result a lot (held-out thresholds chosen were
  3.0, 4.0, 3.0).
- **Repeated frames bias two of the three videos.** Every compartment shows no change at all on 169
  and 254 frames of the first and third videos (1.7% and 2.6%: the camera repeated a frame), and 0 on
  the second. A repeated frame reads as perfectly still, which pulls the 1 s average down a little on
  those videos and not on the other: a small bias that differs between recordings.

### 3.3 Generality (will it work on another lab's set-up?)

- **Frame rate.** Comparing consecutive frames makes the noise at the outline's edge grow with the
  frame rate, so the threshold does too (EthoVision's own manual says thresholds must fall as the
  sample rate rises; DBscorer converts every video to 15 fps). Freezing already moved to frames a
  fixed 0.2 s apart for this reason (`changed_share_lagged`, AUC 0.94 against 0.82-0.88); tail
  suspension and forced swim did not.
- **Set-up.** Forced swim needed 1.75 where tail suspension uses 3.5; each set-up needs its own
  threshold, and today the only help is Validate's comparison after the user has scored a mouse by
  hand and typed thresholds until it matches.
- **Background.** A mouse that hangs in the same place for over nine tenths of the video would be
  lost (drawn test); fine on the owner's videos. Front-view rigs with a light mouse, or a mouse in
  front of a busy background, are untested.

### 3.4 Efficiency

Not a problem. About 12 ms per frame for four compartments at 1280x720 including decoding (2.8x
real time, measured once with other work running); three signals are computed where one is used.
Batch runs several videos at once. Nothing in this plan should slow it by more than about half.

### 3.5 Usability

The user sees a timeline per mouse with the signal against the threshold, can score a mouse by hand on
Validate and see agreement and kappa, and can try another threshold without tracking again. Missing:
the program does not propose a threshold from the user's scoring, does not say how sure a result is
(how much of the window sits close to the threshold), and does not flag climbing or a late hand.

## 4. Public data with people's scoring

There is no tail-suspension equivalent of Sturman's forced-swim set (several people, many videos).
One usable set exists; the rest are videos without scoring. Checked this session by listing the files
(not by downloading the videos):

| Set | What it has | Use |
|-----|-------------|-----|
| **iMOSS** (Frontiers in Behavioral Neuroscience 2026; github.com/addy9908/iMOSS, release V1.0.0, MIT; paper CC BY 4.0) | 4 side-view videos at 30 fps, 4 mice each in compartments (16 male C57BL/6J, 8 saline and 8 imipramine, tails in a climbing tube), 6 minutes, 330-370 MB each. A person's **frame-by-frame** immobility for one video's 4 mice (M05-M08, xlsx in the release); a person's **total** immobile time for all 16 (0 to 193 s, in the repository's threshold table); a **force sensor** under every mouse at 80 Hz (their automated scoring from it matches the person's totals with R² 0.997). Three people scored M05-M08; only one person's files are published as far as the listing shows. | The yardstick for T0-T4: totals on 16 mice, seconds on 4, the force sensor as a dense second reference (an instrument, reported apart from the person). Saline against imipramine is a check that the drug effect is found. |
| Zenodo 2701965 (Bo Zhang 2019, CC BY 4.0) | TST.zip, 3.0 GB: 18 MPEG videos named normal (6), model (6), honokiol (6). No scoring, no description. | Group differences only (a stress model against normal, and its treatment): the effect's direction, not accuracy. Fetch a few videos by range requests if wanted. |
| TST Score Helper (eNeuro 2026, Buckley lab, CC BY 4.0) | 109 trials scored by two people, but only two example videos and four score files are published as supplements (not checked). | Possibly two more scored videos; check at T0. |
| DBscorer (Nandi et al. 2021, GPL-3.0) | One unscored sample video (18 MB). Their 20 scored videos are not published. | A different camera to try the tracker on. |
| DSAAN (Meng et al. 2024) | Annotated TST and FST videos used in the paper; no link found. | None. |

So the honest position after T0 will still be **one lab, one person, 16 mice**. That is far better than
none, but not enough to claim generality; every result will say so. Asking authors for data is out
(the owner's standing choice), and the lab provides no scoring.

## 5. How others do it

Measured or published, with sources in `docs/research/tst-immobility-survey.md`:

- **Strain gauge** (Steru 1987; Med Associates, BIOSEB): immobility is force under a threshold for a
  short minimum (e.g. 200 ms). A steady sideways swing changes the vertical force little, so these
  devices largely ignore swinging by construction.
- **EthoVision "mobility"**: the share of body pixels changed between samples, with immobile / mobile /
  highly mobile thresholds (examples 2% and 10%); the manual says thresholds depend on the sample rate.
  This is Vole's signal.
- **DBscorer** (Nandi et al. 2021, eNeuro, open source): change in silhouette **area** per second at
  15 fps; threshold chosen by ROC on 60% of videos (0.78% for tail suspension), ignoring 3 s around
  each change of state because people disagree there; tail climbing prevented with a tube. Against
  manual scoring on 20 tail-suspension videos: % immobile bias +5.4 points, limits -7.4 to +18.2,
  r² 0.87; latency r² 0.83; longest stretch r² 0.52. Area change, unlike pixel overlap, hardly moves
  when the mouse swings without changing shape.
- **ConductVision** (commercial, no validation published): separates high-frequency struggling from
  low-frequency sway by a power spectrum, and counts swing episodes.
- **Learned**: DSAAN (Meng et al. 2024, threshold-free network, 92.5% accuracy on tail suspension);
  DeepLabCut points plus a small classifier for forced swim (Labuschagne et al. 2020: r 0.97 with a
  rater, EthoVision 0.95); 3-D CNNs on forced swim (~89%). None published its tail-suspension data.
- **iMOSS** (2026, open hardware and code): a force sensor per mouse at 80 Hz, threshold chosen by a
  random forest (0.79 g), totals against a person R² 0.997; the paper compares video tools (DBscorer,
  EthoVision) and finds the sensor better. Its scored videos are the yardstick of section 4.
- No peer-reviewed video method that separates passive swing from struggle was found.

## 6. The improved engine (design)

The idea: keep the outline-based tracker (fast, found in 98-100%), but measure **how the mouse's body
deforms**, not how much of its picture moves, on frames a fixed time apart, decide with hysteresis,
calibrate on the user's own scoring, and flag what the measure cannot see.

1. **Signal on frames a fixed time apart.** Use the 0.2 s lag already used for freezing, so the
   threshold no longer depends on the frame rate; repeated frames (identical in every compartment)
   are skipped, not read as stillness.
2. **Swing taken out.** Before comparing, line the earlier outline up on the current one with a rigid
   move: shift **and rotation** (from the outline's moments, refined by a small search; the mouse
   hangs from a fixed point, so the pivot is the top of the outline). The residual, the part of the
   body that changed shape, is the deformation signal. Two more features describe the swing itself:
   how far the centre moves, and how much of that movement is a regular back-and-forth (power in a
   narrow band around the pendulum's frequency, found per mouse from its own centre track). A
   struggle is broadband and deforms the body; a swing is regular and rigid.
3. **Hysteresis and minimum stretches.** Two thresholds (enter immobility below the lower, leave above
   the higher) and minimum stretches for both states, so a single twitch does not cut a long immobile
   stretch in two unless the convention asks for that. Bout counts and the longest stretch become
   stable.
4. **Calibration on the user's set-up.** On Validate, once one or two mice are scored by hand (2 minutes
   each is enough to start), "Suggest a threshold" chooses the thresholds that best match the scoring
   (ROC, leaving out 1.5 s around each change of state, as DBscorer does), shows the match on the mice
   not used to choose, and saves the threshold with the study. The run record keeps it.
5. **How sure each result is.** Per mouse: the share of the window within a margin of the threshold
   ("borderline time") and the result at the two ends of that margin, so a user sees which mice to
   check by hand.
6. **Flags.** Tail climbing (the outline reaches up to the tape, the body's top end is near the
   suspension point, or the body's height falls under half its usual length for over 2 s): time
   climbing per mouse, a warning, and an option to leave such mice out. The hand: a large region
   entering from the top edge before the mouse settles; the window starts when it has gone.
7. **A learned option, only if needed.** If rules 1-6 miss the bars on people's data, a small
   classifier on per-second features (the deformation, swing, area change, centre speed, shape) with
   the existing tree classifiers (`vole.behaviour.classify`), trained on public scored videos and
   offered beside the rule, never replacing it silently. Side-view pose points (paws, nose) only if
   that also falls short: it needs a new labelled side-view model.

## 7. Bars (what "better" must mean)

Measured on people's scoring the threshold was not chosen on (held out by video, and by lab where
there are two):

- % immobile per mouse: r ≥ 0.90 with the people's mean, mean bias within ±5 points, and the
  software no further from the people's mean than one person is from the others.
- Seconds: agreement with the majority at least what one person reaches against the others (kappa on
  1 s bins reported).
- Latency and longest stretch reported against people with limits of agreement (no bar yet: there is
  no published human baseline).
- The same video at its own frame rate and halved: % immobile within 2 points.
- No change to forced swim and freezing unless they are measured better on their own people's data
  (Sturman forced swim, BehaviorDEPOT freezing).
- A perfect tracker must pass: the bars are computed with the same rule on the same frames.

## 8. Steps, in order

| Step | What | Done when |
|------|------|-----------|
| T0 | **A yardstick.** Fetch iMOSS (section 4): the release's scoring files and sensor tables (12 MB), then the video with frame-by-frame scoring (TST2, 350 MB), then the other three one at a time (1.4 GB in all; 28 GB free). A benchmark tool `eval/tools/tst_imoss.py` that tracks each video, lines the person's frame numbers and the sensor up with Vole's timestamps, and records per mouse (total, %, latency, longest) and per second (agreement, kappa) against the person and against the sensor (`eval/results/tst_imoss/`). Threshold chosen leaving each video out. Run today's engine on it: the first real accuracy figure. | Today's engine measured against a person, recorded. |
| T1 | Signal on frames 0.2 s apart; repeated frames skipped; hysteresis and minimum stretches. | Bars of section 7 compared with T0; frame-rate check passes. |
| T2 | Swing taken out (rigid move with rotation) and the swing features. Checked on the people's data and on a drawn test of a swinging, then struggling, mouse. | Better than T1 on people's data, or kept off with a note saying why. |
| T3 | Calibration from the user's scoring on Validate; borderline time per mouse. | Tests through the page; screens looked at. |
| T4 | Tail climbing and the hand at the start, flagged. | Checked on the people's videos and the owner's; drawn tests. |
| T5 | Only if bars are missed: the learned per-second classifier. | Held out by lab. |
| T6 | Forced swim re-measured on Sturman with the new signal; STATUS, VALIDATION.md, a note, methods paragraph wording. | Recorded; release notes. |

Steps T1-T4 touch the compartment tracker and the immobility rule only; the run record carries a new
assay version, so old results reproduce exactly.

## 9. What this needs from the owner

Approval of the plan, and of downloading iMOSS (about 1.4 GB; the 3 GB Zenodo set only if group
checks are wanted, and then a few videos at a time). Nothing else: no scoring is asked of the lab.

One thing the owner could choose to add, not needed: if anyone in the lab ever scores even two or three
of their own mice by hand on Validate, the calibration of step T3 turns that into the lab's own
threshold, and it becomes the first check on the lab's own set-up.

## 10. Progress

**T0 done (session 33, 2026-12-04).** `eval/tools/tst_imoss.py` (prepare, track, score), data in
`eval/data/imoss/` (1.4 GB), results `eval/results/tst_imoss/`, note
`docs/notes/tail-suspension-against-a-person-and-a-sensor.md`, `docs/VALIDATION.md` section 5b. Today's engine
against one person on 16 mice of another lab: threshold 3.5 r 0.942, mean abs. error 15.9 s, bias -5.0 s; held out
by video r 0.909, 17.5 s, bias -2.1 s, limits -60 to +55 s; 91.7% of seconds on the 4 frame-scored mice. The bars of
section 7: r and bias met; limits of agreement wide; no second person, so the "no further than a person" bar cannot
be judged. The force sensor (iMOSS-AS rebuilt) is at 3.4 s: the yardstick for what is possible.

What T0 changes in the plan:
- **T1 changes.** Frames 0.2 s apart did worse here (held out r 0.74), so T1 keeps consecutive frames and treats
  the frame rate another way (normalise the edge noise by the frame rate, or resample to a fixed rate, measured on
  this benchmark and Sturman's forced swim with the video's frames halved). Repeated frames and hysteresis stay.
- **T2 is the main step.** The errors are swing (signal about 4.2, person immobile) against small real movements
  (about 2.8, person mobile): a single threshold cannot separate them. Swing removal (rigid move with rotation, the
  swing's regularity) is judged here against the person and the sensor; the sensor also gives dense labels for
  all 16 mice (an instrument, reported apart from the person).
- **T4 gains a case.** The start must be the release: on iMOSS the mice sit on a shelf, and Vole's start was 0 s
  for all 16.

**T1 done (session 33).** Tail suspension (definition version 3) uses `changed_share_30`: frames about 1/30 s apart,
slower videos scaled by (gap x 30)^0.32; frames repeated by the camera left out when two or more compartments show it.
Halving iMOSS's frame rate moved immobile time 17.9 s per mouse on average before, 3.4 s after (largest 13 s; the
bar "within 2 points" is 7 s of 360: met on average, missed by 2 of 16 mice). iMOSS numbers unchanged at 30 fps; owner's blind
check held out 88.1, 90.0, 86.7% (was 86.4, 90.0, 85.0). Hysteresis and a minimum mobile time: no gain, dropped.

**T2 tried, nothing shipped.** Lining the swing up (shift and rotation), filled holes, body without tail, limbs, area
change: none better than today's outline held out (16.5 s); brightness inside the mouse 15.6 s; eight signals combined
and trained on the load cell 12.6 s, not shipped (one lab, an instrument's labels). The swing differs in time (regular,
decaying), not in shape: a period detector is the one T2 idea left, worth a day at most. A second person's scoring
(TST Score Helper, two trials): two people agree on 92-94% of seconds; Vole 91.7% against the iMOSS person.

Next, in order: T4 (start at release: iMOSS's shelf; flags for climbing and a hand in view), T3 (threshold suggested
from the user's own scored strips on Validate: the honest answer to a swing that differs between rigs), T6 forced swim
re-measured with the frame-rate signal, then the period detector if time allows.

**Outside review (session 33, day 2).** Fixed: clock jumps left out, a warning under 12 fps, specks scaled to the
picture (all tested; the owner's results unchanged). Tried: pendulum rhythm, no gain. **Found: optical flow inside the
mouse with its rigid swing subtracted (`flow_res`) is the T2 answer**: iMOSS held out 10.9 s per mouse (outline 14.4 s
on the same frames), r 0.976, limits -31 to +29 s, 96.5% of seconds with the person; owner's blind strips held out
89.8-95.0% (shipped 86.7-90.0%). Next: T2b, put it in the compartment tracker as the tail-suspension signal
(definition version 4), with a frame-rate correction (15 fps reads 6 s more immobile), the flow cropped to the mouse
for speed, and the bars re-measured (iMOSS, owner's blind strips, the forced swim of T6 as a separate check). Then T4
and T3.

**T2b done.** Tail suspension version 4 measures `flow_residual` (threshold 0.30). iMOSS held out 8.2 s per mouse, r
0.988, limits -21 to +23 s (bars of section 7: r >= 0.90 met, bias within 5 s met, limits now narrower than two people's
-30 to +39 s elsewhere); owner's blind strips 91.6% at the iMOSS threshold; frame-rate halving 2.0 s per mouse (bar met
on average, 1 of 16 mice over 2 points). Next: T4 (start when the hand or shelf lets go: rule measured, see the note),
then T3, T6.

**T4 done (version 5).** The start is the release: centre drop of 0.3 sizes with over 1.2 times the area before
(hand or shelf). iMOSS 14 of 16 within 0.9 s of the load cell, own-window error 9.5 -> 8.2 s (bias +4.3 -> +0.6 s);
owner's 12 starts each where the glove leaves (looked at). Climbing flag (`body_height`, `shortened_time`, warning over
10 s): no false alarm on 28 mice; no climbing video to show it catches one. The "late hand" needs no flag of its own:
the release moves the start past it.
**T3 done.** Validate suggests a threshold from the user's scoring (best agreement, 1.5 s margins, checked on the
mice not used when two or more are scored), used on request and kept with the study; Review gives each mouse's time
near the threshold and the result at 0.8 and 1.2 times it. Tests and screens; no person has used it.
**T6 done.** Forced swim version 3 uses the flow signal at 0.225: Sturman held out 10.4 s (was 20.0 s), r 0.987,
93.8% of seconds. Bars of section 7 met on both tests with people's data (T5, the learned option, not needed). What
is left: a person scoring the owner's mice on Validate, and a video of a mouse that climbs.
