# Second review of the application, and plan (session 21, 2026-11-24)

Basis: the owner's notes from running the application (nine points, below), the code of each part
named, two independent read-only audits made for this review (batch runs; the Behaviours, Review and
Validate screens), and the existing records in `docs/STATUS.md`. Nothing was changed in the code.
Nothing below has been measured yet unless it says so; each phase starts by measuring.

Status: **approved by the owner on 2026-11-24**, order as in section 2, with two changes:
- **Watching the video with the tracking drawn and the zones found is important** to the owner. So
  nothing of the watching is removed: Validate's "Watch the whole video" features (the zone filled, its
  name beside the picture, the strips, Next/Previous difference) are moved into Review's player, which
  becomes the one place to watch; only "Track by hand" goes (into the check as "more frames").
- **DeepLabCut SuperAnimal**: make Vole able to use it through the user's own DeepLabCut installation and
  tell the user how, if viable; skip if not. Route (a) is built first, (b) on the same path.

## 1. The owner's points, one by one

### 1.1 Nose and tail swapping quickly (simple tracker) — agree, and it is a known gap never measured

The tracker guesses each frame's head end from the outline, then decides for the whole video at once
(`tracking/classical/tracker.py:362`, `_resolve_head_tail`): a dynamic programme that rewards keeping
the heading from one frame to the next, weighted by how well the two frames' body axes line up.
**Where it fails:** when the outline is nearly round (rearing seen from above, grooming, curled up,
two animals touching) the body axis turns by up to 90° between frames, the "line up" weight falls to
zero, the link between frames is cut, and each frame is decided by its own weak evidence (the
narrower end, the tail). That gives exactly a fast back-and-forth. Several animals use the same
function per animal (`multi.py:472`), with split outlines during contacts, where it is worse.

STATUS gap 2b already says: head and tail are the wrong way round in 1.9% of single real frames, and
the whole-video pass, meant to fix most of them, **has never been measured on real consecutive
frames**. We do have such frames now: Sturman's 44 videos with DeepLabCut's nose and tail base on every
frame (`eval/data/sturman_dlc/`), and UDMT/DAMM for several animals.

Plan (phase 3):
- **Measure first**: on Sturman's 20 open-field and 24 plus-maze videos, the share of frames where
  Vole's nose is nearer DeepLabCut's tail base than its nose (where DeepLabCut is sure), and the number of
  *swap episodes* (a reversal that reverses back within 1 s), per minute. This becomes a recorded bar.
- **Fix the link between frames**: compare the two ends as *points* (does this frame's nose lie near
  the last frame's nose or its tail base?), not only as axis directions. A nose tip barely moves in
  33 ms even when the outline's axis spins, so the link survives round outlines. Carry the last
  confident heading across round or missing frames (up to about 1 s) instead of cutting the chain.
- **Say "not sure" instead of flickering**: where the ends cannot be told (round outline, no
  movement, no visible tail), keep the decided heading but lower the nose's confidence, so nose-based
  measures and behaviour features can leave those frames out, and Review can list long stretches.
- The pose model's own nose and tail are decided per frame and can swap too: apply the same
  continuity check to them (exchange the model's two ends where that agrees much better with the
  neighbouring frames), recorded in the run record.
- Body centre does not change; nose, tail base and heading do. Per CLAUDE.md: harness `single` and
  `assay`, the real-frame nose test, the owner's plus-maze videos and Sturman against DeepLabCut, all
  before and after; exploration and behaviour results move and must be re-recorded.

### 1.2 Batch runs stuck at a percentage, or failing for some videos — agree, highest priority

The audit found concrete causes; the first two fit the report best:

1. **The computer going to sleep during a long batch.** Nothing keeps Windows awake. After waking,
   every video that was running has "made no progress for 10 minutes" by the window's clock, so its
   worker is stopped and the video marked failed with the words "the file may be damaged"
   (`app/batch_runner.py:164-172`). Exactly the videos in progress at the time fail.
2. **Stages that report no progress**, so the bar freezes: building the frame index (done three
   times per video with a pose model), learning the empty arena, the multi-animal passes after
   tracking, learned identity on the processor (reports only every 100 training batches, and with four
   videos at once each PyTorch uses every core), loading the pose model, measuring and saving. The bar
   sits at about 0%, 50% (pose), 85% (identity) or 99% (saving). Past 10 minutes of silence the video
   is failed even though the worker is working.
3. **The keep-alive thread dies on one database error** (`batch.py:298-308` catches only the
   "run lost" error; "database is locked" or a disk hiccup kills it), after which the video is taken
   back and restarted from 0% by another worker, with no limit on how often. Likely when the results
   folder is on a network drive or OneDrive (the default results folder is beside the videos), where
   SQLite's WAL mode is not safe.
4. **A worker left running after the window crashed** keeps its video marked "running" forever.
5. **The graphics card running out of memory** when several videos learn identity at once; that
   error is not caught (`multi.py:585` catches only `ValueError`), so the video fails.
6. Damaged or unusual files (some AVI/MJPEG): a decode that silently yields nothing, then the
   10-minute failure. Not verified on a real file.
7. Two smaller faults: Stop during identity training saves the run as *done* (and it is reused later);
   a worker's crash message is thrown away (output to devnull, no crash log).

Efficiency found on the way: the video is indexed three times and decoded twice with a pose model;
the pose model is loaded again for every video; threads are oversubscribed (OpenCV 4 + FFmpeg "auto"
+ PyTorch all cores per worker); the window re-reads every run's full settings every 300 ms.

Plan (phase 1), each with a test that proves it:
1. Keep the computer awake while analysing (`SetThreadExecutionState`), and treat a gap of more than
   30 s between the window's checks as a sleep: reset the clocks, fail nothing.
2. Every stage reports progress with its name ("learning the empty arena", "telling the mice apart",
   "saving"); the window shows the stage. "Stuck" is decided by the heartbeat (the worker is alive)
   plus a time budget per stage scaled by the video's length, not by the bar alone.
3. The keep-alive survives database errors (retry; only "run lost" ends it); at most two restarts per
   video, then a plain-words failure.
4. Workers stop when the window is gone; the window takes back runs of dead workers from earlier
   windows.
5. One frame index per video (built once, cached in `vole_files/cache/`), passed to every reader.
6. A thread budget per worker (PyTorch, FFmpeg, ONNX Runtime, OpenCV) so the total stays near the
   core count; the pose model kept loaded between videos in a worker.
7. One graphics card shared by one worker at a time (the others use the processor); out-of-memory
   falls back to the processor or leaves the contacts listed for review, never fails the video.
8. The database kept off network and cloud drives (a local copy or a safer journal mode), with a
   warning on the Videos step.
9. Saving into a temporary folder then renaming; a crash log per worker; Stop during identity marks
   the run stopped.
10. A file that decodes much less than it lists fails at once in plain words ("convert this file"),
    not after 10 minutes.
11. **Measured before and after**: a batch of Sturman's open fields and the owner's nine videos with
    2 and 4 at once, a one-hour 1080p video, a three-mouse UDMT video with identity on the processor,
    and a simulated sleep. Tracks byte-identical; time per video recorded.

**Asked of the owner (optional, would help):** if the results folder of the batch that failed still
exists, its `vole_files/project.sqlite` records which videos failed and the message each got. Telling
me where it is (or whether the laptop slept, or the folder was on a network/OneDrive drive) would
confirm which cause it was. The fixes above are needed either way.

### 1.3 Pose points not drawn for several animals — agree, a plain bug

The pose model does run on every animal (`pose/run.py:143`), and the points are in the files. The
Review player, for a social test, draws each animal's outline, centre and nose and then returns before
the pose points are drawn (`app/page_review.py:1105-1109`; `page_social.py:65`, `draw_animals`). Fix
(phase 2): draw every animal's pose points in that animal's colour (point identity by marker shape, so
four animals × several points stay readable), with the same "Points" switch; the same on Validate's
player and the Behaviours player. A test that renders a two-animal pose result and counts the drawn
points.

### 1.4 Clicking a marked moment jumps to its end — partly agree

For one animal, "Next / Previous" on Review already lands on the *start* of a marked stretch
(`page_review.py:759-779`). The jump to the *end* is the **Contacts** card of tests with several
animals, and it is deliberate (`page_social.py:172`, `session.py:576`): the names are judged after the
contact. The owner's point still stands: you want to see the contact happen. Other lists land on the
start but with no lead-in and nothing highlighted, and a click on a coloured strip lands wherever the
pointer is, rarely on a stretch's first frame.

Plan (phase 2), one behaviour for every list (Review's marked moments, contacts, corrections,
Validate's differences, behaviour bouts, pattern bouts):
- go to **1 s before the start**, highlight the stretch on the timeline, and remember which item is
  selected (Next/Previous move by item, not by position, so the lead-in does not trap them);
- for a contact: play from 1 s before, pause automatically 0.5 s after the end, where the names are
  judged; a small "Go to the end" button; the help text reworded;
- a click on a coloured block of a strip goes to that block's start.

### 1.5 Using DeepLabCut's best model — agree, with a choice to make

What exists: importing DeepLabCut's results `.csv` (single and multi-animal) or SLEAP's analysis
file, one video at a time. What "DeepLabCut's best model" means changes the work:

- **(a) The lab's own trained DeepLabCut project** (its best snapshot). Recommended: Vole runs the
  user's own DeepLabCut installation as a separate program (the user points to the DeepLabCut
  environment once, and to the project's `config.yaml`), on each video of the batch, then imports the
  points automatically. It works for every DeepLabCut version (TensorFlow 2.x and PyTorch 3.x), on the
  lab's own GPU set-up, adds no dependency to Vole, and is licence-clean (DeepLabCut is LGPL, called
  unmodified). The batch queue treats it as one more stage (with the GPU slot from 1.2). Turning
  DeepLabCut 3 models into Vole's own format (ONNX) is possible later but tied to their network code
  and to full-frame input, so not first.
- **(b) DeepLabCut's pretrained SuperAnimal-TopViewMouse model.** Its weights are licensed for
  academic, non-commercial use and may not be redistributed, so Vole cannot ship them
  (`docs/notes/licence-boundaries.md`). The same route as (a) lets a user who has DeepLabCut installed
  run it on their own machine under its licence; Vole would say so on screen. We could then compare it
  with Vole's own general model on Sturman's videos (as `pose_transfer_sturman.py`), so the user is told
  which is better on what.
- In both: import for a whole folder at once (DeepLabCut's file names start with the video's name),
  not one dialog per video.

### 1.6 Behaviours that separate two groups; the Behaviours window — agree, with a caution

The computation largely exists: discovery compares groups pattern by pattern (permutation test over
animals, Benjamini-Hochberg correction, Hedges' g; `behaviour/discover.py:406-452`). **None of it is
shown**: the window prints one sentence listing the patterns with q < 0.05, and the effect sizes the
window tells the user to read are not on screen or in any exported file.

The caution: "find the behaviours that best separate my groups" is a search, and with 8-12 animals per
group and 20 patterns the best-looking difference is large by chance alone. So the ranking must show,
beside each effect size, its 95% interval (resampling animals), the corrected q, whether the pattern is
stable across fits, and how large the *largest* difference is when the group labels are shuffled (the
same permutations already run). Then a user sees "this is bigger than chance would give" or not. On
the diazepam set this matters: saline against 3 mg/kg was p = 0.055 overall and no pattern survived
correction. A classifier that predicts the group from pattern use (held-out accuracy) is a natural
addition but easy to over-read with few animals; I'd add it only with the same shuffled-label baseline.

The window itself (audit): everything is visible at once (adding, teaching, scoring, results,
discovery; about 25 paragraphs of grey text); discovery is at the bottom; patterns are never drawn on
the video's strips; the patterns table looks editable and is not linked to the clips; "speed +1.3 SD"
is jargon; the player advances one frame per 33 ms tick whatever the frame rate (against the project's
rule that time comes from timestamps); the "Bouts of" list was empty with "0 bouts" on the recorded
screens although behaviours existed (to be checked); the label drawn on the picture is cut off;
discovery has never been looked at in a screen.

Plan (phase 5): three tabs with one line of steps on top — **1 Behaviours** (add a rule, open a
classifier, teach one, score by hand), **2 Watch** (section 1.7), **3 Groups** ("What separates my
groups": named behaviours, discovered patterns and the classic measures in one ranked table; per row
share per group, effect size with interval, q, stable or not, a dot per animal by group; the shuffled
baseline as a line; "Watch typical bouts from each group" opens them in Watch; exported as
`group_differences.csv`). Patterns get plain descriptions ("moving fast, stretched out, near the
wall") instead of SD numbers, and can be named or hidden.

### 1.7 See behaviours on the whole video, not as small clips — agree

Today a pattern's clip is 10 frames spread over one bout, cropped, looped fast, with no time before
or after and no sign of where it starts or ends (`behaviour_player.py:318-349`).

Plan (phase 5, Watch tab): the full video, wide, with strips beneath on one time axis: one lane per
named behaviour and a **Patterns lane** colouring each discovered pattern's bouts; lanes ticked on and
off; a list of bouts (start, end, length, your verdict); choosing a bout goes 2 s before it, plays to 2 s
after and stops, with the bout's span marked on the strip and its name on the picture while it lasts;
N/P bout by bout, Y/N verdicts, speed, loop. Choosing a pattern lists its bouts across all videos (the
"typical examples" become the first rows). Small looping clips stay only as an optional overview
strip, because seeing six instances side by side is still the quickest way to judge whether a pattern
is one thing; clicking one opens it in the player. Playback by timestamps.

Also (phase 6) a **labelled video export**: an MP4 of a video or of selected bouts with the tracking,
pose points of every animal, zones and behaviour/pattern names drawn, for talks and for checking with
colleagues (written with Windows' own encoder, never libx264; see the licence note).

### 1.8 Review and Validate overlap — partly agree

Agree: **"Track by hand"** on Review (click the animal every 0.5-5 s) is a second, denser version of
the blind check, and **"Watch the whole video"** on Validate repeats Review's player. (Owner's decision:
watching stays, in one place, Review; "Track by hand" goes.)

Disagree that the check is now redundant because the whole video can be watched: watching with the
tracking drawn invites agreement and gives no number. The blind two-minute check gives a median error
in cm for the methods section; scoring by hand gives agreement on the measure itself (kappa), which is
what a reviewer asks for. Neither can be had by watching (`docs/notes/the-check-is-blind-and-measures-
the-tracker.md`).

Plan (phase 4):
- **Review = "Watch and fix"**, the one place to watch: the video with the tracking drawn, the zone
  the animal is in filled and named beside the picture, the strips, the start, the marked moments,
  contacts, fixes, and (once scored by hand) where you and the software differ, with Next. Everything
  Validate's "Watch the whole video" offered moves here (owner, 2026-11-24: watching is important).
- **Validate = "Measure accuracy (optional, for your methods)"**: the blind check and scoring by
  hand, nothing else, with one line saying what each gives and that it can be skipped. "Track by hand"
  becomes "check more frames" inside the check.
- A known flaw to fix in words or order: scoring by hand *after* watching the tracking is not blind.
  Validate says so, and offers itself before Review the first time a video is opened.

### 1.9 The application in general

Beyond the points above (phases 1-6 cover efficiency and safety): Review's side panel hides "2. Look at
the marked moments" below the fold at the smallest window; explanatory text is still long in places;
"Continue without checking" on Validate is easy to miss; behaviour strips show a pointing hand over
empty lanes. Phase 7 is a screen-by-screen pass on all tests (screens in both themes, every list's
jump checked, discovery screens added to `app_screens.py --maze bh`).

## 2. The plan, in order

| Phase | What | Size | Why this place |
|---|---|---|---|
| 1 | Batch safety and efficiency (1.2) | medium-large | Losing or failing analyses unattended is the worst problem; touches every run |
| 2 | Quick fixes: pose points for every animal (1.3), every list goes to the start with a lead-in (1.4), behaviour player by timestamps, the empty "Bouts of" list, cut-off label | small | Plain bugs, low risk |
| 3 | Head and tail: measure on Sturman's 44 videos, then fix the link between frames, "not sure" ends, the pose model's ends (1.1) | medium | Touches the tracker: full before/after checks |
| 4 | Review = watch and fix; Validate = optional blind measurement (1.8) | medium | Removes duplication before the Behaviours work reuses the player |
| 5 | Behaviours window: steps as tabs, Watch with lanes and bouts in context, Groups with effect sizes, intervals and the shuffled baseline (1.6, 1.7) | large | Builds on phases 2 and 4 |
| 6 | DeepLabCut model through the user's own installation, folder import; labelled video export (1.5, 1.7) | medium | After the batch stages exist (phase 1) |
| 7 | Close: screens of every test, an independent fresh-context review, packaged build rebuilt and self-checked, STATUS | medium | As at every milestone |

Each phase ends with its tests, lint, a commit and STATUS updated.

## 3. Not planned, and why

- **Removing the blind check**: it is the only source of an accuracy number on the user's own videos.
- **Shipping DeepLabCut's SuperAnimal weights**: their licence forbids it.
- **A "best separating behaviours" list without uncertainty**: it would report chance as findings.

## 4. Decisions for the owner

1. **DeepLabCut**: (a) your lab's own trained DeepLabCut model, run through your DeepLabCut
   installation (recommended first); (b) also SuperAnimal through the same route; or both.
2. **Review and Validate**: remove "Track by hand" and Validate's "Watch the whole video" as proposed
   (recommended), or keep them.
3. **Order**: as in section 2 (recommended), or something first.
4. Optional: where the results folder of the batch that stalled is, and whether the computer slept
   or the folder was on a network or OneDrive drive.

## 5. Progress (session 21, 2026-11-24)

Built the same day as approved, in the order of section 2. What each point became, and how it was checked:

- **1.2 Batch runs** (phase 1): see `docs/notes/batch-runs-must-survive-sleep-and-silence.md`. Checked: 15 new tests
  (an hour's sleep simulated, the keep-alive through database errors, a worker left behind, two restarts then a
  plain failure, every stage reported, the frame list read once per video, a save that fails leaves nothing that
  looks finished); unchanged results on the owner's three plus-maze videos (84 values) and Sturman's 20 open fields
  (481 numbers), identical to the record. Not reproduced on the owner's own failed batch (its folder was not given).
- **1.1 Head and tail** (phase 3): see `docs/notes/head-and-tail-need-the-ends-to-stay-put.md`. Measured for the
  first time on real consecutive frames: open field 4.4% -> 0.35% of frames the wrong way round against DeepLabCut,
  plus maze (not used to choose) 8.3% -> 2.3%; quick swaps 5.1 -> 0.8 and 8.3 -> 2.3 a minute. A jump of the body
  centre cuts the link (several animals). The pose model's own ends are kept in order too, without letting the
  tracker overrule a sure model. Rechecked after it: zone measures of all 44 videos identical; drawn tests miss the
  same bars as before (2 single, 8 assay); several mice unchanged (DAMM five clips 75-94% found, names right 73-90%;
  UDMT 8 of 117 contacts listed; no unlisted name change on either); packaged build's self-check passed. Not built: marking frames whose ends cannot be told as "not sure" for Review.
- **1.3 Pose points of every animal** (phase 2): drawn in the point's colour, ringed in the animal's. Test.
- **1.4 Lists** (phase 2): every list (marked moments, contacts, differences, corrections, bouts, strip clicks) goes
  to a second before the stretch, marks it, and moves by item (`app/stretches.py`); a contact plays through and
  stops half a second after it, with "Play it again" and "Go to the end".
- **1.8 Review and Validate** (phase 4, with the owner's change): Review is the one place to watch: the zone the
  animal is in filled and named under the video, speed 0.5-4x, differences with a hand scoring (D / P), a note that
  scoring after watching is not blind, and "Save a labelled video…" (1.7). Validate measures: the blind check,
  scoring by hand, and tracking by hand (moved from Review). Compartment tests still watch on Validate: their
  Review has no player yet.
- **1.6 / 1.7 Behaviours window** (phase 5, screens built by a subagent on a tested session layer, looked at in
  both themes): three steps. Watch: the video with a lane per behaviour and a Patterns lane on one time axis, a
  list of bouts (a pattern's across all videos, most typical first), each played from 2 s before to 2 s after,
  N / P / Y / X / Space, speed, loop; small clips only as an optional overview. Groups: what separates two groups,
  patterns, behaviours and the test's measures ranked by Hedges' g with a 95% interval against the chance line
  (the 95th percentile of the largest |g| with group labels shuffled), p and Benjamini-Hochberg q, a dot per
  animal, "Watch typical bouts"; at least three animals a group; `group_differences.csv`. Patterns described in
  words, not standard deviations. Not built: hiding a pattern.
- **1.5 DeepLabCut** (phase 6): "Run DeepLabCut…" on the Run step runs the user's own installation as a separate
  program (checked first: version, graphics card), with the lab's project (`config.yaml`, the snapshot it names)
  or SuperAnimal-TopViewMouse (downloaded by DeepLabCut under its own licence; said on screen); then one set of
  choices for every video. "Points from a folder of results…" does the same for files made elsewhere. Tested with a
  stand-in DeepLabCut (none is installed here): never run against a real one. A multi-animal file still gives its
  first animal only.
- **Independent review** (fresh context): pass with fixes. Fixed: the pose model's ends could be overruled by the
  tracker over long stretches; a measure without spread got the smallest p and lowered the others' q; a results
  file could go to the wrong video (`mouse1` taking `mouse10`'s) and an old file could be taken after a failed run;
  a stopped labelled video was kept as finished, and an encoder that opens but cannot encode was not caught; a
  run's folder could fail to be renamed while a scanner held a file (now retried); smaller ones.
