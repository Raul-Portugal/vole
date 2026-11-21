# Review of the application and plan (session 20, 2026-11-21)

Approved by the owner on 2026-11-21 (order as suggested; decisions 2 and 3 as recommended). Progress is
recorded at the end of this file.

Basis: a user's written feedback (relayed by the owner), fresh screens of every step on the owner's
first plus-maze video and of the Behaviours window (`eval/tools/app_screens.py --maze plus|bh`), the
code of each step, the results folders the screens wrote, and one measurement made for this review
(the centre rule, section 1). Machine: Intel i5-13450HX, 16 logical cores, 16 GB, NVIDIA RTX 4060 laptop
GPU (8 GB).

## 1. Answers to the user's questions

**Changing the entry rule after running.** The results change by themselves: the Assay step's
settings only re-measure the stored tracking (`Session.set_assay` → `remeasure_all`); nothing is
tracked again. Changing the videos, the arena or the tracking settings does need a new run.

**"Open saved work" is greyed out.** It opens into an empty session only, so it greys out as soon as a
video is in the list, without saying why. Fixed in phase 1.

**Group and treatment.** Today both are free text. The group table and the group comparisons use
*Group* only; *Treatment* is just carried into the exported tables. The difference is not explained
and the two overlap. Phase 2 replaces them.

**Scale from a line of known length.** The plus maze takes its scale from the mean drawn length of
the two open arms (their ends are on the floor, so not stretched by the walls' perspective); moving
one handle changes the scale, and the screen shows the pixel length it used. A drawn reference line
is already how "your own test" is scaled. It is cheap and safe to offer it on every test as an
alternative (phase 4). It should not replace the box sizes of the four-corner fits (open field,
light/dark box), where the perspective correction needs the real width and length.

**The maze moved halfway through a batch.** Not possible today: the camera check finds the shift and
says to analyse those videos separately. A per-video fit can be added safely (phase 4): the code
already asks for the arena *per video* in several places.

**Does the entry depth apply to the centre?** Yes. The rule is symmetric: the animal changes zone only
once its body centre is 2 cm past the edge of the zone it is leaving, so coming from an open arm it
counts as in the centre only once 2 cm into the centre square, and on the way out it stays "centre"
until 2 cm into the next arm. The user's worry is real for **time in the centre**, not for entries.
Measured on the owner's stored tracks (this review; `assign_zones` as now against a variant in which
the centre is "wherever the animal is not in an arm", an arm being left as soon as the body centre
leaves it):

| Video | Rule | Open s | Closed s | Centre s | Open / closed entries |
|---|---|---|---|---|---|
| MIR369 | now (2 cm both ways) | 16.3 | 208.7 | 75.0 | 4 / 13 |
| MIR369 | centre = not in an arm | 10.0 | 181.5 | 108.4 | 3 / 14 |
| MIR370 | now | 29.3 | 222.6 | 47.0 | 4 / 8 |
| MIR370 | centre = not in an arm | 22.7 | 207.4 | 68.8 | 4 / 8 |
| MIR372 | now | 2.8 | 261.4 | 35.7 | 1 / 6 |
| MIR372 | centre = not in an arm | 0.0 | 253.2 | 46.8 | 0 / 8 |

Entries barely move; centre time rises by a third to a half, taken from both arm types. On the
Y-maze the same idea with the 85%-of-the-body rule is harmful: a mouse backing a little out of an arm
counts as leaving and re-entering it, same-arm returns go from 2-4 to 12-30 per video and alternation
falls from 57-72% to 27-33% (below what mice do). So: **keep the default for entries and alternation;
report centre time both ways** under two names, and explain the rule with a picture on the Assay step
(phase 8). (Basis: three plus-maze and three Y-maze videos of the owner, measured, no person's
scoring.)

## 2. What the review found beyond the feedback

- **Run "stuck":** while a pose model ran, the bar stayed at the tracker's last report (96%) for
  minutes, Pause could not reach the pose stage, and up to four videos each ran the model on every
  core (2.3x slower). An earlier session today fixed all three but left the fix uncommitted (phase 0).
- **Results folder:** a flat folder mixing the user's files with Vole's own (`project.sqlite`, `cache/`,
  `tracks/`, `arenas/`, `vole_session.json`), 5-8 files per video beside them, nothing saying what each
  file is. With 20 videos that is 120+ files at one level.
- **Behaviours are exported** (`behaviours.csv`, `behaviour_bouts.csv`, `patterns.csv`,
  `pattern_use.csv`, `pattern_bouts.csv`), but only by the Results step's *Export results* button; the
  Behaviours window has no export and does not say so, hence the user's impression.
- **Review strips are misaligned:** the zone strip starts after its "Zone" label, the found strip at the
  left edge, so the same moment is at two different x positions (and neither lines up with the slider).
- **Long explanatory text everywhere** (Assay, Arena, Results): good content, but always shown. It
  should be one line plus "more", so the screen shows what to do first.
- **Check tracking** looks at one video at a time, 8 frames of 150 px; it cannot be cancelled.
- **Results** is one 2,000-pixel scroll: measures, trust, entry rules, outline sensitivity, methods.
- **Speed:** up to `min(4, cores/2)` videos at once, each tracker capped at 4 OpenCV threads. Not
  adapted to memory (about 0.5 GB per worker) or to machines with more or fewer cores; the pose model
  never uses the GPU (ONNX Runtime CPU only), although PyTorch with CUDA is installed for training;
  the pose model decodes the video a second time.

## 3. The plan

Each phase ends with: the fast tests and lint, the sample tests, the screens of every test that the
phase touches (looked at, light and dark), and, where measures could move, the owner's plus-maze and
Y-maze runs compared with `eval/results/` (identical, or the change explained). Commit per phase;
STATUS and notes updated. Effort is a rough guess in working sessions.

### Phase 0. Land the run fix already made (small)
Pose model on its own share of the progress bar, Pause stops it, at most 4 threads per video. Verify
with a paused run on a real video, commit.

### Phase 1. Quick fixes (small, low risk)
- Videos step: words for every test ("Add the videos of your tests: mazes, open field, swim, tail
  suspension, social tests…").
- **A start screen** instead of a greyed button: *New analysis*, *Open saved work…*, and the last five
  results folders. Adding videos from a folder that already holds Vole's saved work offers to open it.
- Video table: **Enter moves down, Tab moves right** (Shift for back); paste a column from a
  spreadsheet; "fill down" for a selection.
- Review: all strips share one left gutter and the slider's extent, so one moment is one x position.
- Behaviours window: an *Export* button and a line saying where the files go.

### Phase 2. Describing the animals (small-medium)
Replace *Group* and *Treatment* with: **Group** (what the summary table and comparisons are split by)
plus **any columns the user adds** (sex, genotype, dose, day, cohort…), all exported; the group table
can be split by any of them. Old saved work maps Treatment to a column of that name.

### Phase 3. Choosing the test (medium)
A **catalogue** instead of one long list: tests grouped by what they measure (anxiety-like, memory,
despair-like, fear, social, reward, exploration, your own), each a card with a small drawing of the
apparatus and one line; a search box; the last test used first. Choosing one opens its settings and
full description on the right; citations behind "more". The entry-rule choice gets a picture of each
rule.

### Phase 4. Arena (medium; care needed)
- **Scale from a drawn line** of known length, offered on every test beside the current way; the run
  record says which was used.
- **Per-video fit:** when the camera check finds a moved maze, *Move the outline by the shift found*
  (one click) or *Fit this video on its own*; videos are listed by fit. Tracking, the batch queue's
  reuse, the run record and saved work already carry an arena per video; the work is the session
  holding a fit per video and the screens. Tests: a synthetic batch with a shift halfway.

### Phase 5. Check tracking (medium)
A **gallery over all videos** (12 frames each by default, more on request), each picture zoomed on the
animal (the whole frame on click, with arrows to step through), filters *all / not found / doubtful*,
and a heading such as "Animal found in 34 of 36 frames (3 videos)". Runs in the background, can be
stopped, worst videos first. Wording stays within what a sample can support.

### Phase 6. Run (medium)
- **"How the animal's points are found" as one choice** with what each gives and costs:
  *Outline only* (default; body centre, nose, outline; enough for zone tests) · *Vole's general mouse
  model* (built into Vole; adds ears and tail base, a more exact nose; recommended for nose-based tests
  and head dips; adds about as much time as the tracking) · *A model you trained or were given* ·
  *Label frames and train a model* · per video, *points from DeepLabCut or SLEAP*. The assay's
  recommendation is marked.
- **Stop and change:** Stop (keeps finished videos) on the whole run and per video; the model choice is
  available again once stopped; a video silent for a set time is offered to stop.
- A line saying what the computer is used for ("4 videos at a time, 4 threads each; pose model on the
  NVIDIA GPU").

### Phase 7. Review (medium)
- Right panel as a short **to-do**: (1) confirm the start (one *Start here* button; the frame nudges
  become arrow keys with the hint shown), (2) look at the N moments marked (Next / Previous, a counter),
  (3) fix a frame only when one is wrong (tools appear then). The current cards' long text goes behind
  "more".
- **Pose points drawn** when a pose model or imported points were used: every point in its own colour
  with a legend, and a *Show: outline / points / zones* toggle (also on Validate).

### Phase 8. The centre rule (small; measures)
Keep the default; add "time in the centre, counted whenever the animal is in no arm" beside the
current centre time in the plus maze, Y-maze and T-maze exports (two named conventions, as for
alternation); a picture of the rule on the Assay step; a note in `docs/notes/`. Checked on the owner's
videos and Sturman's 24 plus mazes; existing measures must stay identical.

### Phase 9. The results folder (medium; care needed)
```
Results/
  READ ME.txt                       what every file is, column by column
  summary.csv  summary.xlsx         one row per animal, every measure, group means on a second sheet
  measures (long).csv               for statistics software
  measure definitions.csv           each measure's plain definition and citation
  methods.txt
  per video/<video>/                frames.csv, path.png, heat map.png, run record.json, check, hand scoring
  behaviours/                       behaviours.csv, bouts, patterns, classifiers
  .vole/                            Vole's own working files (database, cache, tracks, arenas, saved work)
```
Old folders keep opening (a test with a folder in today's layout), and batch reuse keeps working. The
`.xlsx` needs `openpyxl` (MIT): licence noted before adding.

### Phase 10. Behaviours (large)
- **A player in the Behaviours window**: the video with the strips beneath; click a bout to jump to it;
  *Next / Previous bout* of a chosen behaviour; on each bout **Agree / Disagree**; a disagreement can
  become a hand label for training again (the user's checks improve the classifier).
- **Discovered patterns shown as clips**: for each pattern, six short examples (2 s loops, cropped on the
  animal) from different animals; the user can name a pattern or hide it; per-group use of each pattern
  as a small chart (share of time, bouts per minute) beside the existing tests, which already compare
  groups animal by animal. The window says plainly that patterns are not named behaviours.
- Exports as in phase 9.

### Phase 11. Speed (medium; measured before and after)
- **Measure first** on this machine: per stage (decode, background, tracking, pose, measures) on the
  owner's nine videos and a batch of Sturman's open fields, with 2, 4, 6 and 8 videos at once.
- Number of videos at once from cores **and free memory**, threads per video from what is left (never
  more than the cores; one video alone gets up to 4 threads, beyond which tracking was slower).
- **Pose model on the GPU** when there is one. Options: (a) ONNX Runtime's CUDA build using the CUDA
  libraries that come with PyTorch (training add-on), (b) the same network run in PyTorch. Packaged
  build: CUDA libraries add about a gigabyte, so the packaged build stays on the processor unless the
  owner wants a "GPU edition" (decision, below). Points from GPU and processor compared frame by frame
  (equal within a small tolerance), positions untouched.
- Pose model in the same pass as the tracker where possible (one decode instead of two).
- Measuring: the share rule's per-frame loop vectorised (it runs again for every rule and outline
  shift on Results); numbers identical.
- Acceptance: tracks byte-identical to today's on the owner's nine videos; time per video and per batch
  recorded in STATUS.

### Phase 12. Close
Screens of every test (`app_screens.py` all mazes), independent fresh-context review against the brief,
the design and this plan, packaged build rebuilt and its self-check, STATUS updated.

## 4. Suggested order

0 → 1 → 6 (with 11's measurements) → 5 → 7 → 9 → 10 → 2 → 3 → 4 → 8 → 11 (GPU) → 12.
Phases 0-1 fix what annoys every user; 6, 5 and 7 are the steps where users decide whether to trust the
tracking; 9-10 are what they take away. 4 touches the most code and goes later, with care.

## 5. Not planned, and why

- Re-analysing automatically when the arena or tracking settings change: a new run can take an hour;
  it stays a deliberate Start.
- Naming discovered patterns automatically: Sturman's raters showed the patterns only loosely match
  named behaviours (NMI 0.14); naming stays the user's, from the clips.
- Replacing the arm-length scale with a line: both are kept; the line is the option.

## 6. Decisions for the owner

1. Approve the plan (or reorder it).
2. GPU for the pose model in the packaged build: keep the build small and use the GPU only with the
   training add-on (recommended), or make a larger GPU edition.
3. Replace "Treatment" with user-added columns (recommended), or keep it as a fixed column.

## 7. Progress (session 20, 2026-11-21)

- **Phase 0** done: pose model on its own share of the progress bar, Stop reaches it, 4 threads per video.
- **Phase 1** done: words for every test; *Open saved work* never greyed (asks before setting the list aside);
  recent results folders offered while the list is empty; saved work found in the folder of videos just added
  is offered; the table types like a spreadsheet (Enter down, Tab right, paste a block, Ctrl+D fills down,
  Delete clears); Review strips share one time axis; Behaviours window *Save the tables*.
- **Phase 6** done: one choice of how points are found, the test's recommendation marked (pose model for the
  nose-based tests); *Stop* instead of Pause; a line on what the computer gives (threads, free memory, where
  pose models run).
- **Phase 5** done: Check on one video (12 frames) or all (6 each, worst first); close-ups on the animal,
  three animal lengths wide; filters (not found, hand in view); a large view with arrow keys.
- **Phase 7** done: numbered to-do (start, marked moments counted inside the window, fixing tools folded until
  needed); *Show* outline / pose points / zones; pose points in their own colours with a key.
- **Phase 9** done: `videos/<name>/` per video, `behaviours/`, `vole_files/` for Vole's own files (a folder
  made before keeps its layout), `READ ME.txt`, `measure_definitions.csv`. The `.xlsx` summary was left out
  (a new dependency for what the CSV already opens in Excel).
- **Phase 10** done: a player in the Behaviours window (bouts stepped through, *Yes, it is* / *No, it is not*,
  the share agreed, exported in `behaviour_bouts.csv` and saved with the work; strips click to seek); pattern
  examples as looping clips from different recordings, a name per pattern (exported), per-group bars.
  Not done: turning a "No" into a training label.
- **Phase 2** done: Group plus columns of the user's own (Treatment is one, kept for older work), means per any
  of them in the group table.
- **Phase 3** done: tests grouped by what they measure, search, the chosen test described beside its settings,
  measure definitions and "why this matters" folded.
- **Phase 4** done: a fit of its own for a video where the maze moved (*Move the outline by the shift found*,
  *Fit this video on its own*, *Use the shared fit again*; only that video is analysed again); a drawn scale
  line for the plus maze, Y-maze and T-maze.
- **Phase 8** done: "Time with the body centre on the centre" beside the centre time (plus maze v2, Y-maze v3,
  T-maze v2); `docs/notes/centre-time-depends-on-the-exit-rule.md`.
- **Phase 11** done in part: pose model on the graphics card (88.9 s -> 14.0 s on a 5.5-minute video, points
  identical; `docs/notes/pose-model-on-the-graphics-card.md`); videos at once from threads and free memory
  (`vole.machine`). Not needed: the outline-share rule takes 0.63 s on an 8-minute video (measured). Not done:
  the pose model in the tracker's pass (one decode).

**Checks at the close (2026-11-21):** fast test suite all passed (1 skipped), sample-video tests passed;
the owner's three Y-maze videos measured again from their stored tracks give the same 162 values with this
session's code as with the code before it (the stored tracks differ from `eval/results/ymaze_real/`, which
predates them: not caused by this work); packaged build rebuilt, self-check passed (150 s with tests running
beside it). Independent review (Sonnet, medium effort): pass with fixes; acted on: the graphics card falls back
to the processor if it fails mid-run, TF32 is turned off only while the pose network runs, a scale line without
its length no longer counts as a scale, the new centre time's wording says it is not checked against a person
and that short gaps are not bridged, a video's own fit names its own scale. Left: camera checks are not saved
with the work (the "moved by N px" hint comes back only when the Arena step compares again); a change to the
shared fit still clears every video's results.
Screens looked at: Videos, Assay, Arena (with the scale line), Check (one and all videos), Run, Review,
Behaviours. Nobody has used the new screens by hand.
