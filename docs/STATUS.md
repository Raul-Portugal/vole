# Where the project stands

Last updated: 2026-11-13, during the second working session. Read this first when resuming.
The contract is `docs/DESIGN.md`; the owner's brief is `docs/BRIEF.md`.

## In one paragraph

The design is approved. Milestone 0 (foundations) is **closed**: an independent reviewer checked
it, gave "pass with fixes", and the fixes are in (see "What the milestone 0 review found").
Milestone 1 (elevated plus maze end to end) is still about half done: the fast tracker, the zone
rules, the plus-maze measures, the exports and the run record all work from the command line and
have been run on the owner's three plus-maze videos. New this session: the harness checks zone
times and entry counts on full five-minute synthetic plus mazes, and that check found a real
weakness (an animal resting in one place for most of the test is lost; gap 1 below). There is
**no interface yet and no installer**. Nothing has been published; the repository is local only.

## What exists and how well it works

Every number below was produced in this session. "Synthetic" means videos drawn by our own
generator with exact answers; such numbers show the code does what was intended, not that it
works on animals. "Real" means recordings of real mice.

| What | Evidence | Kind |
|---|---|---|
| Video reading with exact timestamps | Every frame of the nine sample videos decodes once in order; 1,800 random seeks (200 per video) each returned exactly the requested frame. Dropped frames measured: Y-maze videos lose 2.8–3.2% of their time, two tail-suspension videos 0.8%, plus-maze none. | Real |
| Track file format | Round trip exact. A file written by the current code passes the `movement` package's own check and its velocity function runs on it (movement 0.18.0, in a separate environment; the automated test for this is skipped unless `movement` is installed). Files written before this session still load. | Test, run by hand |
| Project database and job queue | 26 tests incl. four processes claiming 60 jobs with none lost or doubled, resume after a simulated crash, and a worker that lost its job being refused when it reports late. Not yet used by any other code. | Test |
| Fast tracker, standard conditions | Body centre median error 0.8–1.1 mm, nose 3–4 mm, heading 1.0–1.5°, head and tail never confused, animal found in 100% of frames; 13, 13 and 12 of 13 acceptance bars met on the 12-second open field, plus maze and Y-maze (the Y-maze misses the distance bar by a hair: ratio 1.020 against a limit of 1.02). The bars now include zone times and entries, and a value the tracker does not report counts as a failure. | Synthetic |
| Fast tracker, hard conditions | 12-second videos. Position handled (about 1 mm error, 100% found): animal resting 70% of the video in one place, dropped frames, reflection, lighting drift, sensor noise, uneven light, glare, light animal on dark floor. But distance for a resting animal is over-credited under uneven light, glare and shadow (10, 7 and 17 cm per minute against a bar of 1) and under-credited behind an occluder (-30 cm per minute). Partly handled: dark animal on dark floor (97.5% found but 45% of frames marked doubtful, centre error 4.5 mm), shadow (3.5 mm), partial occlusion. **Not handled:** see "Known gaps". | Synthetic |
| Nose, tail base, heading from the outline | 570 human-labelled frames, each analysed alone: nose median 3.3% of body length (about 3 mm), 90th percentile 9.4%; heading 2.3°; head and tail confused in 1.9% of frames (0.9% on the three recordings whose failures were never inspected). | Real |
| Plus-maze measures | Match hand-calculated answers (15 tests); the reviewer's own point-in-polygon code gave the same zone times to four decimals. | Test |
| Zone times and entries after tracking, full 5-minute synthetic plus mazes | Three videos, each compared with the same measures computed from the true positions. (1) Animal moving between open and closed arms: worst zone time off by 0.14% of the test, all 18 entries right; but median centre error 3.0 mm, over the 2 mm bar (0.8 mm on the 12-second version). (2) Animal that settles in one closed arm for 93% of the test: **found in 5% of frames; 89% of the test reported as time not accounted for.** (3) Dark animal with a long rest: **found in 6% of frames.** In (2) and (3) nothing wrong is reported as fact (the frames are "not found"), but the result is unusable. | Synthetic |
| The owner's three plus-maze videos | Animal found in 99.6–100% of the 5-minute window; the arm placing the mouse is detected and the trial start set automatically (4.5–6.3 s). Zone assignment agreed with a blind labeller on **104 of 104** frames the labeller could judge; the labeller called a further 76 frames "on a line" (all within half a body length of a border by the tracker too), which are not scored. The labeller was an AI model looking at still frames, not a person. | Real |
| Speed | On one 1280×720 plus-maze video (331 s, 9,943 frames), machine otherwise idle, measured once each: **4.9× real time (147 frames/s) with the whole program confined to one processor core**; 4.0× when left free to use all cores, which is slower and not yet explained. The target is 5× on one core. | Real |
| Pose mode feasibility | A 4.5 M-parameter network on a 256×256 crop: 52 frames/s on one CPU thread (194 with default threads); usable model from 100 labels in 2.7 min (pretrained start) or 5.7 min (from scratch) without a GPU; error 3.0–3.7 px on two held-out mice against DeepLabCut's published 3.09 px. Pretrained weights were not needed. The general-model question is untouched. | Real |

Results for the owner's plus-maze videos (5 minutes from trial start, default entry rule;
distances assume 30 cm arms, which the owner has not confirmed):

| Animal | Open arms | Closed arms | Centre | Open / closed entries | Open-arm time, % of arm time | Distance |
|---|---|---|---|---|---|---|
| MIR369 | 16.3 s | 208.7 s | 75.0 s | 4 / 13 | 7.2% | 790 cm |
| MIR370 | 29.3 s | 222.5 s | 47.0 s | 4 / 8 | 11.6% | 703 cm |
| MIR372 | 2.8 s | 261.4 s | 35.7 s | 1 / 6 | 1.1% | 593 cm |

The entry rule changes the entry counts roughly fourfold on these videos: body centre with no
entry depth gives 17, 14 and 11 open-arm entries; the default (2 cm depth) gives 4, 4 and 1;
"80% of the body in the arm" gives 3, 3 and 1.

## Known gaps (each is recorded in the harness, so progress will show)

1. **An animal that rests in one place for most of the test is lost.** Above roughly 93% of
   the video in one spot, the animal is taken for part of the empty arena. Found by the new
   five-minute checks; two of three such videos fail. The owner's three real videos are not
   affected (found in 99.6–100% of the test window) but a sedated or freezing animal would be.
   A quick fix was tried and withdrawn because it made other cases worse; a better idea is
   written down. See `docs/notes/resting-animal-is-absorbed-above-93-percent.md`.
2. **Head and tail on real frames** are the wrong way round in 1.9% of single frames, against a
   bar of 0.5%. The tracker's whole-video pass, which should fix most of these, has not been
   measured on real video (it needs labelled consecutive frames, which we do not have yet).
3. **Implant cable.** The cable is taken for the tail in 29% of frames of the cable scenario.
   The body centre is unaffected (0.4 mm); nose and heading are wrong in those frames. Idea not
   yet tried: a cable's far end stays at one fixed point across the whole video, a tail's does
   not. See `docs/notes/cable-is-not-yet-told-from-tail.md`.
4. **Hand at the arena edge.** 16 frames of the hand scenario still give a position where
   there is no animal (fingertips on the floor before the arm is far enough in). On the real
   videos the gloved hand was handled correctly.
5. **Very low contrast** (animal 5 grey levels from the floor): found in only 38% of frames.
6. **Too many doubtful frames in dark-on-dark** (45%): the confidence score penalises the
   size changes that low contrast causes.
7. **Speed on one core is 4.9× real time**, a hair under the 5× target, and lower when the
   program is left to use all cores.
8. **Distance for a resting animal** is wrong under uneven light, glare, shadow and occlusion
   (see the hard-conditions row above).
9. The wide CSV repeats the unit in percentage column headers ("… (%) (%)").

## What has not been started

- The interface (PySide6), the first-run flow, screenshots.
- The installer.
- The arena fitting tool (the plus maze for the owner's videos was fitted by hand in
  `eval/tools/epm_real.py`).
- Milestones 2–7.

## Next steps, in order

1. **Fix the resting-animal failure** (gap 1) with the two-pass idea in the note, and use the
   empty seconds before the animal is placed when a video has them. This is background code:
   afterwards rerun `vole-eval run --suite single`, `--suite assay`, the real-frame nose test,
   `eval/tools/epm_real.py` and the blind zone check, and compare each with the stored results.
   Done when all three five-minute videos pass.
2. **Finish milestone 1:**
   a. (done) Zone-time and entry bars in the harness, on full five-minute synthetic plus mazes.
   b. Bring one-core speed from 4.9× to at least 5× real time on 720p
      (`eval/tools/speed_one_core.py`), and find out why using all cores is slower.
   c. Build the interface for the guided flow *Videos → Assay → Arena → Check tracking → Run →
      Review → Results* for the plus maze, calling `vole.pipeline`. Check every screen from
      screenshots.
   d. First Windows installer; measure its size and start-up time.
   e. Independent review of milestone 1, then report to the owner.
3. Then milestone 2 (confidence timeline, corrections, manual tracking and scoring, the
   two-minute validation check) as in `docs/DESIGN.md` section 13.

## What the milestone 0 review found (2026-11-13)

Verdict: pass with fixes. The reviewer reran the tests and the harness, checked three sample
videos frame by frame with its own code (timestamps identical to ffprobe; 126 seeks all exact;
dropped-frame counts as stated), and recomputed centre error and zone times by hand; all matched.

Fixed in this session:
- Track files used dimension names that the current `movement` package no longer accepts. They
  now use the current names (file format 2); older files still load.
- A harness bar was silently skipped when the tracker did not report the value it checks, and
  frames a tracker did not return were not counted as misses. Both now fail the bar.
- The bar on distance credited to a resting animal only caught too much, not too little. It is
  now two-sided.
- A job-queue worker that had lost its job to another worker could still overwrite the result.
  It is now refused. A job and its results can be stored in one step.
- Inconsistent figures in the two feasibility reports and one line of the design were corrected
  or marked. This file had called glare, uneven light and shadow "handled" without mentioning
  their resting-distance errors; that is now stated.

Not fixed, still open:
- The project database uses a mode (WAL) that is unsafe on network or cloud-synced folders,
  where lab data often lives; it should detect this and warn. One shared database connection
  will also not survive the interface using threads. Both matter when the interface arrives.
- The pose feasibility numbers cannot be rechecked: their raw outputs were never stored in the
  repository. The nose report's table of working sizes has no stored result either.
- The three open-field recordings kept as an untouched check influenced one tuning choice
  through their summary figures, so they are no longer fully untouched.
- The harness tells the tracker the animal's exact length; a 30–40% error in that length
  changed centre error from 0.8 to at most 1.1 mm in the reviewer's test, so this is minor.
- The seek test in the test suite compares the reader with itself; the reviewer's independent
  check passed, but that check is not part of the automated tests.

## Waiting on the owner (from `docs/DESIGN.md` section 16)

1. Manual scores or EthoVision/ANY-maze output for the sample videos. Without them, agreement
   with human scoring cannot be reported.
2. Real dimensions of the plus maze, Y-maze and tail-suspension box. Distances for the
   plus-maze videos currently assume 30 cm arms.
3. A hosted repository (private is fine). Until then only Windows is tested.
4. Licence: proceeding with BSD-3-Clause unless told otherwise; own FFmpeg build before any
   public release is recommended but not decided.
5. Scope: assuming mice and rats, recorded video only.

## How this session worked, for whoever continues

- The independent review of milestone 0 (one Opus subagent, medium effort) used roughly a
  sixth of a five-hour allowance. Plan the allowance before starting a review.
- Subagents (Opus or Sonnet at medium effort, as the owner asked) built the synthetic
  generator, the project database, the pose feasibility test and the blind labelling. Each was
  verified by running its tests and looking at its output. Usage limits interrupted them several
  times; an interrupted agent can leave a report with unfilled placeholders, so check before
  relying on one.
- The harness and the real labelled frames were both needed. Two changes that improved the
  synthetic numbers made real frames worse, and only the real-frame check showed it.
