# Where the project stands

Last updated: 2026-11-13, end of the first working session. Read this first when resuming.
The contract is `docs/DESIGN.md`; the owner's brief is `docs/BRIEF.md`.

## In one paragraph

The design is approved. Milestone 0 (foundations) is built and tested; its independent review
has **not** been done yet. Milestone 1 (elevated plus maze end to end) is about half done: the
fast tracker, the zone rules, the plus-maze measures, the exports and the run record all work
from the command line and have been run on the owner's three plus-maze videos. There is **no
interface yet and no installer**. Nothing has been published; the repository is local only.

## What exists and how well it works

Every number below was produced in this session. "Synthetic" means videos drawn by our own
generator with exact answers; such numbers show the code does what was intended, not that it
works on animals. "Real" means recordings of real mice.

| What | Evidence | Kind |
|---|---|---|
| Video reading with exact timestamps | Every frame of the nine sample videos decodes once in order; 1,800 random seeks (200 per video) each returned exactly the requested frame. Dropped frames measured: Y-maze videos lose 2.8–3.2% of their time, two tail-suspension videos 0.8%, plus-maze none. | Real |
| Track file format | Round trip exact; opens in xarray with the `movement` layout. Not yet opened with the `movement` package itself. | Test |
| Project database and job queue | 24 tests incl. four processes claiming 60 jobs with none lost or doubled, and resume after a simulated crash. Not yet used by any other code. | Test |
| Fast tracker, standard conditions | Body centre median error 0.8–1.1 mm, nose 3–4 mm, heading 1.0–1.5°, head and tail never confused, animal found in 100% of frames; 9, 9 and 8 of 9 acceptance bars met on open field, plus maze and Y-maze (the Y-maze misses the distance bar by a hair: ratio 1.020 against a limit of 1.02). | Synthetic |
| Fast tracker, hard conditions | Handled (about 1 mm error, 100% found): animal resting 70% of the video in one place, dropped frames, reflection, lighting drift, sensor noise, uneven light, glare, light animal on dark floor. Partly handled: dark animal on dark floor (97.5% found but 45% of frames marked doubtful), shadow (3.5 mm), partial occlusion. **Not handled:** see "Known gaps". | Synthetic |
| Nose, tail base, heading from the outline | 570 human-labelled frames, each analysed alone: nose median 3.3% of body length (about 3 mm), 90th percentile 9.4%; heading 2.3°; head and tail confused in 1.9% of frames (0.9% on the three recordings whose failures were never inspected). | Real |
| Plus-maze measures | Match hand-calculated answers (15 tests). On a 12 s synthetic plus maze, measures from tracked positions match measures from true positions: zone times within 1% of the test, entries exact. | Test, synthetic |
| The owner's three plus-maze videos | Animal found in 99.6–100% of the 5-minute window; the arm placing the mouse is detected and the trial start set automatically (4.5–6.3 s). Zone assignment agreed with a blind labeller on **104 of 104** frames the labeller could judge; the labeller called a further 76 frames "on a line" (all within half a body length of a border by the tracker too), which are not scored. The labeller was an AI model looking at still frames, not a person. | Real |
| Speed | 3.2–6.4× real time on the 1280×720 plus-maze videos (the lower figures were measured while another process was using the CPU). Not yet measured per core. | Real |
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

1. **Implant cable.** The cable is taken for the tail in 29% of frames of the cable scenario.
   The body centre is unaffected (0.4 mm); nose and heading are wrong in those frames. Idea not
   yet tried: a cable's far end stays at one fixed point across the whole video, a tail's does
   not. See `docs/notes/cable-is-not-yet-told-from-tail.md`.
2. **Hand at the arena edge.** 16 frames of the hand scenario still give a position where
   there is no animal (fingertips on the floor before the arm is far enough in). On the real
   videos the gloved hand was handled correctly.
3. **Very low contrast** (animal 5 grey levels from the floor): found in only 38% of frames.
4. **Too many doubtful frames in dark-on-dark** (45%): the confidence score penalises the
   size changes that low contrast causes.
5. **Speed is not yet measured on one core**, and is below the 5× target when the CPU is
   shared.
6. The wide CSV repeats the unit in percentage column headers ("… (%) (%)").

## What has not been started

- The interface (PySide6), the first-run flow, screenshots.
- The installer.
- The arena fitting tool (the plus maze for the owner's videos was fitted by hand in
  `eval/tools/epm_real.py`).
- Assay measures inside the harness as acceptance bars (only one short synthetic check exists,
  in `tests/test_pipeline_export.py`).
- Milestones 2–7.

## Next steps, in order

1. **Independent review of milestone 0** by a fresh subagent against `docs/BRIEF.md` and
   `docs/DESIGN.md` (rerun the harness and tests, recompute some measures by hand). Fix what it
   finds. This closes milestone 0.
2. **Finish milestone 1:**
   a. Add assay-measure bars to the harness (time in zone within 1%, entries exact) on full
      synthetic plus-maze scenarios.
   b. Measure speed on one core; optimise if under 5× real time on 720p.
   c. Build the interface for the guided flow *Videos → Assay → Arena → Check tracking → Run →
      Review → Results* for the plus maze, calling `vole.pipeline`. Check every screen from
      screenshots.
   d. First Windows installer; measure its size and start-up time.
   e. Independent review of milestone 1, then report to the owner.
3. Then milestone 2 (confidence timeline, corrections, manual tracking and scoring, the
   two-minute validation check) as in `docs/DESIGN.md` section 13.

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

- Subagents (Opus or Sonnet at medium effort, as the owner asked) built the synthetic
  generator, the project database, the pose feasibility test and the blind labelling. Each was
  verified by running its tests and looking at its output. Usage limits interrupted them several
  times; an interrupted agent can leave a report with unfilled placeholders, so check before
  relying on one.
- The harness and the real labelled frames were both needed. Two changes that improved the
  synthetic numbers made real frames worse, and only the real-frame check showed it.
