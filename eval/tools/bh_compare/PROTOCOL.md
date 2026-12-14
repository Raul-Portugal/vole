# Behaviour comparison: what every tool's adapter must do

Plan: `docs/BH-COMPARE.md`. Shared code: `common.py` (Vole's environment). An adapter is a script
`eval/tools/bh_compare/<tool>_run.py` run with the tool's own Python (`eval/envs/<tool>/Scripts/python.exe`),
plus whatever it needs; it only reads the inputs below and only writes under `eval/out/bh_compare/preds/<tool>/`.
Scoring is never done by the adapter: `common.py` scores every tool the same way.

## Inputs

**Sturman** (single mouse, top view, 25 frames/s; open field `oft` 20 videos, plus maze `epm` 5 videos):
`eval/out/bh_compare/inputs/sturman_<test>_<video>.npz` and `inputs/manifest.json` (video lists, behaviours).

- `time_s` (T,) seconds of each row (from the video's own timestamps); row k is a video frame.
- `points` (T, 13, 3) float32: x, y (pixels), likelihood, in this order: nose, headcentre, neck, earl, earr,
  bodycentre, bcl, bcr, hipl, hipr, tailbase, tailcentre, tailtip (Sturman et al.'s own DeepLabCut output;
  bcl/bcr are the body's left/right sides, hipl/hipr the hips).
- `labelled` (T,) bool: rows inside the stretch all three people scored. Outside it the label is unknown:
  never train on those rows, never judged there.
- `label_<Behaviour>` (T,) bool: at least 2 of 3 people marked the behaviour (spaces in names become `_`).
  oft: Supported, Unsupported, Grooming, Rearing (= supported or unsupported). epm: Head_Dip, Stretch,
  Rearing, Grooming.
- Videos (if the tool insists on one): `eval/data/sturman/<video>.mp4`.

**CalMS21** task 1 (two mice, top view, 30 frames/s): `eval/data/calms21/npz/train__*.npz` (70) and
`test__*.npz` (19): `keypoints` (T, 2, 2, 7) = (frame, mouse, xy, point), `scores` (T, 2, 7), `annotations`
(T,) 0 attack, 1 investigation, 2 mount, 3 other. Mouse 0 is the resident (the one scored), mouse 1 the
intruder. Points: nose, left_ear, right_ear, neck, left_hip, right_hip, tail_base. Frame size 1024 x 570.
Videos exist only for some test files (`eval/data/calms21/videos/`); do not depend on them.

## Protocols and outputs

Output files: `eval/out/bh_compare/preds/<tool>/<protocol>/<video>.npz`, one bool array per behaviour named
exactly as the behaviour (`Supported`, `Head_Dip`, `attack`, ...), length T (the input's rows), and where the
tool gives one, the probability `p_<Behaviour>` (float32). Rows the tool could not judge: False (and NaN
probability).

| protocol | train on | predict | behaviours |
|---|---|---|---|
| `lovo_oft` | 19 open-field videos | the 20th, each in turn | Supported, Unsupported, Grooming |
| `lovo_epm` | 4 plus-maze videos | the 5th, each in turn | Head_Dip, Stretch, Rearing, Grooming |
| `curve/f<fold>_n<n>` | `common.curve_splits(oft videos)` "train" (1, 2, 4, 8, 16 videos) | its 4 "test" videos | Supported, Unsupported, Grooming |
| `transfer_oft_epm` | all 20 open-field videos | all 5 plus-maze videos | Rearing, Grooming |
| `transfer_epm_oft` | all 5 plus-maze videos | all 20 open-field videos | Rearing, Grooming |
| `calms21` | the 70 train files | the 19 test files | attack, investigation, mount (of mouse 0) |

The curve splits, written out for tools that cannot import `common.py`:
`eval/out/bh_compare/inputs/curve_splits.json`.

## Rules (fairness)

1. **The tool's own defaults**, as its documentation tells a user to work: its features, its classifier, its
   settings. Write every setting used into `preds/<tool>/settings.json`.
2. **A choice the tool leaves to the user** (a probability threshold, a minimum bout length, a window size) is
   made on the training videos only (for example by the tool's own cross-validation on them, or its
   documented default) and written down. Never look at a predicted video's labels before its prediction is
   saved.
3. **One binary classifier per behaviour**, unless the tool's normal use is multi-class; then say so.
4. **Point mapping**: map Sturman's or CalMS21's points onto the tool's expected skeleton, nearest anatomical
   match; a point the tool expects and the data lacks is given as missing (zero confidence / NaN), never
   invented, unless the tool cannot run without it, in which case write how it was filled. Write the mapping
   into `settings.json`.
5. **Timing**: wall seconds for training (per model) and for predicting (per video) into `settings.json`.
6. **Traps**: record in `preds/<tool>/notes.md` anything that could make the tool look worse or better than it
   is (frame offsets in its output, its own smoothing, rows dropped, a fallback it took silently, warnings).
   Check the output length equals T for every video.
7. No downloads beyond Python packages into the tool's own environment. If the tool tries to fetch a model or
   data at run time, stop and report it.
8. Limit threads (the machine is shared): at most 6 processor threads per tool (`OMP_NUM_THREADS`,
   `n_jobs`), no graphics card.
