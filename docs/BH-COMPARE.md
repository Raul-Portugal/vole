# Behaviour identification: Vole against the other tools (comparison report plan)

Written in session 37 (2026-12-14) at the owner's request ("write up the plan and start on it; keep going
autonomously"). Status: **approved by the owner (session 37); finished 2026-12-23** (section 9).

## 1. Purpose

The social-tracking report (`eval/tools/si_compare/`, session 32) answers "where is the nose, and are the
names kept?". This report answers the next question a lab asks before choosing a tool: **does it find the
behaviour a person finds, how many labels does that take, and does it find a drug effect without labels?**
The result is one HTML page in the same style (numbers embedded, charts drawn in the page with a table view
under each, no outside scripts), built from recorded result files by a script, with the words written after
the numbers were read.

## 2. Questions, data and measures

| # | Question | Data (licence) | Measures |
|---|---|---|---|
| Q1 | Named behaviours taught with labels | Sturman open field (20 videos) and plus maze (5), three people (videos CC BY 4.0; labels GPL-3.0, evaluation only). CalMS21 task 1 (pairs; one expert; CC BY 4.0) | Kappa with each person beside the people's range (Sturman); frame F1 and bout F1 on CalMS21's official test set; **learning curve** (agreement against labelled bouts, 4 sizes, repeated); **transfer** open field → plus maze |
| Q2 | Ready-made rules, no training | The same videos and labels | The same measures, for rules that need no labels (Vole's built-in rules, DeepOF's annotators) |
| Q3 | Patterns without labels | Sturman open field (people's labels), diazepam open field (four doses, Roche), yohimbine | Boundaries against behaviour changes, agreement with the people's labels (NMI/AMI), agreement between fits (ARI), drug effect found (saline vs 3 mg) and false alarms from random splits of saline mice (out of 40) |
| Q4 | What each tool needs | Each tool's documentation and our own runs | Code or a program, labels needed, graphics card, time to train and to run, install size, licence, tracks itself or needs a pose tool |

## 3. Tools

| Tool | Version | Licence | Q1 | Q2 | Q3 | How it is run |
|---|---|---|---|---|---|---|
| Vole | current | BSD-3 | yes | yes | yes | its library, as the application calls it |
| SimBA | 5.6.1 | its own version of BSD-3: academic and research use only | yes | – | – | its Python API, no window, `eval/envs/simba` |
| JABS | 0.53.0 | MIT (non-commercial pose models not used) | yes | – | – | `jabs-cli` / its library, pose files written in its HDF5 format, `eval/envs/jabs` |
| DeepOF | 0.9.0 | MIT | its supervised part where it can be taught | yes (annotators) | yes (default unsupervised model) | its Python API, `eval/envs/deepof` |
| keypoint-MoSeq | 0.8.7 | academic non-commercial | – | – | yes (already run, sessions 24-26) | `eval/envs/kpms` |
| MARS, Sturman's own classifier, EthoVision and other commercial tools | – | – | published numbers only, marked **published** | | | not run |

B-SOiD is optional (Q3) and comes last, only if time allows. A tool that cannot be driven fairly (labels
cannot be given from outside, the run fails in ways its documentation does not cover) is reported as "not
measured, because …", never with a crippled number.

## 4. Fairness rules

1. **The same pose for every tool.** CalMS21 comes with its own points; Sturman's lab gives DeepLabCut points
   for every video (`eval/data/sturman_dlc/`). Every tool reads those, so the comparison is of the behaviour
   step. A second Vole row, marked "whole chain", uses Vole's own tracks and pose from the video.
2. **The same splits for every tool**: Sturman leave-one-video-out (as `behaviour_classify_sturman.py`),
   CalMS21's train and test sets as the dataset defines them (split by animal). Learning curves use the same
   subsets, seeds and test videos for every tool.
3. **Each tool's defaults**, from its documentation; anything set beyond them (a threshold, a window) is
   chosen on training data only and written in the result file. No tool, Vole included, sees a test video's
   labels before it is judged.
4. **Labels the same way**: training on the people's majority (at least 2 of 3) for Sturman, the expert for
   CalMS21; the same frame rate (resampling where a tool insists, back to the labels' frames before scoring).
5. **Each tool's traps checked** before its number is believed: point-name mapping, frame rate, its own
   smoothing and minimum bout, the frame offset of its output, missing points (`docs/notes/`
   `comparing-pose-tools-needs-each-tools-traps-checked.md`, to gain a behaviour section).
6. **Measured or published** is written beside every number. Published numbers are compared only when the
   data and split are the same, and said to be so.
7. The summary, findings and recommendation are written after reading the numbers (`report_text.json`).
8. **The same tidying for every tool** (added 2026-12-23 after the independent review, `docs/REVIEW-3.md` section 5). Vole
   smooths its probabilities, picks the threshold, joins short gaps and drops short bouts by itself; SimBA and JABS leave
   that to the user. Scoring only Vole after such a step flattered it. Every protocol but the transfers now has two rows:
   *as the tool comes*, and *with the same tidying* (`score.py`: one grid, chosen for each video on the other videos'
   predictions, the same rule for all). Claims about how well a tool learns use the second row.
9. **Two advantages of Vole that no scoring rule removes**, to be said wherever the Sturman numbers are: its features and
   default settings were developed on these same Sturman videos (`docs/PHENOTYPING.md`), and it is given the arena's
   outline, so it knows the distance to the wall, which SimBA and JABS were not. CalMS21 is the more neutral test: no
   arena is used, and it has a fixed test set (Vole's own pair classifiers were also tried on it before).

## 5. The report

`eval/tools/bh_compare/report.py` → `eval/out/bh_compare/report.html` and `report_assets/` (public data
only, so it may later be published once the data licences are checked; Sturman's labels are GPL-3.0 and are
not copied into the page beyond the strips drawn from them).

1. Outcome: summary, findings, recommendation.
2. Q1: per behaviour, each tool's kappa with each person against the people's band; CalMS21 F1 by behaviour;
   learning curves; transfer.
3. Q2: rules without training, the same charts.
4. **Ethogram strips**: for the stretches where the tools disagree most, a timeline of each person's
   scoring, then each tool's, with a short clip.
5. Q3: drug effect found (yes/no, p), false alarms of 40, agreement with people, agreement between fits.
6. Q4: what each tool needs; time to train and run.
7. Method and limits.

## 6. Steps

| Step | What | Done when |
|---|---|---|
| C0 | Install SimBA, JABS, DeepOF on the data disk; each runs its own example | each imports and runs one small job |
| C1 | Shared inputs: Sturman DLC points and CalMS21 points in each tool's format; labels per frame; splits file | converters round-trip the points exactly; frame counts match the labels |
| C2 | Q1 on Sturman: Vole (DLC points and whole chain), SimBA, JABS, DeepOF where teachable | leave-one-video-out kappas recorded for every tool |
| C3 | Q1 on CalMS21 and the learning curves and transfer | test-set F1, curves, transfer recorded |
| C4 | Q2 rules: Vole's rules, DeepOF's annotators | recorded |
| C5 | Q3 discovery: DeepOF's default unsupervised model on Sturman and diazepam (several fits); Vole and keypoint-MoSeq from recorded runs, re-run where settings differ | drug effect, false alarms, agreement recorded |
| C6 | Report: builder, ethogram strips and clips, words after the numbers | page opens offline, every number traced to a result file |
| C7 | Check: every number in the page against its file; a fresh-context review of the fairness | review acted on |

Results in `eval/results/bh_compare/` (one JSON per tool and question), tools in `eval/tools/bh_compare/`,
bulky output in `eval/out/bh_compare/` (data disk).

## 7. Risks

- SimBA and JABS are built around their own labelling programs; labels may need writing in their project
  formats by hand. If a tool's training cannot be reached from outside, the comparison says so.
- DeepOF's unsupervised models train for hours per fit on the 8 GB card; graphics-card jobs run one at a
  time. Only its default model is compared.
- CalMS21's published numbers for MARS and the challenge baselines use the same test set; Sturman's
  published numbers (their classifier, commercial tools) use their own cross-validation, which is close to
  but not the same as ours: said so in the page.

## 8. What this needs from the owner

Nothing. All data are on the data disk already; no downloads beyond the three tools' packages.

## 9. Progress

- **Session 37 (2026-12-14):** plan written; C0 started.
- **2026-12-15:** C0-C2 done (environments in `eval/envs/{simba,jabs,deepof}`; shared inputs; one scorer). Adapters:
  `vole_run.py` (classifiers on the shared points at Vole's import cut-off 0.6, and `--source chain`), `jabs_run.py`,
  `simba_run.py` (also `--variant bp8`, SimBA's built-in 8-point layout: its features for a user-defined one-animal
  layout describe no posture), `deepof_rules_run.py`, `deepof_unsup_run.py` (`--preset tutorial`: the function
  defaults take about two days per fit on this graphics card and crashed it; the tutorial's 10 epochs, batch 1024,
  latent 6 take 40 min; DeepOF still crashes the card at random, so failed fits are retried). Every tool's traps in
  `preds/<tool>/notes.md` and `docs/notes/comparing-pose-tools-needs-each-tools-traps-checked.md`. Scored so far:
  Vole and JABS leave-one-out, JABS curve and transfer, rules (`score_rules.py` -> `rules.json`), discovery on Sturman
  (`eval/results/parity/deepof_sturman.json`) and diazepam (`syllables_diazepam.json`, key `deepof_diazepam`).
  Vole cannot be taught from one video (it holds one out to check itself): its curve starts at two.
  Report generator `report.py` (charts drawn from the numbers; words in `eval/results/bh_compare/report_text.json`).
  Left: SimBA (both variants), Vole curve/transfer/CalMS21 and whole chain, JABS CalMS21 (needs ~10 GB free memory),
  the words, the number check, the fresh review.
- **2026-12-23:** the review's terms (rules 8 and 9) built into `score.py`; Vole's probabilities saved
  (`vole_run.py --probabilities`: every stored flag comes out of them again); JABS run on CalMS21 (`--varying`: features that
  never vary left out, same accuracy on the plus maze); the missing SimBA 8-point folds run; Vole also without the arena's
  features (`--no-arena`). The whole-chain run was dropped at the owner's word: the report quotes the session 22 figures
  (`classify_lovo_pose.json`), marked as measured earlier. The report takes every number in its text from the result files.
- **2026-12-23, finished:** the arena found to carry Vole's lead (`vole_noarena.json`), so JABS was run again with the open field's four
  corners on the learning curve's 16-video split (`jabs_run.py prepare --set corners`, `run curve --corners`; `jabs_corners.json`): it
  matches Vole on both kinds of rearing. SimBA's drawn regions were not tried. Results in VALIDATION 16b.
- **2026-12-23, step C7:** an independent review recomputed the figures from the predictions (all matched) and found eleven faults of
  fairness or wording, all acted on. The largest: the CalMS21 tidying is now chosen by F1 over the other videos joined
  (`score.py`; the old figures stay under `by_mean_kappa`); Vole and JABS are level there. Also new: 95% ranges and the
  people's agreement pair by pair (`differences.py`), a table of each tool's settings, both of Vole's pattern methods.
