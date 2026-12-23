# Third review: an independent review of the whole project (2026-12-22)

Reviewed: `main` at `bffad39` (version 0.1.2 and the ten commits after it), against `BRIEF.md`, `DESIGN.md` and the
published claims. Nothing in the program was changed. **Status: acted on, 2026-12-22 and 23; see "What was done" at the end.** The text below is as found.

How: four reviewers with fresh context (measures; tracking, video and batch; the application; published numbers) and
the main reviewer. Defects marked **confirmed** were reproduced by running Vole's own code on a constructed case. The main
reviewer ran the critical ones again; those marked (1) were reproduced by one reviewer and read or accepted, not run
twice. All of these are AI reviewers. No person has reviewed or used the program.

## 1. Verdict

- **The measuring core is good.** Tracking, frame times, the zone arithmetic, the agreement statistics and the run
  records held up under attempts to break them.
- **The published accuracy figures are honest.** About 380 of about 400 compared with the stored files agreed. The rest
  are mostly old or loosely worded, and several err against Vole.
- **The application around the core is not yet safe for a study.** Ordinary actions (opening saved work, two videos with
  the same name, typing a decimal, changing a setting during a run) can silently change a number or lose hand work.
  0.1.2 is public with these defects.
- **The accuracy work cannot see this kind of fault.** The harness and the benchmarks test the tracker on clean input;
  all the critical faults are in state handling between steps.

**Recommendation: stop adding features. Fix sections 2 and 3, release 0.1.3, then have one person take one real study
from videos to exported table.**

## 2. Critical: a wrong number or lost work, with no warning

| # | What happens | Shown by | Where |
|---|---|---|---|
| C1 | **Two videos with the same file name** (`day1/mouse1.mp4`, `day2/mouse1.mp4`): `measures_wide.csv` and `measures_long.csv` keep one of the two, both write into one `videos/mouse1/` folder, and hand-marked positions of one replace the other's on reopening. The group table keeps both. Found separately by three reviewers. | 2 videos, 1 row, 1 folder; mark at x = 100 reopens as 200 | `app/page_results.py` `export_all`; `app/saved_session.py` `to_state` |
| C2 | **Opening saved plus-maze work with vertical open arms and clicking the Arena step** clears the arm length and every result in the window. The file keeps them until a new analysis finishes. Horizontal arms are not affected. | Done 2 → 0, arm length 35 → none | `app/page_arena.py` `_show_fit`: the button group's own signal is not blocked |
| C3 | **Opening a second saved work in the same window** keeps the first one's scale line and behaviours, and writes them into the second's file. | Distance 52.7 → 5.7 cm, closed entries 1 → 0 | `app/saved_session.py` `apply_state` sets only what the file holds |
| C4 | **The other decimal sign multiplies a length by ten.** With a decimal comma in Windows, `37.5` becomes 375 cm; with a point, `37,5` does. All distances and speeds follow. The owner's computer is pt-PT set to a point, so `37,5` is the one that fails there. | Typed into the real number box | every `QDoubleSpinBox` in `app/` (19) |
| C5 | **A video that is away when work is opened** (disk unplugged, folder renamed) loses its corrections, checks and scoring when the window closes: the file is rewritten without it, no copy kept. The screen says only "its results were not restored". | 1 correction → video gone from the file | `app/saved_session.py`; `app/window.py` `closeEvent` |
| C6 | **Changing the arena or the animal length during a run**, which the page invites ("You can keep using the window"): results made with the old settings are accepted and measured with the new ones. | Distance 36.0 → 72.7 cm; tracked at 9 cm, session says 20 cm | `app/page_run.py` `_done` |
| C7 | **Y-maze and T-maze (85% of the body in the arm): positions corrected by hand do not count.** A corrected frame has no outline, so the animal "stays" in its old arm, while the "not accounted for" time falls to zero and the repair looks complete. Imported DeepLabCut or SLEAP points give 0 entries and no explanation. | True order BCABC, 19.1 s in B; after correcting every frame CABC, 9.5 s | `measures/zones.py` `assign_zones` |
| C8 | **Object tests: exploration time assumes a constant frame rate**, against the project's own rule that time comes from timestamps. | 300 s at each object, first half at 15 fps: 150 and 300 s, index -0.33 instead of 0; 20% of frames dropped: -0.12 | `measures/exploration.py` `exploring`, `exploration_measures` |
| C9 | **Object tests: a missing nose is counted as "not exploring".** The unknown time is computed but never shown or exported. | Nose lost for 2/3 of the time at one object: index -0.50 instead of 0, "not accounted for" 0 s | the same file; `measures/social.py` for nose contacts |

## 3. High and medium

**Results that can mislead**

- **Videos count as animals in group statistics.** One animal in two videos gives n = 2 in the group table; the
  Behaviours window's comparison also takes videos as animals, which makes p too small (1). Average per named animal
  first, or refuse.
- **The group comparison is never cleared** when groups, starts or videos change, and the old one is exported.
- **Zone distances ignore perspective.** With a slanted camera the zones follow the floor's four corners but distance uses one
  mean scale: a true 611 cm reads 415 cm along the far wall and 783 cm along the near one. No warning, and not in the
  known limits.
- **Turned phone videos with imported points.** The rotation is read and never used, so points from a tool that turns the
  picture land in the wrong place: median 131 px off, open-arm time 1.2 s instead of 7.0 s, no warning.
- **Non-square pixels** (DVD, analogue capture) are ignored: 100 cm reads 92.5 or 69.8 cm. The owner's sample
  videos do not have this.
- **A video replaced by another at the same path** reopens with the old results as "done"; the stored fingerprint is not compared.
- **Entries on Validate are not the exported measure's.** A mouse lost three times for 1 s inside one arm: the measure says
  1 entry, Validate and its file 4.
- **The methods paragraph can be untrue.** Old tracks measured with the older rule are described with the new one; a user's own
  threshold still carries the default's agreement figure; "not checked against scoring by hand" is fixed text; imported
  points are never mentioned.
- **T-maze:** the definition says the 60 s sample limit is not applied; the code applies it.
- **Undefined values given as 0:** immobile time in the "last 4 minutes" of a shorter video; 0% immobile for a mouse never found. They enter
  group means.
- **The suggested threshold** cannot offer forced swim's 0.225 or freezing's 0.9 (not on its grid), can suggest a worse one, and
  stops with an error when one of two mice has no scored time left.

**Work lost or blocked**

- Adding a video clears all results; "Run again" drops corrections, checks and scoring; starting afresh in a folder
  replaces its saved work. None asks (1).
- Social test: exchanging two names and then renaming the animals makes the saved work impossible to open.
- A failed save (full or read-only disk) says nothing.
- Normal `.mpg`, `.ts` and `.mts` files are offered but cannot be analysed; the message blames a damaged file.
- A several-animal run record leaves out the learned splitter, so a rerun without it differs and nothing says so (1).
- From source with an NVIDIA card: only "out of memory" falls back to the processor. Any other card fault fails the video, and the
  later ones in that worker. One such fault happened during this review.

Smaller ones: a space before the extension fails after the whole analysis (1); one damaged packet can stop a read (1); a
removed video stays in `behaviours.csv`; hand-mark distance uses the shared scale, not the video's own fit (1); a moved
results folder does not reopen its results (1); the Behaviours window says head dips "agree with people" beside kappa 0.61
against people's 0.76 (1).

## 4. The published claims

Change first, because they claim too much:

1. **Tail suspension, "held out: 8.2 s, met".** Only the threshold was held out. The signal itself was chosen after comparing
   many on the same 16 mice, so the true error on a new lab is probably larger. Fair support exists and should be
   cited instead: the author's blind strips (91.6%), and forced swim improving with the same signal. The plan's bar
   "no further off than a second person" could not be tested.
2. **"Ahead of DeepLabCut and SLEAP on two labs".** SLEAP was run on one.
3. **The general pose model on unseen labs.** `VALIDATION.md` 11b says the gap to SuperAnimal "has not been re-measured".
   `eval/results/parity/zero_shot.json` holds it: 9.25 px against 4.88 on DeepLabCut's open field, and 22.9 against 9.01 on
   TriMouse, which the report leaves out while saying no fourth unseen lab was found. Part of the gap is where labs put
   the ears and other points; the nose and tail base are closer.
4. **Patterns without labels, "effects found, meets".** The window patterns missed diazepam (p = 0.055), one bar was missed,
   and the figures are partly from 50 states while 20 are shipped.
5. **Gait:** the published range of agreement (0.12 to 0.58) is kinder than the file (-0.17 for stride rate).
6. **"A person's names on every frame" (README)** is 94 frames, one per 4.5 s.

Out of date, some of it against Vole: README forced swim 92.6% (now 93.8%); CalMS21 attack F1 0.655 (0.765 when scored with
the current classifier; investigation and mount unchanged); the drawn several-mouse suite, last recorded on 2026-11-20,
before eleven commits to that code. `fst_sturman.py` and `tst_imoss.py` reproduce the *old* rule unless given
`--signal flow_residual`.

That suite was run again for this review (six drawn videos, on the processor; not recorded in the harness history). **It still
holds:** no name exchange went unlisted, every animal was found on at least 99.98% of frames, and the median centre error is 1.08 to
1.33 mm (1.11 to 1.51 before). The share of contacts a person must check is the same as before in all six, so the bar of half is
still missed on three: climbing mice 56%, three mice 56%, four mice 58%.

## 5. The behaviour comparison in progress (`BH-COMPARE.md`)

**Do not publish it as it stands: it is not yet a fair comparison.**

- **Only Vole gets its output tidied.** Vole chooses a threshold, a smoothing, a shortest bout and a gap to join from 162
  combinations on its training videos. SimBA and JABS are scored raw. SimBA is thereby shown 1,656 head dips per video where
  people count 31 to 42.
- **Tested here:** the same kind of choice given to both, made only on the other videos (thresholds 0.1 and 0.2 added to Vole's
  list). Kappa with people:

| | JABS raw → tidied | SimBA, own layout | SimBA, 8 points | Vole | People |
|---|---|---|---|---|---|
| Rearing on the wall (open field) | 0.61 → 0.70 | 0.28 → 0.42 | not finished | 0.87 | 0.87 |
| Free rearing (open field) | 0.17 → 0.44 | 0.18 → 0.25 | not finished | 0.50 | 0.70 |
| Grooming (open field) | 0.14 → 0.49 | 0.19 → 0.27 | not finished | 0.53 | 0.68 |
| Head dips (plus maze) | 0.55 → 0.60 | 0.14 → 0.21 | 0.46 → 0.47 | 0.76 | 0.76 |
| Stretch (plus maze) | 0.02 → 0.18 | 0.11 → 0.12 | 0.05 → 0.14 | 0.32 | 0.48 |
| Rearing (plus maze) | 0.08 → 0.37 | 0.06 → 0.06 | 0.17 → 0.16 | 0.32 | 0.69 |
| Grooming (plus maze) | 0.81 → 0.84 | 0.50 → 0.62 | 0.67 → 0.78 | 0.83 | 0.87 |

- **What it changes:** Vole still leads clearly on wall rearing and head dips. Its lead over JABS on grooming and free rearing
  nearly disappears, and JABS is level or slightly ahead on plus-maze rearing and grooming. Report both rows, "as the
  tool comes" and "with the same tidying".
- **Say also** that Vole's features and settings were developed on these same Sturman videos, and that Vole is given the arena
  (distance to the wall). Neither is in the fairness rules. CalMS21 is the more neutral test: mean F1 0.85 for Vole, 0.82 for SimBA.
- **State of the files:** `vole.json` and `simba.json` were scored before their runs ended, so they show empty learning curves and
  CalMS21 results that exist on disk; run `score.py` again. SimBA's 8-point run stopped at 6 of 20 open-field videos; JABS has
  no CalMS21. Two adapters and two result files are not committed, and the adapters have 30 lint errors, which would fail the
  repository's automatic check. STATUS does not mention this work.

(The tidying test was run from a temporary script that is not in the repository; it belongs in `score.py`.)

## 6. Against the brief

- **"A first-time user should get to a validated result without reading a manual": unknown.** No person other than the owner
  is recorded as having tried. This is the largest untested claim, and scripts driving the screens cannot settle it.
- **Validation by people is thin where labs need it:** nothing for Y-maze alternation, the exploration tests or social measures;
  zero, water and Barnes mazes and place preference have never met a real video. The report says so openly.
- **macOS and Linux:** the brief weighs easy install as much as features; neither has been built or tested.
- **Marble burying** is named in the brief and was put off in the design; it is missing from the list of what is not done.
- **Pace.** 228 commits in under five weeks added home-cage study, gait, syllables and pair motifs before the main path had been used by
  anyone. Sections 2 and 3 are the price.
- **Records.** `STATUS.md` is 178 KB with old and new statements side by side (it says both "published" and "nothing has been
  published; the repository is local only"). `CLAUDE.md` is 39 KB. Both should be cut to the present state, with history left
  to git.

## 7. What was tried and held

Frame numbers, times and random reads over MP4, MOV, MKV, AVI and M4V, with variable frame rate, clock gaps, odd sizes and 10-bit
pictures; no position invented on 200 frames without a visible animal; the track file unchanged by saving and loading;
DeepLabCut and SLEAP import; intraclass correlation, kappa and Bland-Altman against published examples; undo and redo; normal save and reopen;
the permutation test, false-discovery correction and effect size; rerunning a run record; no personal details or local paths found in the
tracked files; no unsafe loading of files from elsewhere.

Tests: every test that does not need the owner's sample videos passes (893 passed, 1 skipped), but not in one go. In the first
run one fault on the graphics card ("illegal memory access") failed 2 tests and stopped 20 more in the same process; those four
files passed when run again alone (43 of 43). The tests that need the sample videos were not run. The committed code passes the
lint check, and the last automatic checks on GitHub are green.

Not covered: a real crash in the middle of a run, two programs on one results folder, the installed 0.1.2 program itself, the
scoring windows by hand, training a pose model through the screens.

## 8. Suggested order

1. **C1 to C9**, each with a test that fails first. Most are small changes; C1 (one unique label per video) and C3/C5 (what a
   saved work holds) deserve a short design first.
2. **An end-to-end test of a study**: several videos, same names in two folders, a decimal comma, a video missing, a reopened
   window, a setting changed mid-run, checking the exported table each time. This is the missing kind of test.
3. **Section 3**, statistics and methods paragraph first.
4. **Correct the published claims** (section 4) and release 0.1.3, saying in the notes what 0.1.2 could get wrong.
5. **One person, one real study**, watched without help.
6. Then finish the behaviour comparison under section 5's terms, and only then new features.

## 9. What was done (2026-12-22 and 23)

- **C1 to C9 fixed** (`e8dc825`, `ebfb88b`), each with a test that failed on the old code (`tests/app/test_review3_app.py`,
  `tests/measures/`).
- **The end-to-end test** (`tests/app/test_study_end_to_end.py`): two videos of one name, a decimal comma, a change during the run, a
  video away, a reopened window; the exported table against the drawn truth.
- **Section 3 fixed** (`f0b039e`, `tests/trust/test_review3_high.py`), with one exception: **distances under a slanted camera are
  warned about, not corrected** (it would need a second real length); in the known limits. `.mpg` files mostly read
  correctly on the old code too; in an almost still, noiseless one a single frame can be left out and times are up to one frame off,
  before and after the fixes; `.ts` and `.mts` were and are fixed.
- **The behaviour comparison (section 5) finished** under its terms: the same tidying for every tool beside each tool as it comes, JABS on
  CalMS21, SimBA's 8 points on all videos, CalMS21 as the more neutral test. It found one more unfairness the review had only named: Vole
  knew the arena and the others did not. Without it Vole's lead on wall rearing and head dips is gone, and JABS given the
  arena's corners matches Vole (`docs/VALIDATION.md` 16b).
- **Section 4 corrected** in README and VALIDATION. CalMS21 attack F1 is now 0.765 (it was 0.655,
  measured with the classifier before session 22).
- **Not done:** a person taking a real study through the program (order, step 5);
  macOS and Linux; cutting STATUS and CLAUDE.md to the present state.
