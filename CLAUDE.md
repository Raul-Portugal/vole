# Project memory

Open, free rodent behavior analysis platform (working name Vole, package `vole`). The owner is a researcher; users are biologists, not programmers.

**Start here:** `docs/STATUS.md` says what exists, how well it works (with numbers), the known gaps, and the next steps in order. Keep it current: update it whenever a milestone step finishes.

**Status (2026-11-17, eleventh session):** see `docs/STATUS.md`. Session 11 (asked by the owner): Validate can play the whole video with the tracking and the software's zone on every frame, strips of the zone over time, and, once scored by hand, the person's strip and where they differ (`vole.scoring.ZoneTimeline`); the hand scoring is exported as CSV, its measures beside the software's, and per frame. Milestone 4 under way: open field, zero maze, light/dark box in the application; open field (20) and plus maze (24) run on Sturman's real videos against their DeepLabCut tracking (body centres 0.4-0.5 cm apart); tracker fix for reflections taken as a hand. Forced swim against four people (92.6% of seconds agree with the majority), in the application since session 9. Session 9 also explained the plus maze's open-arm gap against DeepLabCut (where the body centre sits on a stretched mouse). Light/dark box checked on one real video (98.7% of moments after the session 10 fix: the tracker now leaves a still, faint false spot for a much stronger moving region); zero maze untested on real video. Session 10 also added the last 4 minutes to forced swim and tail suspension, and the water maze (headless and in the application, drawn videos only), with a tracker fix for a flickering light taken as a hand.

## Where things are
- `docs/BRIEF.md` — the owner's brief, verbatim. `docs/DESIGN.md` — the contract (milestones in section 13, bars in section 12, requests to the owner in section 16). `docs/STATUS.md` — progress.
- `docs/research/` — evidence: prior art, assay conventions (the spec for assay measures), licences and datasets, the two feasibility tests.
- `docs/notes/` — lessons learned, one per file, one-line summary first. Update, don't duplicate; delete if wrong. Read them before touching the tracker.
- `src/vole/`
  - `video` — exact frame timestamps, ordered reading, frame-exact seeking.
  - `tracks` — the one data model (`Tracks`) and its file format.
  - `project` — SQLite study store and job queue. `batch` — batch runs on it: queue a folder (`request` reuses a finished analysis with the same settings and version if its files exist), camera-moved check, workers with pause/resume and crash recovery, gallery worst first, group summary table; `python -m vole.batch status|run|summary PROJECT`. The application's Run step uses it through `app/batch_runner.py`.
  - `tracking/classical` — `background`, `segment`, `shape`, `tracker` (the fast tracker). `tracking/compartments` — one animal per compartment of a side view (tail suspension): dark pixels against the learned empty compartment, each animal's own start, the track signals `changed_share` and `shape_change`.
  - `arena` — zones and scale; plus-maze, Y-maze, open-field and light/dark (four floor corners, perspective), zero-maze and water-maze templates; `Arena.layers` are extra zone sets that overlap the main zones (a water maze's platform, wall band). `measures` — zone rules, distance, assay definitions (`definitions.py`: plus maze, Y-maze alternation, open field, zero maze, light/dark box), engine (incl. the kinds that work on the order of entries; text measures live in `AssayResult.texts`), `immobility` (immobile stretches from a track signal; `tail_suspension` assay).
  - `corrections` — the user's fixes as a list applied to a copy of the tracks; manual tracking. `validation` — the two-minute check (which frames, the summary). `agreement` — position error, intraclass correlation, Bland-Altman, kappa, event matching. `scoring` — key scoring into behaviour layers and their comparison with the automatic zones. `methods` — methods paragraph from run records. `measures/sensitivity` — measures with the arena moved a few pixels.
  - `pipeline` — video → tracks → measures → run record; `preview` (detection on a few frames), `save_analysis`, `quality`, `reproduce` (run a record again). `export` — CSV and run-record files. `plots` — path picture and heat map as arrays (no Qt).
  - `app` — the PySide6 application (the only place Qt may be imported): one `page_*.py` per step of the guided flow (eight steps; `page_validate` is the check), `score_by_hand` (the key-scoring window), `mark_by_hand` (tracking by hand), `assays` (what differs between the two tests: words, colours, rules), `session` (state and step gating), `jobs`/`runner` (worker processes; `batch_runner` runs the session's videos as a batch in the results folder), `arena_fit` (the draggable plus-maze and Y-maze fits), `selfcheck`, `saved_session` (the session saved as vole_session.json in the results folder after every change, and opened again), `page_tst` (Review and Validate for tail suspension; `window.page_for(step)` picks them).
  - `synth` — synthetic videos with ground truth. `evaluation` — accuracy measures, bars, harness, naive baseline.
- `eval/results/` — recorded harness runs (`history.jsonl`), real-frame nose results, and results and blind labels for the owner's plus-maze videos (`epm_real/`), Y-maze videos (`ymaze_real/`) and tail-suspension videos (`tst_real/`).
- `eval/tools/` — `debug_sheet.py` (worst frames of a synthetic scenario), `track_real.py` (run the tracker on any video), `epm_real.py` (the owner's three plus-maze videos end to end), `blind_zone_check.py` (make sheets for blind labelling, score them), `reproduce_real.py` (run a stored run record again on a real video and compare), `ymaze_real.py` (the owner's three Y-maze videos end to end), `blind_arm_sequence.py` (one picture per second for blind labelling of the Y-maze, and its scoring), `dense_arm_entries.py` (close-ups of every possible arm entry for blind labelling, and their scoring against each entry rule), `tst_real.py` (the owner's three tail-suspension videos), `blind_immobility.py` (4-second strips for blind labelling of immobility, and the threshold chosen on two videos and tested on the third).
- `packaging/` — `build_windows.py` makes `dist/Vole/` and a zip with PyInstaller.
- `eval/spikes/` — feasibility experiments (not product code). `eval/data/`, `eval/out/` — downloaded data and generated output (not in git).
- `20261012/` — the owner's sample videos (epm, ymaze, tst). Never commit; never modify.

## Commands (run from the repository root)
- Set up: `uv sync`
- Tests: `uv run pytest -m "not samples"` (~25 s) · `uv run pytest -m samples` (needs `20261012/`, ~1 min)
- Lint: `uv run ruff check src tests eval/tools`
- Accuracy harness: `uv run vole-eval run --suite smoke|single|assay|all [--tracker naive|classical] [--no-record]` (`single` ~3 min, `assay` ~25 min with the two 8-minute Y-mazes and the new open-field, zero-maze and light/dark scenarios; `all` includes a two-animal scenario the fast tracker cannot run yet, so use `single` and `assay`)
- Real labelled frames (nose, heading): `uv run python eval/spikes/nose_feasibility/run.py` (needs `eval/data/dlc-openfield/`, Zenodo 4008504, CC-BY 4.0)
- Owner's plus-maze videos: `uv run python eval/tools/epm_real.py`; then `uv run python eval/tools/reproduce_real.py --dir eval/out/epm` checks that the run record reproduces the run
- Owner's Y-maze videos: `uv run python eval/tools/ymaze_real.py` (~6 min; `--reuse` measures again from the stored track files); blind check: `uv run python eval/tools/blind_arm_sequence.py make|score`
- Forced swim against four people (Sturman videos, ~4 min; `--reuse`): `uv run python eval/tools/fst_sturman.py` → `eval/out/fst/summary.json`, recorded in `eval/results/fst_sturman/`
- Sturman open field / plus maze against DeepLabCut (~20 min each, `--reuse`): `uv run python eval/tools/sturman_dlc.py --test oft|epm` (needs `eval/data/sturman_dlc/`, downloaded with the owner's yes) → recorded in `eval/results/sturman_dlc/`
- Light/dark box on a real video (OpenBehavior, four boxes, ~1 min): `uv run python eval/tools/ldb_openbehavior.py run|sheets|score` → recorded in `eval/results/ldb_openbehavior/`
- Owner's tail-suspension videos: `uv run python eval/tools/tst_real.py` (~7 min; `--reuse`); blind check: `uv run python eval/tools/blind_immobility.py make|score`
- Look at failures: `uv run python eval/tools/debug_sheet.py SCENARIO out.jpg`
- Run the application: `uv run vole` (or `uv run python -m vole.app`)
- Screens of every step on a real video (~8 min for all three tests, needs `20261012/`): `uv run python eval/tools/app_screens.py [--maze both|y|plus|tst]` (Y-maze screens are prefixed `y_`, tail suspension `t_`; `--maze fst` runs forced swim on Sturman's FST_1, `f_`; `--maze new` runs the open field, zero maze and light/dark box on drawn videos, `of_`, `zm_`, `ld_`; `--maze wm` the water maze, `wm_`) → `eval/out/app_screens/`; then look at the PNGs
- One-core speed: `uv run python eval/tools/speed_one_core.py [--free]` (idle machine)
- Packaged build: `uv run python packaging/build_windows.py`; test it with `dist/Vole/Vole.exe --self-check VIDEO FIT.json OUT_DIR` (writes `self_check.json`)

## Conventions
- Time comes from frame timestamps, never frame number ÷ fps. Frame numbers mean presentation order.
- The tracker may say "not found"; it never invents a position. Raw pixel coordinates are never overwritten.
- Everything about one video is a `vole.tracks.Tracks`; ground truth uses the same structure.
- The user's arena is the floor exactly. Tolerance and watched bands are the tracker's business.
- Core library has no interface imports; everything the app does is callable headless. The app uses only PySide6-Essentials (no QtMultimedia, no Addons) and draws its own video frames.
- The tracker's output is never edited: corrections are a list applied to a copy (`vole.corrections`), `VideoResult.tracks` is the tracker's, `shown_tracks` is what to draw and export, and the check of the tracking is always computed against the tracker's own output.
- The check shows frames without marks or zone lines, and its wording never claims more than a sample of twenty frames supports.
- Every result stores its full run record (settings, version, code revision, video fingerprint, arena, assay definition).
- An arm entry in the Y-maze follows the assay's zone rule (since session 6: 85% of the body outline in the arm; the body-centre depth rule is the alternative); the zone the animal is in when the window opens is not an entry. Alternation is exported under four named conventions; never report one as validated until a person's scoring exists.
- Assays are data (`AssayDefinition`); every measure carries a plain-language definition and citation. Where two conventions are common, export both under unambiguous names.
- Licence boundaries: read `docs/notes/licence-boundaries.md` before adding a dependency or borrowing from another tool's code. Never call libx264/libx265.
- **After any change to background, segmentation or shape code, run both the harness (`single` and `assay`) and the real-frame nose test, and for anything that can move the body centre also `eval/tools/epm_real.py --out eval/out/NEW` compared with `eval/results/epm_real/summary.json`, and `eval/tools/sturman_dlc.py` compared with `eval/results/sturman_dlc/`.** Synthetic tests show intent and regressions; only real labelled data shows accuracy. Report the two separately. `m3s1, m3s2, m4s1` of the open-field set are an untouched check: do not look at their failure frames.
- Bars on a measure compare like with like (the measure from tracking against the measure from truth). A perfect tracker must pass every bar. A bar about flagging needs a cap on how much is flagged. A value the tracker does not report fails its bar on a gated case (`Bar.required`); never let "not reported" mean "does not apply".
- Test at full assay length as well as on 12-second scenarios: the resting-animal failure only showed at 5 minutes.
- Track files are format 2 (dimensions `keypoint`, `individual`, as `movement` ≥ 0.17 expects); format 1 files still load.
- Job-queue workers pass their `worker_id` to `heartbeat`, `set_progress`, `finish_run` and `fail_run`, and pass results to `finish_run` so both are stored in one step.
- Reports to the owner: outcome first, numbers with their basis (measured / published / unverified), plain words, no internal labels.
- At each milestone: run the harness and record it, get an independent fresh-context review against the brief and `docs/DESIGN.md`, look at the interface through screenshots, commit, update `docs/STATUS.md`.
- Subagents: the owner asked for Opus or Sonnet at medium effort where appropriate. For screens, write and test the session interface first and hand the builder that plus a test file. Use them for self-contained, specified pieces with tests; keep timing, the track format, the measures and the tracker in the main session. Verify everything that comes back by running it, and check a delegated report for unfilled placeholders (usage limits interrupt agents mid-report).
- Check the usage allowance before launching several subagents at once; start the independent review before the allowance is half gone, not at the end.
- Shell: `cd` in a Bash call can move the session's working directory; start commands with `cd` to the repository root. For multi-line code edits, write a patch script to a file and run it; long heredocs with triple-quoted strings break.
