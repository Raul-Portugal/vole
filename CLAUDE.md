# Project memory

Open, free rodent behavior analysis platform (working name Vole, package `vole`). The owner is a researcher; users are biologists, not programmers.

**Status (2026-11-12):** design approved by the owner. Milestone 0 (foundations) is being finished; milestone 1 (elevated plus maze end to end) is next. Milestones and their proofs: `docs/DESIGN.md` section 13. Open requests to the owner: section 16.

## Where things are
- `docs/BRIEF.md` — the owner's brief, verbatim. `docs/DESIGN.md` — the contract.
- `docs/research/` — evidence (prior art, assay conventions, licences, datasets, feasibility tests).
- `docs/notes/` — lessons learned, one per file, one-line summary first. Update, don't duplicate; delete if wrong.
- `src/vole/` — `video` (exact timestamps, seeking), `tracks` (the one data model + file format), `project` (SQLite study store and job queue), `tracking/classical` (background, segmentation, shape), `synth` (synthetic videos with ground truth), `evaluation` (measures, bars, harness).
- `eval/results/history.jsonl` — every recorded harness run. `eval/spikes/` — feasibility experiments (not product code). `eval/data/`, `eval/out/` — downloaded data and rendered videos (not in git).
- `20261012/` — the owner's sample videos (epm, ymaze, tst). Never commit; never modify.

## Commands (run from the repository root)
- Set up: `uv sync`
- Tests: `uv run pytest -m "not samples"` (fast, ~20 s) · `uv run pytest -m samples` (needs `20261012/`, ~1 min)
- Lint: `uv run ruff check src tests`
- Accuracy harness: `uv run vole-eval run --suite smoke|single|all [--tracker naive|classical] [--no-record]`
- Nose feasibility on real labelled frames: `uv run python eval/spikes/nose_feasibility/run.py` (needs `eval/data/dlc-openfield/`, Zenodo 4008504)

## Conventions
- Time comes from frame timestamps, never frame number ÷ fps. Frame numbers mean presentation order.
- The tracker may say "not found"; it never invents a position. Raw pixel coordinates are never overwritten.
- Everything about one video is a `vole.tracks.Tracks`; ground truth uses the same structure.
- Core library has no interface imports; everything the app does is callable headless.
- Every result stores its full run record (settings, version, code revision, video and model fingerprints).
- Licence boundaries: read `docs/notes/licence-boundaries.md` before adding a dependency or borrowing from another tool's code. Never call libx264/libx265.
- Synthetic tests show intent and regressions; only real labelled data shows accuracy. Report the two separately. `m3s1, m3s2, m4s1` of the open-field set are an untouched check: do not inspect their failures while tuning.
- An accuracy bar about flagging needs a cap on how much is flagged; every bar names the data that measures it.
- Reports to the owner: outcome first, numbers with their basis (measured / published / unverified), plain words, no internal labels.
- At each milestone: run the harness and record it, get an independent fresh-context review against the brief and `docs/DESIGN.md`, look at the interface through screenshots, commit.
- Subagents: Opus/Sonnet at medium effort for self-contained, specified pieces with tests; keep timing, the track format, the measures and the tracker in the main session; verify everything that comes back by running it.
- Shell: `cd` in a Bash call can move the session's working directory; use absolute paths or `cd` back to the repository root.
