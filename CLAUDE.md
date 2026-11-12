# Project memory

Open, free rodent behavior analysis platform. The owner is a researcher; users are biologists, not programmers.

**Status (2026-11-12):** design proposed in `docs/DESIGN.md` (revised once after independent review), awaiting the user's approval. No product code yet. Do not start milestone 0 until approved. Open requests to the user are in DESIGN.md section 16.

## Where things are
- `docs/DESIGN.md` — architecture, stack, tracking approach, accuracy bars, milestones. The contract.
- `docs/research/` — evidence behind the design (prior art, assay conventions, licences, datasets).
- `docs/notes/` — lessons learned, one per file, one-line summary first. Update, don't duplicate; delete if wrong.
- `20261012/` — the user's sample videos (epm, ymaze, tst). Never commit; never modify.

## Commands
None yet. Milestone 0 adds: environment (`uv`), tests (`pytest`), lint (`ruff`), evaluation harness, run. Record them here when they exist.

## Conventions
- Time comes from frame timestamps, never frame number ÷ fps.
- The tracker may say "not found"; it never invents a position. Raw pixel coordinates are never overwritten.
- Core library has no interface imports; everything the app does is callable headless.
- Every result stores its full recipe (settings, version, code revision, video and model fingerprints).
- Licence boundaries: see `docs/notes/licence-boundaries.md` before adding any dependency or borrowing any idea from another tool's code.
- Reports to the user: outcome first, numbers with their basis (measured / published / unverified), plain words, no internal labels.
- At each milestone: run the evaluation, get an independent fresh-context review against the brief and `docs/DESIGN.md`, look at the interface through screenshots, commit.
- Scratch experiments go in the session scratchpad, not the repository.
