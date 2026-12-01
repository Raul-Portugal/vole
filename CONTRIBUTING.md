# Contributing to Vole

Thank you for helping. Vole is used by biologists to produce numbers they publish, so correctness comes before
features.

## Reporting a problem

Open an issue with:

- what you did and what you expected,
- the Vole version (shown in the application, and in every run record),
- the run record of the analysis (`*_run.json` in the results folder): it holds the settings, the arena and the
  video's fingerprint, but not the video. If you can share a short clip that shows the problem, say so in the issue.

## Changing the code

```
uv sync
uv run pytest -m "not samples"
uv run ruff check src tests eval/tools
```

Conventions that keep results trustworthy (more in `CLAUDE.md` and `docs/DESIGN.md`):

- Time comes from each frame's timestamp, never from frame number divided by frame rate.
- The tracker may say "not found"; it never invents a position. Raw coordinates are never overwritten; a user's
  corrections are a list applied to a copy.
- The core library (`src/vole/`, outside `app/`) imports no interface code; everything the application does can be
  run without it.
- Every measure carries a plain-language definition and a citation. Where the field uses two conventions, export
  both under unambiguous names.
- Every result keeps its full run record.
- A change to how the animal is found (background, segmentation, shape) must be measured on real labelled data,
  not only on the synthetic videos: see `docs/VALIDATION.md` for the datasets and commands, and report the two
  kinds of result separately.
- Read `docs/notes/licence-boundaries.md` before adding a dependency or borrowing from another tool. Vole's code is
  BSD-3-Clause; code under GPL, AGPL or non-commercial licences is not copied into it.

By contributing, you agree that your contribution is licensed under the BSD 3-Clause License.
