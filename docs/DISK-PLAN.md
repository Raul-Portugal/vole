# Making the project lean on the system disk

Session 36 (2026-12-06). Status: **approved and done** (section 6).

## 1. Where the space is (measured 2026-12-06)

The project folder takes about 123 GB of the system disk (C:, 32 GB free). The code is not the problem:
the git history is 22 MB, the source 56 MB, the documents 1.4 MB.

| What | Size | What it is | Can it be made again? |
|---|---|---|---|
| `eval/data/` | 58 GB | downloaded open datasets (videos, labels) for validation | yes, from their public sources (`eval/tools/parity/download.sh` and each tool's docstring), slowly |
| `eval/out/` | 40 GB | outputs of past checks and experiments (29 GB in `parity/`: keypoint-MoSeq fits 17.5 GB, few-label runs 7.1 GB) | mostly by rerunning; some trained checkpoints took GPU hours; a few files are inputs to tests and tools |
| `eval/envs/` | 11.6 GB | DeepLabCut, SLEAP and keypoint-MoSeq environments, only for comparisons | yes, with some effort |
| `.venv/` | 4.8 GB | the project's own Python environment | yes (`uv sync`), needed every day |
| `dist/` | 3.2 GB | built installers 0.1.0-0.1.2 and the unpacked program | yes; every release is also on GitHub |
| `build/` | 2.9 GB | packaging work folders (1.6 GB) and the packaging environment `pkgenv` (1.3 GB) | work folders are remade by every build |
| `20261012/` | 1.9 GB | the owner's own sample videos | **no** (the owner's) |
| `.claude/worktrees/` | 0.75 GB | a helper's copy left from session 19; its work is merged, three one-line edits were never used | — |

Inside `eval/data/`, about 31 GB are archives kept beside their unpacked copies or read directly (Bohacek
`Videos.zip` 23 GB, Labouesse 2.5 GB, MARS 1.4 GB, TopviewMouse5K 1.4 GB, diazepam 1.5 GB, smaller ones). Some
archives are read by tools (`calms21` zip, Bohacek `data.zip` and `Videos.zip`), so they are not simply duplicates.

The external disk D: (Seagate, USB, NTFS) has 370 GB free; `D:\vole-data\` already holds the home-cage data.

## 2. The approach

**Move, don't delete.** The bulky folders go to `D:\vole-data\repo\` and a Windows directory link (a "junction") is
left at the old place. Every tool, test and document keeps its path (`eval/data/sturman/...` still works), so no
code changes. Nothing that cannot be made again is deleted; the only deletions are things rebuilt by a command or
already kept on GitHub.

What stays on C: is what daily work needs: the code, `.venv`, the owner's sample videos, the packaging environment,
the git history. About 9 GB.

**Result: C: goes from about 32 GB free to about 145 GB free.**

## 3. Steps

**Step 0 — safety copy of what cannot be made again** (~2.5 GB, to `D:\vole-data\backup-2026-12-06\`):
the whole git history as one file (`git bundle --all`, includes every branch), the shipped models in
`src/vole/pose/models/` (not in git), the owner's videos `20261012/`, the local Claude settings, and the
three unused edits in the old helper copy as a patch file. The code is also on GitHub.

A full mirror of all 123 GB is not recommended: the moved folders end up on D: anyway, so a mirror would keep two
copies on the same disk and use 240 of its 370 free GB without protecting against the disk failing.

**Step 1 — remove what is remade or kept elsewhere** (~4.5 GB):
- `dist/`: the 0.1.0 and 0.1.1 installers and zips and the unpacked `dist/Vole/` (all three releases with their
  models zip and checksums are on GitHub; checked with `gh release list`). Keep the 0.1.2 files until the next release.
- `build/setup/`, `build/pyinstaller/` (made again by every build). Keep `build/pkgenv/`.
- the old helper copy `.claude/worktrees/agent-…` (`git worktree remove`, after saving its patch in step 0).
- `.pytest_cache/`, `.ruff_cache/`.

**Step 2 — move the bulky folders to D:** (~110 GB), one folder at a time: `eval/data`, `eval/out`, `eval/envs`.
For each:
1. copy with `robocopy` (keeps times, retries, writes a log);
2. compare again with a `robocopy` dry run: it must report no difference; file counts and bytes must match;
3. rename the C: copy aside (`eval/data.moved`), create the junction `eval/data` → `D:\vole-data\repo\eval-data`;
4. run the checks of step 3; only then delete the renamed C: copy.

Estimated 1-1.5 hours of copying (many small files in MARS, TopviewMouse5K and the experiment outputs).

**Step 3 — check that nothing broke:**
- unit tests `uv run pytest -m "not samples"` and `uv run pytest -m samples` (pass as before);
- the tests that read downloaded data through the link (Sturman, DeepLabCut open field, movement sample;
  `tests/pose/test_importers.py`, `tests/app/test_points_session.py`) run rather than skip;
- one real-data tool from stored results, e.g. `eval/tools/bd_freezing.py --reuse`, gives the recorded numbers;
- the DeepLabCut environment still starts (`eval/envs/dlc/Scripts/python.exe -c "import deeplabcut"`);
- the application starts.

**Step 4 — keep it working:** a small tool `eval/tools/data_links.py` (`status` shows where each link points and
whether the disk is connected; `link` remakes the links if D: gets another letter); a note in `docs/notes/`;
CLAUDE.md, STATUS and memory say where the data lives.

## 4. What changes for daily work

- **D: connected:** nothing changes. Validation runs read from the USB disk; video decoding, not the disk, sets
  the pace for most tools, so expect them to be at most a little slower; training on many small pictures
  (MARS, TopviewMouse5K) will be slower.
- **D: not connected:** the application, the unit tests and the owner's sample tests work. Tests that need
  downloaded data skip themselves (they already check for the files). Validation tools stop with "file not found".
- **Never** run `git clean -x` in this folder: it removes ignored folders and the links point to the only copy.
- The moved data then has one copy, on D:. All of it except our own experiment outputs can be downloaded again,
  and every measured result is recorded in `eval/results/` (in git and on GitHub).

## 5. Later, only if D: gets tight (not proposed now)

D: will still have about 260 GB free, so nothing more needs deleting. If it ever does: unpacked archives that no
tool reads (~8 GB), the Bohacek `Videos.zip` files (23 GB; used only to make the pseudo-labels, which exist), and
the keypoint-MoSeq fits (17.5 GB; their results are in `eval/results/parity/`).

## 6. Progress

Approved by the owner and carried out on 2026-12-06 (session 36).

- **0 safety copy:** done, `D:\vole-data\backup-2026-12-06\` (git bundle of all branches, verified; shipped models;
  `20261012/`; the old helper copy's three staged edits as a patch). No local Claude settings existed to copy.
- **1 removals:** done (old installers 0.1.0/0.1.1, `dist/Vole/`, `build/setup/`, `build/pyinstaller/`, caches,
  the helper copy and its merged branch). Freed about 4 GB.
- **2 move:** done, each compared file by file (path and size) before the C: copy was deleted:

  | Folder | Files | Size | Copy time |
  |---|---|---|---|
  | `eval/envs` | 99,650 | 12.01 GB | 38 min (small files, ~6 MB/s) |
  | `eval/out` | 33,156 | 42.82 GB | 24 min |
  | `eval/data` | 47,293 | 60.78 GB | 21 min |

- **3 checks:** the tests reading data through the links (importers, points session, pose screens, reproduce) ran,
  none skipped; `bd_freezing.py --reuse` gives the recorded numbers exactly; DeepLabCut 3.0.2 and keypoint-MoSeq
  start from D: (first start 1.5-2.5 min from the USB disk). Full suite `-m "not samples"`: passed (one skipped); `-m samples`: 10 passed. C: free after: 122.6 GB (was about 32).
- **4 tool, notes, docs:** `eval/tools/data_links.py`, `docs/notes/bulky-folders-live-on-the-data-disk.md`,
  CLAUDE.md, STATUS.

Found on the way: Python environments made by uv are hard links into uv's cache (`%LOCALAPPDATA%\uv\cache`,
27 GB on C:), so deleting the C: copy of `eval/envs` freed little by itself; the shared bytes are still held by
the cache. `uv cache prune` (removes only unused entries) or `uv cache clean` (removes all; the next install
downloads again; working environments are not harmed) would free them. `uv cache prune` run with the owner's yes: it removed 2.8 GB of entries but freed only 0.6 GB, because most were also hard-linked into `.venv` and `build/pkgenv`; both environments checked afterwards (PyTorch with CUDA, ONNX Runtime, DirectML). The cache still holds the packages of the moved tool environments; `uv cache clean` would free those too.

## 7. The owner's desktop video folder (same day, at the owner's request)

The owner's own folder of videos on the desktop (6.77 GB, 404 files) was copied to `D:\vole-data\owner-videos\` as it
was, compared file by file, and the six videos found nowhere else (three social videos `SI_Test_*`, three
tail-suspension videos of May 2026 `TST_417-428`) compared byte for byte (SHA-256). Its plus-maze, Y-maze and
tail-suspension videos are identical to the repository's `20261012/` (SHA-256). It also held the social comparison's
report and overlay videos (`20261012/si/output/`) and older runs of the application. The social tools'
default folder is now `$VOLE_DATA/owner-videos/20261012/si`; ten stored records in `eval/out` were repointed there
(originals kept in `D:\vole-data\backup-2026-12-06\records-before-repoint\`). With the folder renamed aside, the
zoom tool and the whole application run on the three social videos (`eval/tools/si_owner.py`) worked from D:.
The desktop folder was then deleted. D: holds the only copy of those six videos.
