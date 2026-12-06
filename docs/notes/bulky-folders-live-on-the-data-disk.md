`eval/data`, `eval/out` and `eval/envs` are links to the data disk (`D:/vole-data/repo/`); keep bulky things there, never run `git clean -x`, and check the links with `eval/tools/data_links.py status`.

Session 36 (2026-12-06): the project folder had grown to 123 GB on a system disk with 32 GB free; the code and
its history are under 100 MB. Downloaded datasets (58 GB), experiment outputs (40 GB) and other tools'
environments (11.6 GB) were copied to the owner's external disk, compared file by file (path and size), and
replaced by Windows directory junctions at their old paths (`docs/DISK-PLAN.md`). Nothing in the code changed.

- **Disk connected:** every path works as before. **Not connected:** the application, unit tests and the owner's
  sample tests still run; tests that need downloaded data skip (they check for their files); validation tools say
  a file is missing. If the disk gets another letter: `uv run python eval/tools/data_links.py link --root X:/vole-data`.
- **One copy only.** The moved data exists only on the data disk. Datasets can be downloaded again (each tool's
  docstring, `eval/tools/parity/download.sh`); every measured result is in `eval/results/` (git, GitHub).
- **`git clean -x` is dangerous here**: it deletes ignored folders, and these links lead to the only copy.
  To remove a link alone use `rmdir eval\data` (cmd) or `os.rmdir`, never a recursive delete.
- **Python environments are hard links to uv's cache.** Files in `.venv`, `build/pkgenv` and the old
  `eval/envs` share their bytes with `%LOCALAPPDATA%/uv/cache`, so deleting an environment frees little until the
  cache is cleaned (`uv cache prune`; `uv cache clean` frees everything and makes the next install download again).
  `du` on a single folder overstates what deleting it frees.
- New big downloads and long outputs go straight into these folders (they are on the data disk already) or under
  `D:/vole-data/` by `$VOLE_DATA`; nothing bulky belongs anywhere else in the repository folder.
- The owner's own videos that are not in `20261012/` (social `SI_Test_*`, May `TST_417-428`) and the social
  comparison's report are in `D:/vole-data/owner-videos/` (moved from the desktop; their only copy). Stored
  records in `eval/out` were repointed there (originals in `D:/vole-data/backup-2026-12-06/records-before-repoint/`);
  SLEAP's `.slp` files in `eval/out/si_compare/sleap` still name the old desktop folder (the predictions read
  fine; only reopening the videos from them fails): run `si_compare/dataset.py` with the new folder before
  training SLEAP again. The DeepLabCut project there names its own `videos/` folder.
- Paths are unchanged, so `Path.resolve()` of a data file points at D:; code that relates a data path to `REPO`
  must not resolve it first (none does now: checked with a search for `relative_to(`).
