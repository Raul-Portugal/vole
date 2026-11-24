Summary: a batch failed the videos in progress when the computer slept and when a stage was silent for 10 minutes; the window now keeps the computer awake, notices a sleep, hears a stage name from every stage, limits restarts to two, and workers leave when the window is gone.

**Found 2026-11-24 (second review, from the owner's report "stuck at a percentage or failed for some videos").**
Read from the code by an audit; not reproduced on the owner's machine (the failed folder's `project.sqlite`
would say which cause it was).

What went wrong:
- **Sleep.** Nothing kept Windows awake. After waking, every running video had "made no progress for 10
  minutes" by the window's clock (`time.monotonic` counts the sleep on Windows) and was failed with words
  blaming the file. Exactly the videos in progress failed.
- **Silent stages.** Only the tracking loop reported a fraction. Building the frame index (three times per video
  with a pose model), learning the empty arena, the multi-animal passes, learned identity on the processor
  (a report every 100 training batches: 40-60 s alone, minutes with four videos and PyTorch on every core),
  loading the pose model, measuring and saving said nothing. The bar froze at about 0, 50, 85 or 99%, and a
  silence over 10 minutes failed the video though its worker was working.
- **The keep-alive thread died on one database error** (it caught only "run lost"), and the run was then taken
  back and restarted from 0% by another worker, with no limit. Likely on network or OneDrive folders, where
  SQLite's WAL mode is not safe.
- A worker left behind by a crashed window kept its run "running" for ever; Stop during identity training saved
  the run as done; a worker's crash message went to devnull.

What it does now (`vole.batch`, `vole.app.batch_runner`, `vole.stage`, `vole.machine`):
- `keep_awake(True)` while a batch runs (`SetThreadExecutionState`); a gap of more than 30 s between the
  window's checks is taken as a sleep: clocks restart, taking runs back waits a minute.
- Every stage sets its words (`vole.stage.set_stage`); the worker stores them at once with the progress, and a
  change of stage counts as progress. The Run step shows "Analysing… 42% (learning the empty arena)".
  "Stuck" is judged per video: at least `stall_s` (10 min) and at least the video's own length.
- Identity training reports, checks Stop and its time limit every half second; Stop there means stopped.
- The keep-alive and the progress reports survive `sqlite3.Error`; a run taken back twice fails on the third
  silence with words (`requeue_stale`, schema step 2: `attempts`, `stage`).
- Workers check that the window is alive (`multiprocessing.parent_process`): when it is gone they put their
  video back and end; the keep-alive stops beating so a hung one is taken back.
- One graphics card is shared by one worker at a time for identity (`machine.gpu_slot`); out of memory there
  learns on the processor instead of failing the video. PyTorch and BLAS threads are capped per worker.
- One frame index per video per process (`build_index` keeps the last 8, keyed by path, size and time);
  the pose model stays loaded between videos in a worker.
- A run is saved into `run_NNNN.partial` and renamed when complete; a crash log per worker in
  `vole_files/logs/` (removed when empty); the window reads the queue in one light query.
- A results folder on a network or cloud folder: rollback journal instead of WAL, and a warning on the Run step.
- A file whose first 300 decoded frames match none of its frame list fails at once in words (convert it).

Proof: `tests/test_batch_safety.py`, `tests/app/test_batch_safety_window.py` (sleep of an hour simulated,
keep-alive through database errors, orphaned worker, restart limit, stages, index read once, whole-or-nothing
save). Unchanged results: the owner's three plus-maze videos (84 values) and Sturman's 20 open fields against
the record (481 numbers), identical.
