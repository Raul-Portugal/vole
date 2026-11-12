Summary: Never compute time as frame number ÷ frame rate; use each frame's stored timestamp (PTS).

**What happened.** `YMaze_MIR369_2025-11-21_15-09-27.mp4` claims 30 fps but is missing 464 frames: 15.5 s of 497 s (3.1%). The tail-suspension file has 7 gaps; the plus-maze file has none. Measured with `ffprobe -show_entries packet=pts_time` on 2026-11-12.

**Why it matters.** Durations, latencies and speeds computed from frame counts would be wrong by the dropped fraction, and differently wrong for each video.

**How to apply.** Every track stores seconds from PTS as its time axis. Durations are differences of timestamps. Speeds divide by the true interval between the two frames. Synthetic test videos must include dropped frames. A long gap between frames is recorded, not interpolated across silently.
