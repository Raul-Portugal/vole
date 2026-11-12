Summary: Never compute time as frame number ÷ frame rate; use each frame's stored timestamp (PTS).

**What happened.** The sample videos claim 30 fps but drop frames. Measured on all nine with `ffprobe -show_entries packet=pts_time` on 2026-11-12 (gaps are always single frames, 0.067 s), and confirmed independently by the design reviewer:

| Video | Frames | Dropped | Missing time |
|---|---|---|---|
| YMaze_MIR369 | 14,442 | 464 | 15.47 s of 496.9 s (3.1%) |
| YMaze_MIR370 | 14,389 | 479 | 15.97 s of 495.6 s (3.2%) |
| YMaze_MIR372 | 14,461 | 419 | 13.97 s of 496.0 s (2.8%) |
| TST_MIR357-360 | 10,959 | 7 | 0.23 s of 365.6 s (0.1%) |
| TST_MIR361-364 | 10,728 | 91 | 3.03 s of 360.7 s (0.8%) |
| TST_MIR365-368 | 10,732 | 85 | 2.83 s of 360.6 s (0.8%) |
| EPM (all three) | 9,943–10,226 | 0 | none |

**Why it matters.** Durations, latencies and speeds computed from frame counts would be wrong by the dropped fraction, and differently wrong for each video.

**How to apply.** Every track stores seconds from PTS as its time axis. Durations are differences of timestamps. Speeds divide by the true interval between the two frames. Synthetic test videos must include dropped frames. A long gap between frames is recorded, not interpolated across silently.
