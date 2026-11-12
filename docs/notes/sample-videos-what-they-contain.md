Summary: What the user's nine sample videos in `20261012/` show, and the real-world conditions each exercises.

All are 1280×720 H.264 (Constrained Baseline, no B-frames), nominal 30 fps, black mice, an animal ID burned into the image at the bottom.

- `epm/` (3 videos, ~5.5 min each, no dropped frames): overhead plus maze, white open arms and dark closed arms, so the mouse is dark-on-dark for much of the test. The experimenter's foot is in frame at the start and an arm reaches in at about 5 s; the maze is empty before that, which gives real "no animal" frames and a clean background. In the closed arms the floor is about 50/255 and the mouse about 24 levels darker, noise about 1.5 (design reviewer's measurement). A cable and a specular highlight sit outside the maze. Colour balance shifts slightly during the first minute.
- `ymaze/` (3 videos, ~8.3 min each, **about 3% of frames dropped**): overhead grey Y-maze on a wooden table, lamp glare on both sides, paper labels A, B, C beside the arms, walls lean outward in the image (camera perspective).
- `tst/` (3 videos, ~6 min each, up to 0.8% of frames dropped): side view, **four mice in four compartments** hung by red tape, motion blur, four IDs burned in. File names carry the ID range (`TST_MIR357-360_...`).

No manual scores or real dimensions were supplied with the videos (asked of the user on 2026-11-12). The videos are excluded from git.
