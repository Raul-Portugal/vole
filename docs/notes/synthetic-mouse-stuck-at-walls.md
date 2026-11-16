Summary: before session 8 the drawn mouse could get stuck for good next to a wall, which is why synthetic mice rarely changed arms; `MouseSpec(unstick=True)` fixes it for new scenarios and leaves the recorded ones as they were.

**What happened.** `vole.synth.motion._Walker.choose_target` only accepts a straight path whose every point has at least 0.8 x the target margin of room. A mouse that stopped closer to a wall than that could find no path (the path starts where it stands), so it never moved again. In a 6 cm zero-maze track this happened within seconds: the mouse spent 296 of 300 s in one quarter. The same thing explains known gap 12 (synthetic mice rarely change arms) and is probably how `standard_plus_maze_5min_resting` comes to rest.

**What was done.** With `unstick=True`, when no path is found the mouse may take one that keeps at least the room it has now. The zero maze then has 45 quarter changes in 5 minutes. The default stays False so every scenario recorded in `eval/results/history.jsonl` draws the same video as before.

**How to apply.** New scenarios set `unstick=True`. Changing an old scenario changes its video and breaks comparison with its history; do it only together with a note in STATUS.
