Summary: On the owner's Y-maze videos the alternation percentage moves from 33-38% (body centre crossing the line) to 53-71% (2 cm entry depth); every convention is exported and none is validated yet.

Measured on 2026-11-14 on the three videos in `20261012/ymaze/` (`eval/tools/ymaze_real.py`, results in `eval/results/ymaze_real/summary.json`), same tracks, only the rule changed:

| Rule | Arm entries | Alternation |
|---|---|---|
| body centre crosses the line | 52, 36, 63 | 36.0%, 38.2%, 32.8% |
| body centre 1 cm in | 42, 26, 48 | 60.0%, 54.2%, 52.2% |
| body centre 2 cm in (default) | 41, 23, 47 | 64.1%, 71.4%, 53.3% |
| body centre 3 cm in | 40, 22, 44 | 63.2%, 75.0%, 54.8% |
| 85% of the body in the arm | 37, 23, 42 | 57.1%, 71.4%, 57.5% |

Why: the centre triangle is small (its edges are about 4 cm from its middle here), so a mouse turning in the junction crosses its lines many times. Each crossing and return is a "same-arm return", which adds an entry and removes alternations. A depth removes most of them; a few remain and each one moves the percentage by about 2 points when there are 25-45 entries. Moving the outline by 6 pixels changes the percentage by up to 11 points on one video for the same reason.

What the blind check showed (one picture per second, AI labeller, `eval/tools/blind_arm_sequence.py`): the zone agrees on 98.3% of pictures, the order of entries differs by 5 entries per video, and the percentage by 5-17 points in both directions. The labeller judged "body middle inside the outline" (no depth) but saw only one picture per second, so it is neither the line-crossing rule nor the default. It cannot settle the question.

What to do: do not present a Y-maze alternation percentage as validated. Settle the disputed entries with dense sheets (5-10 pictures per second around each disagreement) or with the owner's hand scoring, then fix the default depth. Ask the lab how it scores an entry and whether the start arm counts. Related: `entry-rule-changes-entries-fourfold.md` (plus maze), `arena-fit-moves-plus-maze-numbers.md`.
