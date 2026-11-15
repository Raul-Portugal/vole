Summary: On the owner's Y-maze videos the alternation percentage moves from 33-38% (body centre crossing the line) to 53-71% (2 cm entry depth); a close-up blind check rules out line crossing but cannot choose between 1-4 cm depths and 85% of the body (85% had the fewest differences, but not distinguishably); none is validated yet.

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

Close-up check (2026-11-15, `eval/tools/dense_arm_entries.py`, results in `eval/results/ymaze_real/dense/`): every place where the body centre crosses into an arm (53, 36, 64 per video) shown as 8 full-resolution pictures of that arm's entrance, from 0.4 s before to when the centre leaves again; three fresh AI labellers (one per video, no tracking drawn) said whether the mouse got all four paws past the line. The order of entries that follows, against the software's (differences = edit distance; labels have 34, 27, 39 entries):

| Rule | Differences per video | Total | Alternation (labels: 56.3%, 52.0%, 40.5%) |
|---|---|---|---|
| body centre crosses the line | 18, 9, 24 | 51 | 36.0, 38.2, 32.8% |
| body centre 1 cm in | 8, 1, 10 | 19 | 60.0, 54.2, 52.2% |
| body centre 2 cm in (default) | 7, 4, 9 | 20 | 64.1, 71.4, 53.3% |
| body centre 3 cm in | 6, 5, 8 | 19 | 63.2, 75.0, 54.8% |
| body centre 4 cm in | 4, 6, 8 | 18 | 66.7, 84.2, 57.1% |
| 85% of the body in the arm | 3, 4, 6 | 13 | 57.1, 71.4, 57.5% |

What this settles: line crossing is clearly not how a four-paw scorer counts (51 differences). What it does not settle: the 1-4 cm depths and 85% of the body are 13-20 differences apart from the labels in all, while the labellers themselves called 8-13 strips per video borderline (the mouse parked across the line with its rump on it). Most remaining differences are same-arm returns: the labels count a re-entry whenever the front of the mouse comes back out and goes in again (they have 2, 5 and 6 such returns), which is itself a convention. So the alternation % still differs from the labels by 8 to 32 points depending on the rule and the video (default: 8-19; 85% of the body: 1-19; 4 cm: 10-32), and the default was left at 2 cm. 85% of the body had the fewest differences (13 against 18-20), but with three videos, one AI labeller each, and six rules compared after the fact, that is not distinguishable from the 1-4 cm depths.

Limits of this check (from the session 5 review): the strips are where the tracker's body centre crossed a line, so an entry made while the tracker had no position cannot appear (none should since the arm-end fix, but it is not shown); the red entrance line is drawn from the same arena fit the software uses, so a misplaced fit misleads both alike; the 4 strips labelled "?" are left out of the labels' order and count against no rule.

What to do: do not present a Y-maze alternation percentage as validated. Settle the disputed entries with dense sheets (5-10 pictures per second around each disagreement) or with the owner's hand scoring, then fix the default depth. Ask the lab how it scores an entry and whether the start arm counts. Related: `entry-rule-changes-entries-fourfold.md` (plus maze), `arena-fit-moves-plus-maze-numbers.md`.
