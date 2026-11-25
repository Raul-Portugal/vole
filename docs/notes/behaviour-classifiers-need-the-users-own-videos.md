Summary: trained on one set-up, Vole's classifiers reach people's agreement for supported rearing and near it for several others, but carry nothing over to another apparatus: rearing trained on the open field finds nothing on the plus maze.

Session 19 (2026-11-20), milestone "Behaviour" phase B2. Classifier: gradient-boosted trees on windowed
outline features (`vole.behaviour.classify`), from Vole's own tracks (fast tracker only, no pose model).
Data: Sturman et al. 2020 (videos CC BY 4.0; rater labels GPL-3.0, evaluation only; no classifier from
them is kept). Tool `eval/tools/behaviour_classify_sturman.py`, results
`eval/results/behaviour_sturman/classify.json` (about 40 min on the laptop CPU).

**Leave-one-video-out** (trees and smoothing never chosen on the judged video; trained on the raters'
majority, which favours the software a little against one person). Software against each rater /
each rater against each other:

| Behaviour (videos) | kappa | seconds ICC | bouts ICC | bouts per video |
|---|---|---|---|---|
| Supported rearing (open field, 20) | **0.85 / 0.87** | **0.87-0.94 / 0.80-0.94** | **0.94-0.95 / 0.92-0.95** | 49 / 49-51 |
| Unsupported rearing (open field, 20) | 0.54 / 0.70 | 0.79-0.89 / 0.91-0.94 | 0.77-0.85 / 0.87-0.93 | 32 / 34-36 |
| Grooming (open field, 20) | 0.58 / 0.68 | 0.40-0.64 / 0.64-0.81 | 0.16-0.23 / 0.20-0.71 | 5 / 3-6 |
| Head dip (plus maze, 5) | 0.66 / 0.76 | 0.85-0.91 / 0.82-0.94 | 0.82-0.94 / 0.78-0.98 | 37 / 31-42 |
| Grooming (plus maze, 5) | 0.84 / 0.87 | **0.99 / 0.98-0.995** | 0.08-0.17 / 0.88-0.93 | 16 / 24-26 |
| Stretch, protected or not (plus maze, 5) | 0.33 / 0.48 | 0.27-0.60 / 0.38-0.74 | | 12 / 14-21 |
| Rearing (plus maze, 5) | 0.22 / 0.69 | 0.38-0.84 / 0.67-0.97 | | 10 / 9-13 |

Better than the rules of B1 everywhere (`behaviour-rules-against-three-raters.md`): open-field grooming kappa
0.33 -> 0.58, wall rearing 0.66 -> 0.85, head dips 0.61 -> 0.66, and the bout counts are no longer split.
Five plus-maze videos are too few for rare behaviours (rearing, stretches). Plus-maze grooming bouts are
joined where people split them (16 against 25), though its seconds match.

**Learning curve** (open field, 5 folds of 4 test videos, kappa against the majority): supported
rearing 0.83 from 1 video (51 bouts) and 0.88 from 16; unsupported 0.24 -> 0.58 and grooming 0.37 -> 0.64
from 1 to 16 videos, both still rising. Rare or subtle behaviours need many labelled videos.

**Transfer** (trained on all of one apparatus, judged on the other): rearing kappa about 0 both ways,
with or without the apparatus features (wall distance, nose beyond the floor); grooming 0.69-0.70 from
the open field to the plus maze (seconds ICC 0.62-0.70 against people's 0.98) and 0.22-0.31 the other way.
A classifier is a property of one set-up. The application must make "score some of your own videos and
see the held-out agreement" the normal path, and refuse to present a classifier's numbers on another
set-up without that check.

For scale: Sturman et al.'s own rearing classifier (13 DeepLabCut points, a neural network,
leave-one-video-out, trained per rater) agreed with the raters on 86 ± 3% of frames (published; a
different measure from kappa, not compared directly).

**With the general pose model's points** (ears, its own nose and tail base; `eval/tools/pose_on_sturman_tracks.py`,
then `behaviour_classify_sturman.py --parts lovo --source pose`, `classify_lovo_pose.json`; about 3 min of pose per
10-min video with 3 videos at once): head dips 0.66 -> **0.77** (people 0.76; seconds ICC 0.91-0.97 against 0.82-0.94),
supported rearing 0.85 -> 0.87 (people 0.87), unsupported rearing 0.54 -> 0.61 (people 0.70; seconds ICC 0.90-0.95
against 0.91-0.94), plus-maze rearing 0.22 -> 0.45; grooming unchanged (0.60 open field, 0.85 plus maze); stretches
0.33 -> 0.27. So: for behaviours of the head (dips, rearing) run the pose model first; grooming needs something
neither outline nor these five points give (paws, or the picture itself). A classifier trained with pose points
refuses tracks without them, in words.

**What the held-out card may and may not count (B6 review, session 22, 2026-11-25).** The card's kappa
in the application was the best of 162 smoothing settings judged on the same held-out probabilities:
on random features with labels unrelated to them, 3 videos, it read 0.01-0.08 where the truth is 0. It
is now nested (each fold's smoothing chosen on the other folds only); the classifier itself still keeps
the smoothing chosen on all videos. Folds are by **recording**, not by animal: two animals of one
social video share light, day and each other's features (one's speed is the other's `other_speed`),
so they always fall in the same fold, training needs two different videos, and a video counts as
"learned from" if any of its animals was. Videos with the behaviour are spread over folds first, and
training asks for the behaviour on at least two videos, so no training set is without it. Values on
videos the classifier learned from are fitted, not found: exports mark them (`learned_from_this_video`)
and the group table notes how many of each group they are.
