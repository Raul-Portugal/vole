Summary: on CalMS21's held-out mice, Vole's pair classifiers match published investigation and mount scores (F1 0.85, 0.92) and since the session 22 classifier attack too (0.77, was 0.66), though half the short attack bouts are still missed.

Session 19 (2026-11-21), milestone "Behaviour" phase B4. Data: CalMS21 task 1 (Sun et al. 2021, CaltechDATA
s0vdx-0k302, CC BY 4.0, downloaded `task1_classic_classification.zip` only, 457 MB): a black resident and a white
intruder, the dataset's own 7-point pose, one expert's frame labels; 70 training videos (507,738 frames) and 19 test
videos (262,107 frames) with different animals. No video was used (Vole's own tracking of these videos is not
measured). Tool `eval/tools/calms21.py convert|check`, results `eval/results/calms21/task1_pairs.json`, about 30 min
on the laptop CPU. The tracks are built from the dataset's points (body centre = mean of neck and hips; no outline,
so outline-only features are left out of training automatically).

Trained with `vole.behaviour.classify.train` exactly as the application does (5-fold by video inside the training set
for the smoothing), judged once on the test set, frame F1 over all test videos joined (the dataset's rule):

| Behaviour | F1 | precision / recall | bouts matched | published (LISBET model card) |
|---|---|---|---|---|
| investigation | 0.849 | 0.82 / 0.88 | 775 of 1,068 | 0.84 |
| mount | 0.924 | 0.93 / 0.92 | 164 of 195 | 0.90 |
| attack | 0.655 | 0.91 / 0.51 | 109 of 258 | 0.75 |
| mean of the three | 0.809 | | | 0.83; A-SOiD paper 0.874 |

**Measured again 2026-12-23** (the behaviour comparison, `eval/results/bh_compare/vole.json`, the classifier since commit
`2dcbe2b`: folds by recording, smoothing chosen inside them): investigation 0.849, mount 0.924, **attack 0.765** (0.87 /
0.68; 138 of 258 bouts), mean 0.846. What follows describes the older run in the table.

Attack: the smoothing chosen on held-out training videos (threshold 0.8, bouts under 0.6 s dropped) favours
precision; many attacks are shorter. A smoothing grid with shorter minimum bouts, or choosing by F1 rather than
kappa, are the obvious tries (not done). Pair features (`:other`) are what carry these behaviours.
Published figures: LISBET's Hugging Face model card (gchindemi/lisbet32x4-calms21UftT1-classifier), A-SOiD bioRxiv
2022 (read second hand); not rerun by us.
