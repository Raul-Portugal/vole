Summary: rules without training give head-dip and plus-maze grooming seconds per video that agree with people as well as people agree with each other, but not bout counts, open-field grooming or stretch-attend; motion inside the outline does not mark grooming.

Session 19 (2026-11-20), milestone "Behaviour" phase B1. Data: Sturman et al. 2020 (videos CC BY 4.0;
rater labels GPL-3.0, evaluation only), Vole's own tracks with the new `body_motion` signal
(`eval/out/sturman_*_b1`). Tool: `eval/tools/behaviour_sturman.py rules`; results
`eval/results/behaviour_sturman/rules_*.json`. Thresholds chosen leaving each video out (the best
mean kappa on the other videos), so every figure is on a video the threshold never saw. "People" is
each rater against each other rater; ICC is absolute agreement of per-video totals across videos.

| Rule (videos) | kappa software / people | seconds ICC software / people | bouts per video, software / people |
|---|---|---|---|
| Head dip, nose past the edge (plus maze, 5) | 0.61 / 0.76 | 0.87-0.96 / 0.82-0.94 | 58 / 31-42 |
| Grooming, slow and round (plus maze, 5) | 0.78 / 0.87 | 0.98-0.99 / 0.98-0.995 | 18 / 24-26 |
| Rearing against the wall (open field, 20) | 0.66 / 0.87 | 0.39-0.65 / 0.80-0.94 | 61 / 49-51 |
| Grooming (open field, 20) | 0.33 / 0.68 | about 0 / 0.64-0.81 | 9 / 3-6 |
| Stretch-attend, Holly et al.'s rule as published (plus maze, 5) | 0.22 / 0.48 | 0.07-0.28 / 0.38-0.74 | 81 / 14-21 |

What this taught:
- **Nose past the floor's edge is one signal for two behaviours**: a head dip on a maze, rearing
  against the wall in a walled open field (the head rises over the wall's top in the picture). Its
  totals are close to people's on the plus maze; its bouts are split where people see one.
- **Grooming from above is shape, not motion.** Rounder (elongation 1.47 against 1.82 for slow moments
  nobody labelled) and slow. The new `body_motion` (share of the body whose picture changed over 0.2 s,
  travel removed) is the same in grooming and in slow unlabelled moments (median 2.04 against 2.05 per
  second): a still mouse sniffs and turns its head as much. Kept as a feature; it does not make a rule.
  In the open field grooming is rare (15-19 s per 10 min) and the rule fails; on the plus maze it is
  long (about 200 s) and the rule's totals match people's.
- **Holly et al.'s stretch-attend rule does not carry over** to these videos: it finds 111 s where
  people found 24-40 s. People agree poorly on stretches too (kappa 0.48). Our outline excludes the
  tail; theirs may not have.
- **Unsupported rearing** differs from other moments in none of the outline features (length 1.00
  against 1.02 of the usual); it needs a classifier, if anything.
- Bout counts from rules are not trustworthy: report seconds, and counts only with a warning.
  Choosing thresholds by moment kappa does not penalise split bouts.

Next (B2): classifiers on windowed features, judged the same way; these rules are their baseline.
Published reference: Sturman et al.'s own rearing classifier (13 DeepLabCut points, leave-one-video-out)
agreed with the raters on 86 ± 3% of frames; their head-dip rule correlated with people's counts at
r = 0.92 (5 videos).
