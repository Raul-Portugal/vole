Summary: patterns found without labels last a behavioural timescale and partly recur, but match people's behaviours only loosely (supported rearing best, unsupported rearing not at all); read them as exploratory.

Session 19 (2026-11-21), milestone "Behaviour" phase B5. `vole.behaviour.discover` (sticky hidden Markov model over
posture and movement features; see its module text). Tool `eval/tools/discover_sturman.py --source pose`, result
`eval/results/discover/sturman_oft_pose_k20.json`: Sturman et al.'s 20 open-field videos (10 min each, Vole's tracks
with the general pose model), 20 patterns, 5 fits, 118,328 moments at 10 per second; the raters' majority labels
(GPL-3.0, evaluation only) used only to judge.

- **Stability**: the five fits agreed with adjusted Rand index 0.51 on average (0.45-0.56 with the best); 14 of 20
  patterns recurred in most fits. Log-likelihoods of the fits within 0.2% of each other: several equally good
  answers exist. Typical bouts 0.3-0.8 s (the timescale MoSeq-style models aim for).
- **Against people**: normalised mutual information between patterns and labels 0.14. Supported rearing: three
  patterns are mostly rearing; together they hold 49% of it at 61% precision. Grooming: the best pattern holds 43% of
  it at 38% precision. Unsupported rearing: no pattern. The patterns describe posture and speed ("fast and long",
  "short with the nose pulled in", "turning fast"), not the categories people score.
- Published context (read second hand, `docs/research/deep-phenotyping-survey.md`): Mlost et al. 2025 found
  B-SOiD and keypoint-MoSeq only moderately aligned with three experts on one set-up; nobody has shown patterns
  reproduce across labs. Consistent with this.
- Consequences in the application: the Behaviours window calls discovery exploratory, numbers patterns, says how
  many came back in most fits, and compares groups only animal by animal.

Also found here: on the Bohacek lab's diazepam rig (fisheye, transparent walls hugging the floor in the picture,
`eval/tools/diazepam.py`) the fast tracker with default settings found the mouse in **0%** of frames: every frame
counted as "something reaching in", from the mouse's reflection in the walls inside the band watched beyond the
floor. A band of 0.2 body lengths (and lean-over 0.2) fixed it. The application exposes no such setting; a rig like
this one would fail there with no way out (gap 21 in STATUS).

**Does it find a known drug effect, and only real ones?** Bohacek lab's diazepam open field (Zenodo 11235915, CC BY
4.0; 32 mice, 8 each after saline, 1, 2, 3 mg/kg; Vole's tracks with the narrower band, mouse found 99.7-100%; first
10 min; 20 patterns, 5 fits; `eval/tools/diazepam.py discover`, `eval/results/discover/diazepam.json`; fitting 7 min):
- Saline against 3 mg/kg: the overall transition test p = 0.055; no single pattern after Benjamini-Hochberg (smallest
  q 0.12), six with p 0.018-0.038 before correction and Hedges' g 1.1-1.2 (e.g. a stable pattern of fast turning
  with a fast-moving nose: 4.1% of the time after saline, 1.5% after 3 mg/kg). All four doses: overall p = 0.20.
- The classic measures from the same tracks, for scale: centre time 136 s after saline, 80 s after 3 mg/kg
  (permutation p = 0.039); distance 52 m and 72 m (p = 0.078). The effect is modest with 8 mice per group, and
  discovery found it no better than the classic measures.
- False alarms: random halves of the 8 saline mice, 40 times: overall p < 0.05 in 0 of 40 (the smallest p 4 against 4
  allows is 0.014). Random halves of the saline and 1 mg/kg mice: 2 of 40 overall, 3 of 40 with any pattern after
  correction (some real dose difference may sit in that mix). Calibrated about as a test at 5% should be.
- Agreement between fits: adjusted Rand index 0.58; 13 of 20 patterns recurred.
The published claim that transition-based tests gain power with small groups (von Ziegler et al. 2024, read second
hand) is not reproduced here; their own analysis of these data was not repeated.

**Fixed in the B6 review (session 22, 2026-11-25).** In the application, discovery had used the whole
recording (the hand placing the animal included) while behaviours used the analysis window; it now
uses each subject's window, in the video's own timestamps (`DiscoverSettings.window_s` stays relative
to the first frame for the evaluation tools). Pattern numbers are arbitrary per fit, so the names a
person gave are cleared when discovery runs again. The features are those every subject has: a subject
missing one (points imported without an outline) used to drop out of the comparison unseen.
