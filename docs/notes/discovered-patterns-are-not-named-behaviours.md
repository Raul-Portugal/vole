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
