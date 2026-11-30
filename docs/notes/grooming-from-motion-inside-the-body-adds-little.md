Summary: motion measured inside the animal's own cut-out, by body region, adds almost nothing to classifiers that already have the 11 pose points (open-field grooming kappa 0.602 to 0.617, people 0.683); not wired into the application (bar D4 missed).

Session 26 (2026-11-30), D4 in `docs/PARITY.md` sections 12-13. Code: `vole.behaviour.picture` (`regional_motion`,
`with_picture_signals`: the animal's rotated cut-out 48 x 32 px over 1.4 x 0.8 body lengths, absolute difference
with the picture 0.1 s before, mean in six regions front/middle/rear x left/right, divided by the video's usual
level), a "picture" feature tier in `vole.behaviour.features` when the signals exist. Tools:
`eval/tools/picture_signals_sturman.py` (about 13 s per 10-minute video), `behaviour_classify_sturman.py --source
pic`. Results `eval/results/behaviour_sturman/classify_lovo_pic.json` against `classify_lovo_pose.json`.

Sturman's videos, leave one video out, kappa against the raters' majority (people's pairwise kappa in brackets):

| | pose tier | pose + picture tier |
|---|---|---|
| Open field grooming | 0.602 | 0.617 (0.683) |
| Open field supported / unsupported rearing | 0.873 / 0.611 | 0.875 / 0.622 |
| Plus maze grooming | 0.845 | 0.844 (0.87) |
| Plus maze head dip / stretch / rearing | 0.770 / 0.266 / 0.446 | 0.767 / 0.287 / 0.451 |

A likely reason (not measured): once the nose, ears and head points are tracked, their own movement during grooming
already says the head moves while the body stays; the regional motion repeats it. Not tried: the pose
network's own picture features (the other half of the D4 idea; needs a per-frame feature export from the network),
or a picture classifier trained end to end on grooming clips (needs labelled clips from several labs). The module and
tier stay for experiments; the application does not compute them.
