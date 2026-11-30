Summary: a movement description learned without labels from 505 recordings (masked modelling of the 11 points) doubles rearing agreement when a classifier moves from the open field to the plus maze with 20 labelled bouts (kappa 0.13 to 0.26) but stays far from people (0.69); grooming already carries over without it. Not in the application (D-bar 5 missed).

Session 26 (2026-11-30), D3 in `docs/PARITY.md` sections 12-13. Code: `vole.behaviour.embedding` (egocentric inputs
at 25 per second, `MotionModel` over 2.56-s windows with ONNX Runtime, `learned_features`; tests in
`tests/behaviour/test_embedding.py`). Tools: `eval/tools/parity/motion_pretrain.py corpus|train` (the Bohacek lab's
DeepLabCut points from Zenodo 11235068, 8186065, 8188683: 561 recordings, about 100 hours, open field, plus maze,
light/dark box and others; Sturman's recordings and the forced swim left out; transformer d=128, 4 layers, 32
numbers per moment; 30,000 steps, 20 minutes on the graphics card; held-out restoration error 0.207),
`eval/tools/parity/transfer_sturman.py` (results `eval/results/parity/transfer_sturman.json`).

Test: Sturman's lab points, classifiers trained on all 20 open-field videos plus k bouts labelled on the other
plus-maze videos, judged on each plus-maze video against the raters' majority (people 0.687 rearing, 0.87 grooming).
Apparatus features (wall distance, nose beyond the floor) and the outline's (area, elongation) left out of every set.

| kappa on the plus maze | k = 0 | 5 | 10 | 20 |
|---|---|---|---|---|
| Rearing, hand-made features | 0.10 | 0.10 | 0.13 | 0.13 |
| Rearing, hand-made + learned | 0.11 | 0.17 | 0.22 | 0.26 |
| Rearing, learned + speed only | 0.10 | 0.11 | 0.12 | 0.14 |
| Grooming, hand-made | 0.69 | 0.81 | 0.81 | 0.78 |
| Grooming, hand-made + learned | 0.55 | 0.77 | 0.80 | 0.79 |
| Grooming, learned + speed only | 0.27 | 0.60 | 0.71 | 0.73 |

Reading: five plus-maze bouts already bring the hand-made grooming classifier within 0.1 of people. A likely
reason rearing does not carry (not measured): plus-maze rearing, mostly away from a wall, looks different from
open-field rearing against a wall; the learned description helps the classifier learn it from few bouts, but not
enough. The leave-one-video-out check on one apparatus was cut
for time (about 30 s per classifier fit; the full run is 2.5 hours): with hand-made features only, open-field
supported rearing 0.683 and unsupported 0.438 without the apparatus features (0.873 and 0.611 with them).

Practical advice stays: label on the user's own apparatus (`docs/notes/behaviour-classifiers-need-the-users-own-videos.md`).
Not tried: a larger model or corpus (the MABe 2025 winners used far more data), fine-tuning the model with the
labelled bouts instead of training trees on its output, or the description as input to discovery.
