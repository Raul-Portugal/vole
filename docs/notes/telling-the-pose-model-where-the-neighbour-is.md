Summary: giving the pose network the tracker's ellipses of this animal and its neighbours (BUCTD's conditioning) cut points that jump to a touching neighbour by 38-44% on a lab it trained on but only 12-25% on unseen labs, and not at all on real videos where the ellipses come from the tracker; not shipped (bar P5a missed). The code stays, off.

Session 26 (2026-11-30), P5 in `docs/PARITY.md` sections 12-13. Code: `vole.pose.crops` (`ellipse_from_track`,
`ellipse_from_points`, `condition_channels`), `PoseNet(in_ch=3)`, `TrainSettings.condition`, `run_pose` feeds a
conditioned model each animal's and the others' ellipses from the tracker. Tools: `eval/tools/parity/touching.py`
(labelled pictures by distance to the nearest other mouse), `touching_video.py` (real videos: the share of touching
moments where a point lies inside another animal's outline and not its own). Results
`eval/results/parity/touching_*.json`.

**The experiment.** Three models from the same start (model B's weights, model B's data, 12,000 more steps): B
itself, a control trained on with plain crops, and the conditioned one (picture + own ellipse + others' ellipses).
In training, ellipses come from the labels with the tracker's measured error (length 0.97, width 0.49 of nose to tail
base; centre off by 0.06 length, 15% large errors); on labelled pictures the same noise; in the application, the
fast tracker's ellipses.

**Labelled pictures, touching mice (centres within one body length), points that jump to the neighbour:**

| | B | control | conditioned |
|---|---|---|---|
| MARS pictures not trained on | 1.63% | 1.46% | **0.91%** |
| SLEAP `mice_hc` (unseen lab) | 1.21% | 1.21% | 1.06% |
| TriMouse (unseen lab) | 1.90% | 2.17% | 1.63% |

Error on mice alone unchanged (within 2.5%). Bar P5a asked for half of B's jumps: missed on all three. The gain is
largest where the model trained on that lab's pictures.

**Real videos (UDMT three mice, DAMM pairs; the tracker's outlines; no person's points), nose inside another
mouse's outline when touching:** UDMT 11.3% (control) against 12.9% (conditioned); CalMS21 clip 4.8 / 4.7; home cage
1.2 / 1.7; operant 0.1 / 0.1. Ears mixed (better on UDMT and CalMS21, worse in the home cage). No consistent gain. The
likely reason: when mice press together the tracker's own outlines and ellipses are least right, which is exactly
when the conditioning should help; the noise used in training does not reproduce a merged or swapped blob. The
shipped model C (all data) is worse than B here: nose on the neighbour UDMT 14.5% (B 11.4%), CalMS21 6.3 (5.0), home
cage 2.5 (0.9), operant 1.6 (0.2); its ears are level or better. Checked whether B should serve social tests
(owner's request): no. On labelled pictures neither saw, touching mice, C is level with B on MARS (jumps 1.50 /
1.63%, nose error 5.0 / 4.7% of the length) and better on SLEAP `mice_hc` (jumps 0.90 / 1.21%, nose 4.0 / 4.8%)
(`eval/results/parity/touching_bc_*.json`). On UDMT the two noses disagree about the outline on 957 of 17,861
touching moments, but in 592 they are within 0.15 lengths of each other on the line between two outlines; of the
365 clear disagreements, 24 judged by eye (`eval/tools/parity/touching_disagree.py`, not a trained rater): B better
in about 10, C in 5-7, both on the neighbour in about 7. A gain of B on about 2% of touching moments in one video,
against C's equal or better labelled results: not worth a second shipped model. C stays for every test. White
mice on white bedding (DAMM `top_white_iphone_3`) could not be checked: the tracker finds them too rarely.

**Not tried, and what would be needed:** ellipses from the pose model's own previous frame (the tracker is not
needed then, but errors feed back), or a bottom-up model (part affinity fields, SLEAP's and DLC's multi-animal
route), which needs labelled multi-animal pictures from many labs. Until then, a point on the neighbour is caught
by Review's least-sure moments and the contacts list, not by the network.
