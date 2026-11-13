# Feasibility test: nose, tail base and heading from the outline alone (2026-11-12, numbers refreshed 2026-11-13)

**Answer.** On 570 real frames labelled by a person, the outline-based method put the nose a
median of 3.3% of body length from the human label (about 3 mm for a mouse 9 cm from snout to
tail base), heading within 2.3°, and named head and tail the wrong way round in 1.9% of frames
when each frame was analysed entirely on its own. The design's nose bar (median ≤ 8 mm) is met
with margin on this data. Nose-dependent assays may therefore be offered with the fast tracker,
subject to the limits below.

All numbers are **measured** with `eval/spikes/nose_feasibility/run.py` on the product code in
`src/vole/tracking/classical/` (background, segmentation, shape analysis). Raw output:
`eval/results/nose_feasibility.json`.

## Data

DeepLabCut open-field set (Zenodo 4008504, CC-BY 4.0): frames with snout, both ears and tail
base labelled by one person.

- **Used: 570 frames** from the six recordings stored as full 640×480 camera pictures
  (`m1s1, m1s2, m2s1, m3s1, m3s2, m4s1`; four mice). Black mouse on a light floor, with a soft
  shadow around the body and a doubled, blurred tail in many frames.
- **Not usable: 496 frames** from seven recordings (`m5s1` to `m8s1`). Each of those frames is
  a different crop of the camera picture, so an empty-arena picture cannot be built from the
  labelled frames. They are suitable for testing pose mode, not this method.

The empty arena was learned from the labelled frames of each recording (47 to 116 per
recording). Each frame was then analysed alone: no direction of travel and no continuity between
frames. That is the hardest case for telling head from tail; the tracker will also have the
whole video.

Lengths are given as a share of the labelled snout-to-tail-base distance, because the dataset
has no scale. Millimetre figures assume 9 cm for that distance, which is **unverified**.

## Results

Animal shrunk to 70 pixels long before analysis (a typical size in assay videos):

| | All 570 | Recordings I inspected while adjusting (347) | Recordings never inspected (223) |
|---|---|---|---|
| Animal found | 100% | 100% | 100% |
| Tail found | 97.0% | 97.7% | 96.0% |
| Head and tail the wrong way round | 1.9% | 2.6% | 0.9% |
| Nose error, median / 90th percentile (% of body length) | 3.3 / 9.4 | 3.2 / 8.1 | 3.3 / 10.2 |
| Tail-base error, median / 90th percentile | 4.3 / 9.8 | 4.3 / 10.9 | 4.4 / 8.4 |
| Heading error, median / 90th percentile (when ends are right) | 2.3° / 6.8° | 2.2° / 6.6° | 2.6° / 7.1° |

These are the figures after the segmentation changes of 2026-11-13 (see the last section). The
first version of this test gave 2.1% wrong-way and 3.2% nose error.

Nose and tail-base errors are computed with the ends named correctly; the wrong-way-round rate
is reported separately because the tracker resolves it differently (over the whole video).

Effect of the animal's size in the picture (all 570 frames):

| Animal length in pixels | Head/tail wrong | Nose error median / 90th (% body) | Heading median |
|---|---|---|---|
| 70 | 1.9% | 3.3 / 9.4 | 2.3° |
| 50 | 1.9% | 3.7 / 9.1 | 2.2° |
| 35 | 2.6% | 4.5 / 9.4 | 2.4° |
| 25 | 6.3% | 5.7 / 10.9 | 2.7° |

At 25 pixels the wrong-way rate is worse than in the first version of this test (1.2%): the
slight smoothing added on 2026-11-13 to cope with sensor noise blurs a tail that is only one or
two pixels wide. The tracker works at about 40 pixels by default.

## What made it work, and what did not

The first version confused head and tail in 20% of frames. Three causes, found by looking at
the failures:

1. **A soft rim around the whole body** (shadow and blur) was mistaken for a tail, because a
   ring around the body is thin. Fix: look for thin parts of the *whole* silhouette, so the rim
   stays with the body.
2. **The snout and ears** are also thin parts sticking out of the body, and were sometimes taken
   for a short tail. Fix: a tail must be at least 40% of body length.
3. **A tail lying inside a wide shadow** was not thin in the silhouette. Fix: look for thin
   dark *ridges* in the grey-level difference, which a tail forms even inside a shadow.

After these, the remaining 2% are mostly frames where the tail is hidden under the body or
against the wall.

## Limits of this test

- **One laboratory, one camera, one coat colour, high contrast.** The method was adjusted on
  three of the six recordings. The three never inspected gave the same figures, but they are the
  same setup. Low contrast (a black mouse in a dark closed arm), bedding, and implant cables are
  untested here.
- **No scale**, so millimetres are approximate.
- **The 90th percentile is three times the median**: one frame in ten has a nose error near 10%
  of body length (about 9 mm). For object exploration scored at 2 cm from the object this
  matters at the boundary; the manual-versus-automatic comparison must be run on real
  object-recognition videos before that assay is trusted.
- When the tail is not visible, the single-frame guess is weak and says so (its evidence score
  is low); those frames depend on the whole-video pass, which is not yet built.

## Consequences for the plan

- The outline-based nose passes its bar on this data, so the plan's fallback ("nose-dependent
  assays require pose mode") is not triggered. They stay scheduled with pose mode in milestone
  5 anyway, because they need validation against manual scoring on their own videos.
- The head/tail bar (wrong on ≤ 0.5% of frames) is not met by single frames (1.9%; 2.1% was the
  first version of this test). It is to be met by the tracker's whole-video pass, which has
  **not yet been measured on real frames** (the labelled frames are isolated stills, so this
  needs labelled consecutive frames).
- The seven recordings unusable here are the right test set for pose mode.

## Update, 2026-11-13: a regression that only real frames showed

While the tracker was being hardened against the synthetic scenarios, three changes to
segmentation (a lower absolute threshold, slight smoothing, and rules about where and in which
direction a tail may attach) improved or left unchanged every synthetic number and raised the
wrong-way rate on these real frames from 2% to 12%. The causes were a silhouette that sprawled
into faint shadow, and real, curled tails being rejected by the direction rule.

What restored it: the tail rules were withdrawn, and the silhouette threshold was made relative
to the animal's own contrast (at least 20% of its strong difference from the floor), so a
strongly contrasting mouse sheds its faint shadow while a faint mouse keeps everything above
the noise. That one setting was chosen among four values (10%, 15%, 20%, 30%) by looking at the
summary figures for all recordings, including the three never-inspected ones; their individual
failure frames have still not been looked at. The result was flat between 10% and 20%.
Because their summary figures entered that one choice, those three recordings are no longer a
fully untouched check (noted by the milestone 0 review, 2026-11-13): read the 0.9% wrong-way
figure on them as slightly optimistic.
