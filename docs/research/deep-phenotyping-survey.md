# Deep phenotyping: what exists (survey, 2026-11-20)

Summary: no behaviour-discovery or classifier tool with a permissive licence has been validated on our
inputs (an outline plus 3-5 points); the licence-safe route is to reimplement published ideas, and the
evidence says to build supervised classifiers first (they can be checked against people) and
unsupervised discovery second.

Gathered in session 19 by three research agents (Sonnet, medium effort) reading repositories, LICENSE
files and papers, then spot-checked by me where a decision rests on it (licences of A-SOiD, JABS,
DLCAnalyzer, BehaviorFlow read directly; Sturman's labels counted from the files). "Not verified" means
no one read the primary source. The plan built on this is `docs/PHENOTYPING.md`.

## 1. Licences decide what we may do

| Tool | What it is | Licence (read from the repository) | For us |
|---|---|---|---|
| keypoint-MoSeq, depth MoSeq | AR-HMM / switching linear dynamics on aligned keypoints | Harvard non-commercial academic | Export to it; never depend on or copy. Paper ideas only. |
| B-SOiD | features → UMAP → HDBSCAN → random forest | GPL-3.0 | Paper only |
| A-SOiD | active-learning random forest | "Clear BSD ... for academic and research use only" (read 2026-11-20) | Paper only |
| VAME | GRU variational autoencoder + HMM | GPL-3.0 (both repositories) | Paper only |
| BehaviorFlow (von Ziegler 2024) | group statistics on cluster transitions | GPL-3.0 (read 2026-11-20) | Paper only |
| SimBA | ~500 hand-made pose features + random forest | BSD-3 modified for academic use only | Paper only |
| DeepEthogram | pixels, optical flow + CNN, needs NVIDIA GPU | Harvard non-commercial | Paper only |
| JAABA, LabGym, BehaviorDEPOT, Live Mouse Tracker | various | GPL-3.0 | Paper only |
| LISBET | transformer on pose | Geneva academic non-commercial header | Paper only |
| MARS | XGBoost per behaviour + HMM smoothing, mouse pairs | no licence file found | Paper only |
| **JABS** (Jackson Lab) | window features from 12 points + random forest / XGBoost | **MIT** (read 2026-11-20) | May read and borrow code, with credit |
| **DeepOF** | rule annotators, Gaussian-mixture VAE, social | **MIT** | May read and borrow |
| **BehaveMAE / hBehaveMAE** | masked autoencoder on keypoint sequences | **Apache-2.0** | May depend on (needs a GPU to train) |
| **CEBRA** ≥ 0.4 | contrastive embedding | Apache-2.0 (EPFL patent filed on the method) | Not a syllable method; avoid while the patent is unclear |
| BehaveNet | video autoencoder + AR-HMM | MIT | Unmaintained since 2023, video input; not useful |
| AmadeusGPT | an LLM writes analysis code | Apache-2.0 | Needs an online LLM; does not fit an offline laptop tool |

## 2. Supervised classifiers: what works

- **The common recipe** (MARS, JABS, SimBA, A-SOiD): per-frame features from pose (distances, angles,
  speeds), summarised over several windows (MARS: 0.1, 0.37, 0.7 s; JABS: up to 60 frames either side),
  one boosted-tree or random-forest classifier per behaviour, then smoothing: stitch short gaps, drop
  short bouts (JABS tunes both per behaviour), or an HMM so one behaviour wins per frame (MARS).
  JABS found XGBoost better than random forest at the same window and training size; grooming per-frame
  accuracy 0.936 from 10 training videos; halving the training data cost about 1% true-positive rate.
- **Labelling cost.** SimBA's own classifiers used 103k-472k labelled frames. MARS: the number of
  labelled *bouts* predicted performance better than frames; performance grew roughly logarithmically.
  A-SOiD (active learning: label where the model is least sure) matched a full-data classifier on
  CalMS21 with about 12% of the labels (macro F1 0.874 for attack, investigation, mount).
- **How they mislead.** SimBA validates on random frames, which leaks neighbouring frames across the
  split; hold out whole videos. Absolute position and distance to the wall make classifiers set-up
  specific (MARS review). JABS's reviewers advise reusing a classifier only with the same pose model;
  JABS classifier files work only on the same install. People disagree most at bout starts and ends,
  so bout-level scores with overlap tolerance are fairer than frame scores.
- **Transfer.** No tool shows reliable use of a grooming or rearing classifier on another lab's set-up
  without retraining or at least retuning. Rule-based measures with few thresholds transfer best
  (BehaviorDEPOT freezing: F1 0.91-0.95 in other labs after threshold optimisation).
- **Pixels instead of points.** DeepEthogram (GPU) and LabGym (outline "pattern images", CNN+LSTM, runs
  on a laptop; 96% on 20 home-cage behaviours within one lab) classify from the image, which is how
  grooming (forepaws at the face, body still) is seen when the points do not include paws.

**Rule-based detectors with published numbers, few points:**
- *Stretch-attend posture* (MATSAP, Holly et al. 2016, PMC4977506): silhouette ellipse eccentricity
  > 0.90 (open field) or > 0.89 (plus maze) and body-centre speed < 12 or 8 cm/s, runs ≤ 0.5 s
  dropped, 1-s bins. Open field accuracy 90.5% (people 92.7% against consensus); plus maze 85.6%, but
  duration underestimated (166 s against 226 s). Male Swiss mice only. Directly implementable from our
  outline.
- *Freezing*: BehaviorDEPOT (we already have our own rule, checked against a person, session 14).
- *Head dips, rearing from the top*: no peer-reviewed rule with numbers was found.

## 3. Unsupervised discovery: what works

- **keypoint-MoSeq** (Weinreb 2024): egocentric alignment, PCA, AR-HMM then a switching linear dynamical
  system that models keypoint noise apart from pose dynamics; syllables at one timescale (~400 ms
  median, set by a stickiness parameter). Needs a GPU in practice (30-60 min per 5 h of data); its
  documentation recommends "a few hundred thousand frames". Runs differ between random seeds; the
  authors fit about 20 and rank them. Validated against accelerometry, dopamine photometry, an
  environmental-enrichment effect and (modestly) human labels; used 7-21 points.
- **B-SOiD** (Hsu & Yttri 2021): relative features over 100 ms, UMAP, HDBSCAN, then a random forest to
  label new data fast; laptop CPU; about 6 points. No human-label accuracy in the paper; the cluster
  count depends on parameters; repository stale since 2024.
- **VAME** (Luxem 2022): GRU autoencoder on 0.5 s windows, HMM, communities; GPU preferred; the
  maintained fork lists bugs in the loss and normalisation.
- **Independent comparison** (Mlost et al., Patterns 2025, PMC12142628): 56 mice, 10 min open field,
  11 DeepLabCut points, 3 experts labelling 3,000 frames into 10 behaviours. B-SOiD and keypoint-MoSeq
  tied on agreement with the people; VAME lowest. B-SOiD most stable across runs (tested on 3 mice
  only); keypoint-MoSeq best at labelling new data. One set-up.
- **Not found:** any study of whether syllables reproduce across labs or set-ups. MouseGPT (arXiv 2025)
  argues syllables are not homogeneous in meaning (read second hand).
- **None of these has been tried with only nose, tail base and body centre.** With three points the
  aligned pose is two or three numbers; the outline (length, width, area, shape change) is what would
  carry posture for us.

**Group statistics.** keypoint-MoSeq: permutation Kruskal-Wallis per syllable, Dunn's pairs,
Benjamini-Hochberg across syllables; its maintainers note (issue 329) that 5 against 5 animals can never
reach significance after correction across 20+ syllables. BehaviorFlow (von Ziegler et al., Nature
Methods 2024) tests the whole transition pattern between clusters per animal against shuffled group
labels, which gains power with small groups (paper read second hand; code GPL-3.0).

## 4. Data with a person's behaviour labels (for checking, not training a shipped model)

| Data | Licence | Content | Use |
|---|---|---|---|
| **Sturman et al. 2020** (videos Zenodo 3608658; labels in DLCAnalyzer, GPL-3.0) | videos CC BY 4.0; labels GPL-3.0 | **Already downloaded.** Open field: 20 videos × 10 min, 3 raters: supported rearing (~1,000 bouts per rater), unsupported rearing (~700), grooming (~90), jumping (5). Plus maze: 5 videos, 3 raters: head dips (~190 per rater), protected and unprotected stretches, rearing, grooming. DeepLabCut tracking of 13 points also downloaded. | Main single-animal check, with a person-against-person baseline. Evaluation only (GPL labels). |
| **CalMS21** (CaltechDATA s0vdx-0k302) | CC BY 4.0 (verified) | Black resident + white intruder, top view; attack, mount, close investigation; task 2 has several annotators' styles; MARS pose; mp4 videos 28.3 GB | Pairs check; licence clean, so also usable to train a shipped pairs classifier. |
| Bohacek lab open field, diazepam (Zenodo 11235915), yohimbine (8188683), stress models (8186065), other tests (11235068) | CC BY 4.0 | Top-view MP4 + DeepLabCut, 32 / 32 / 411 / 296 recordings with dose or stress group; **no behaviour labels** | Does discovery find a known drug effect, and not find one in shuffled groups. Diazepam is 2.1 GB. |
| keypoint-MoSeq example data (Zenodo 10636983) | CC BY 4.0 | keypoints only, no video | method comparison only |
| Mouse Lockbox (TU Berlin, DepositOnce 25033) | CC BY 4.0 | 110 h single mice solving lockboxes, 3 views, two raters' frame labels on 13% | task-specific behaviours; low priority |
| JAX grooming (Zenodo 4646088) | CC BY-NC-ND 4.0 | 1,253 clips, per-frame grooming, frames at 112×112 | evaluation only, poor fit |
| RGB-D rat (Zenodo 3636136) | CC BY-NC-ND 4.0 | depth video, rearing and grooming labels | evaluation only, depth not colour |
| MABe22 | none stated | mouse triplets | do not use without the authors' word |
| CRIM13 | original not verified | 237 pair videos, 13 actions | check the licence before use |
| Golden lab resident-intruder (OSF tmu6y) | not verified | videos + SimBA annotations | check the licence before use |

**Gap:** no openly licensed (CC BY or freer) top-view video with a person's rearing, grooming or head-dip
labels exists beyond Sturman's, whose labels are GPL-3.0. So Vole cannot ship a pre-trained rearing or
grooming classifier from open data today; users train their own, and rule detectors need no training.
