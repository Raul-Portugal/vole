# Pose and discovery: what DeepLabCut, SLEAP, Lightning Pose and keypoint-MoSeq offer (survey, 2026-11-25)

Summary: Vole's network is not what separates it from DeepLabCut and SLEAP; data, multi-animal pose, temporal
refinement and an independent head-to-head benchmark are. SuperAnimal-TopViewMouse's method can be rebuilt; its
data cannot (only 2 of its 13 sources are openly licensed, and Vole already trains on both). keypoint-MoSeq's model
is fully described in its paper and can be reimplemented; nobody has shown its syllables reproduce across labs.

Gathered in session 24 by three research agents (Opus and Sonnet, medium effort) reading papers, documentation,
model cards, Zenodo records and LICENSE files, then spot-checked by a fourth fetch where a plan decision rests on it.
"NV" = not verified first-hand. Licences recorded earlier stay in `docs/notes/licence-boundaries.md` and
`docs/research/deep-phenotyping-survey.md`; the plan built on this is `docs/PARITY.md`.

## 1. SuperAnimal-TopViewMouse (Ye et al., Nature Communications 2024; arXiv 2203.07436 v4; DLC 3.0.2 model zoo)

- **Models offered now** (Hugging Face `mwmathis/DeepLabCutModelZoo-SuperAnimal-TopViewMouse`): top-down
  `hrnet_w32`, `hrnet_w48`, `resnet_50`, `resnet_101`, `rtmpose_s/m/x` (RTMPose-x crop 288x384), with Faster R-CNN
  detectors (ResNet-50 FPN v2, MobileNet v3); bottom-up DLCRNet (TensorFlow, older).
- **27 points**: nose, left/right ear, left/right ear tip, left/right eye, neck, head midpoint, mid back, mouse
  centre, mid backend 1-3, tail base, tail 1-5, tail end, left/right shoulder, midside, hip.
- **Training ideas** (all reimplementable from the paper):
  - *Keypoint gradient masking*: a dataset's loss counts only the points it labels. DLCRNet zero-shot on the
    DLC open field 14.31 px with masking, 27.90 px without.
  - *Memory replay* in fine-tuning: points the user did not label are filled with the zero-shot model's
    predictions above 0.7 confidence, so fine-tuning does not forget them.
  - *Video adaptation*: the model's own confident predictions on the user's video become pseudo-labels for a
    short fine-tune (about 40 to 12 frames/s while adapting).
  - *Spatial-pyramid test-time scaling* (several input heights, median): not needed for top-down models.
- **Published accuracy** (paper, read in the arXiv text):

  | Test | Result |
  |---|---|
  | DLC open field, held out of training, HRNet-w32 zero-shot | 95.2 mAP, 4.88 px mean error |
  | TriMouse, held out, zero-shot | 76.1 mAP, 9.01 px |
  | Fine-tuned with 1 / 10 / 100% of the data, DLC open field | 98.8 / 99.9 / 99.9 mAP |
  | 10 labelled frames, DLC open field | 7.68 px (SuperAnimal start) against 18.14 px (ImageNet start); ImageNet needed 101 frames for 6.28 px |
  | Headline | "10-100x more data-efficient" |

- **Known weaknesses** (model card): false detections from lighting, contrast and objects; two close mice
  detected as one; one white-mouse dataset only (mostly C57BL/6J); labs placed points differently; nose-tail swaps
  from matching keypoints across datasets; not for other views or high precision without fine-tuning.
- **TopViewMouse-5K**: 13 datasets, about 5,000 images, about 7 labs (images per source only in a figure: NV).

  | Source | Openly available? |
  |---|---|
  | Bohacek lab (ETH): 3CSI, BM, EPM, LDB, OFT | Videos CC BY 4.0 (Zenodo 3608658); **hand keypoint labels not public**; their DeepLabCut *outputs* are in GPL DLCAnalyzer and in CC BY Zenodo sets (below) |
  | Chan lab BlackMice | CC BY 4.0, Zenodo 4556331: **Vole uses it** |
  | DLC open field | CC BY 4.0, Zenodo 4008504: **Vole uses it** |
  | Golden lab WhiteMice | source and licence NV |
  | TriMouse (Lauer 2022) | Zenodo 5851157 says **CC BY 4.0** (checked); 161 frames, 3 mice, 12 points; the benchmark site states no licence (checked); an earlier report of CC BY-NC there was not confirmed |
  | Kiehn lab (open field, swimming, treadmill) | given privately; not public |
  | MausHaus (Mathis) | only inside TopViewMouse-5K |

- **Distillation**: the weights are licensed "for academic, non-commercial purposes only", non-transferable;
  outputs and derived models are not addressed. Training a shipped BSD model on SuperAnimal predictions goes beyond
  that purpose. **Not permitted for a shipped model** without a licence from EPFL (our reading, not legal advice).
  Running it to *evaluate* Vole, in an academic setting, is within its terms. Vole can already run it from the
  user's own DeepLabCut installation (`vole.pose.deeplabcut_run`), never shipping it.

## 2. Other keypoint label sets

| Data | Licence (as read) | Content | For Vole |
|---|---|---|---|
| TriMouse (Zenodo 5851157) | CC BY 4.0 on Zenodo (checked) | 161 frames, 3 mice, 12 points, top | Train + test multi-animal; ask the authors to confirm |
| maDLC Parenting (Zenodo 5851109) | Zenodo CC BY 4.0, website CC BY-NC (NV) | 542 frames, adult 12 points, pups 5 | Ask the authors |
| ADPT home-cage social mice (Zenodo 14218678, Tang 2024) | **CC BY 4.0** (checked) | `labeled-data.zip` 574 MB + a video 911 MB; frame count, points and view not stated | Most promising new lead; open it to see |
| SLEAP `mice_hc`, `mice_of` | no licence stated | 1,474 frames of white mouse pairs from above (5 points); 1,000 from below | Ask the authors (white mice on light bedding: what Vole lacks) |
| MARS pose (CaltechDATA D1.2011), Lightning Pose CRIM13 (built from MARS labels) | CC BY-NC 4.0 | 15,000 frames, 7 points, pairs | Evaluation only |
| CalMS21 keypoints | CC BY 4.0 (project check, session 19) | MARS **tracker output**, not people | Behaviour labels fine; training pose on its points would be distilling MARS (weights CC BY-NC) |
| Bohacek lab DeepLabCut outputs: diazepam (Zenodo 11235915), yohimbine (8188683), stress models (8186065), other tests (11235068), ketamine (22705644) | CC BY 4.0 | 32 + 32 + 411 + 296 + recordings, top view, DeepLabCut points from the lab's own model (Sturman's files have 13 points: nose, head centre, neck, ears, body centre, body left/right, hips, tail base, tail centre, tail tip; the newer sets' points NV) | **Pseudo-labels permitted by CC BY**: the lab's model, trained on its own hand labels, released its predictions openly |
| Rat7M, PAIR-R24M | CC BY 4.0 | motion capture, rats with markers, oblique views | Rats later |
| Bolaños 2021 synthetic mouse | data: no licence; code CC0 | rendered mice | Ask the authors |
| keypoint-MoSeq example (Zenodo 15171335) | CC BY 4.0 | tracked keypoints, no video | Discovery comparison |

## 3. DeepLabCut 3, SLEAP / sleap-nn, Lightning Pose

| | DeepLabCut 3.x (LGPL-3) | SLEAP 1.5 / sleap-nn (SLEAP Clear BSD; sleap-nn GPL-3) | Lightning Pose (MIT) | Vole now |
|---|---|---|---|---|
| Single animal | top-down and bottom-up, many backbones | single instance, UNet / ConvNeXt / SwinT | heatmaps, ResNet-50 / ViT-small | top-down crops from the fast tracker, CSPNeXt + FPN (~4.5 M weights) |
| Several animals | bottom-up (part affinity, DEKR), top-down with detector, conditional top-down (BUCTD), identity heads | top-down, bottom-up, identity ("multi-class") models, flow-shift tracking (NV) | none | crops per animal from Vole's own multi-animal tracker; learned identity; **no pose model for touching animals** |
| Foundation model | SuperAnimal TopViewMouse, Quadruped | pretrained encoders only (DINOv2/v3, ConvNeXtV2: listed, NV) | pretrained backbones | general model from 3 labs, 5 points, trained from scratch |
| Uses unlabelled video | video adaptation | no (NV) | **temporal-difference and pose-PCA losses**, context frames, Ensemble Kalman Smoother | no |
| Uncertainty | likelihood, outlier-frame extraction | score | ensemble variance, PCA loss as error flag | heatmap peak, model's held-out error, frames to check |
| 3D / several cameras | DLC 3D, Anipose (BSD-2) on top | not read | multi-view transformer, multi-view PCA, nonlinear EKS | none |
| Real time | DeepLabCut-Live (AGPL) | ONNX / TensorRT export | no | 194 crops/s on CPU (milestone 0), 1,439/s on the RTX 4060 |
| Install | CUDA on Windows the top complaint | CUDA version matching | Linux and NVIDIA only | one installer, CPU default |

**Effect sizes found** (Lightning Pose, Nature Methods 2024, manuscript text):
- Pose-PCA loss tracks real error on 253 out-of-distribution labelled frames: Pearson r = 0.91 (network confidence
  -0.54). Of the 100 frames with the highest PCA loss, 85-100 were true errors.
- 99% of pose variance in 14 of 28 dimensions (mirror mouse), 8 of 28 (CRIM13).
- The PCA losses gave most of the improvement; the temporal network added little on the mirror mouse and costs
  2-5x training time. Semi-supervised training 2-4x slower.
- Ensemble Kalman Smoother over 5 networks beat median filter, ARIMA, ensemble mean and median; helped with 2.
  On IBL pupil, neural decoding R² 0.27 (DLC), 0.33 (LP), 0.35 (LP + EKS).
- BUCTD (ICCV 2023): large gains on crowded humans (CrowdPose +8.6 AP); not a win on Fish-100 (plain top-down HRNet
  89.1 against 88.7). Animal numbers second hand.
- **Not confirmed:** a DeepLabCut documentation table putting `rtmpose_m` (94.8 mAP) above `top_down_resnet_50`
  (93.5) on the open field was reported by one agent; neither the architectures page nor the benchmark site shows it
  (checked). The benchmark site lists TriMouse mAP 0.943-0.959 for DLCRNet, EfficientNet-B7 and ResNet-50.

**Head-to-head evidence:** none independent. The SLEAP paper's comparison (0.927 against 0.928 mAP) used a
DeepLabCut-style network, not DeepLabCut; Lightning Pose's preprints favour Lightning Pose; third-party papers favour
their own method. A same-split, held-out-lab benchmark of DeepLabCut, SLEAP, Lightning Pose, SuperAnimal and Vole
does not exist.

## 4. keypoint-MoSeq (Weinreb et al., Nature Methods 2024; preprint PMC10055085; docs)

Read as a reimplementation spec (paper and documentation only; the code is Harvard non-commercial and is not read):
- **Model**: switching linear dynamical system. Discrete syllable z_t; continuous latent pose x_t (whitened PCA of
  egocentrically aligned keypoints, components to 90% variance: 4 for an overhead 2D camera) follows an order-3
  autoregression whose parameters depend on z_t (matrix-normal inverse-Wishart prior). Keypoints y = C x + d,
  rotated by a latent heading h and moved by a latent centroid v.
- **Noise model**: per-keypoint variance times a per-frame, per-keypoint scale with a prior mean
  1 + 100 / (1 + exp(20 (confidence - 0.4))): low-confidence points count about 100 times less. This is what stops
  tracking jitter being read as syllable changes.
- **Prior**: sticky HDP, weak limit 100 states, gamma 1000, alpha 100; stickiness kappa chosen so the median syllable
  lasts about 400 ms (scan 1e3-1e7).
- **Fitting**: Gibbs sampling, AR-HMM first (~50 iterations, larger kappa), then the full model (~500). JAX.
- **Selection**: 20 seeds; expected marginal likelihood (EML) ranks them; syllables under 0.5% frequency dropped.
- **Outputs**: syllables per frame, latent pose, centroid, heading; frequency and duration; median trajectory per
  syllable; grid movies; similarity dendrogram and merging; group statistics (Kruskal-Wallis with corrections, NV).
- **Validation** (preprint): 27 ± 2 syllables (2D), 33 (3D), 52 (depth MoSeq); median 400 ms against 33-100 ms for
  B-SOiD, VAME, MotionMapper; jerk and angular velocity from head accelerometers change sharply at its boundaries;
  dopamine change around syllable onset about 3x that of other methods; rear height decoded R = 0.74 (B-SOiD 0.73).
- **Depth MoSeq** models the depth image: sees rearing height and body volume, finds about twice as many syllables;
  Wiltschko 2020 separated drugs and doses in 673 mice (accuracies NV). Needs a depth camera.

## 5. Beyond keypoint-MoSeq

- **Mlost et al. 2025 (Patterns)**: one lab, 56 mice, 11 points; B-SOiD and keypoint-MoSeq tied on agreement with
  manual labels, VAME lowest; keypoint-MoSeq most robust. 3 labelled mice. No cross-lab test.
- **MABe 2025 Kaggle challenge**: about 8,800 videos from 21 labs, each with its own tracker and keypoints, 37 social
  actions, sparse labels. Winning recipes: one model across labs on 11 shared keypoints, 30 Hz resampling, long
  windows, a loss that ignores unlabelled classes, lab embeddings, self-supervised masked-keypoint pretraining,
  per-lab fine-tuning (+0.02), ensembles; boosted trees weak alone. Data licence NV (organisers said data will be
  released).
- **Behaviour foundation models**: hBehaveMAE (ECCV 2024, hierarchical masked autoencoder; Apache-2.0 per the
  earlier survey, recheck); MICE (arXiv 2611.11644, NeurIPS 2026: one checkpoint for 1-4 mice and 7-27 keypoints,
  pretrained on six mouse-pose corpora, compared with keypoint-MoSeq on segmentation; code and weight licence not
  stated); LISBET (non-commercial).
- **JABS**: one agent read a snippet saying components including ML models are "free for non-commercial use",
  against the MIT recorded in session 19. Re-read the repository before borrowing.
- **CalMS21 licence**: one agent reported CC BY-NC-SA without reading it; the session-19 check found CC BY 4.0.
  Re-read before shipping anything trained on it.
- **Nobody has shown syllables reproduce across labs** (searched; none found).
