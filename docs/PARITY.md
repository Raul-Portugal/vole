# Plan: pose and deep phenotyping at the level of DeepLabCut, SLEAP and keypoint-MoSeq

Status: **approved by the owner 2026-11-25 (session 24), with the decisions in section 8. Before release.** Asked by the owner:
"Vole on the same level or better than DLC/SLEAP in pose tracking and keypoint-MoSeq and similar in deep
phenotyping ... would we be able to get a Vole pose model equivalent to SuperAnimal-TopViewMouse?"
Evidence: `docs/research/pose-and-discovery-parity-survey.md` (this session), with the earlier
`prior-art-pose.md`, `deep-phenotyping-survey.md` and `docs/notes/pose-model-needs-several-labs-labels.md`.
It extends `docs/DESIGN.md` (milestones) and `docs/PHENOTYPING.md` (behaviour); it changes neither's rules.

---

## 1. The short answers

**Can Vole have a model equivalent to SuperAnimal-TopViewMouse?** The *method*, yes; the *data*, not by copying it.
SuperAnimal is an ordinary top-down network trained on 13 labelled datasets from about seven labs, with three
published tricks (each dataset teaches only the points it labelled; fine-tuning keeps the points the user did not
label; the model adapts to each video on its own confident guesses). All three can be rebuilt from the paper. Its
data cannot: of its 13 sources only two are openly licensed, and Vole already trains on both. Its weights and
pooled dataset are non-commercial, and training Vole on its predictions would carry that restriction into Vole.
So an equivalent has to be built from other data. Section 4 shows where that data is. The largest source is the
Bohacek lab's (ETH Zurich) own DeepLabCut model output, released CC BY on over 700 recordings across five tests.
Measured this session (section 9): trained without the DeepLabCut open-field lab, Vole's model averages 14.1 px
there against SuperAnimal's published 4.88 px with the same lab held out. That is about 1.5x on nose and tail
base, and far worse on the ears, whose placement the labs disagree on. Today the gap is real, and it is a data
gap.

**Pose tracking against DeepLabCut and SLEAP.** The network is not the gap. On DeepLabCut's own open-field
labels Vole's model is within 1.1-1.2x of DeepLabCut's published error, at 194 crops per second on a processor.
The gaps are:
1. Pose for animals that touch: Vole has identity, but no pose network made for crowded animals.
2. Use of unlabelled video: Lightning Pose's consistency losses, ensembles and smoothing.
3. A broader general model: 5 points from 3 labs, against 27 points from 7 labs.
4. 3D and several cameras.
5. Real-time use.
6. Proof: no independent head-to-head benchmark of these tools exists. Building one is also how Vole earns the
   word "better".

**Deep phenotyping against keypoint-MoSeq.** Vole's discovery is a sticky HMM over 14 posture and movement
features. keypoint-MoSeq models how the posture *moves* (autoregressive dynamics), separates tracking noise from
movement, and selects among 20 fits. That model is fully described in its paper and can be rebuilt (its code may
not be read). "Better" is reachable where keypoint-MoSeq is weak:
- nobody has shown its syllables reproduce across labs;
- classifiers do not transfer between apparatus (rearing kappa about 0 in Vole's own test);
- group tests with 5-8 animals rarely reach significance.

The plan attacks these with a shared pretrained representation of movement (the 2025 MABe challenge's winning
recipe) and with tests that check every claim.

## 2. Where Vole stands (measured unless marked)

| | Vole now | DeepLabCut 3 / SLEAP / Lightning Pose | keypoint-MoSeq |
|---|---|---|---|
| Single-animal accuracy | 3.39 px on DLC open field, held-out mice (DLC published 3.09 px) | reference | n/a |
| General model | 5 points (nose, ears, body centre, tail base), 3 labs; nose median 2.2-2.7% of body length on 4 unseen set-ups against other programs' points | SuperAnimal: 27 points, 7 labs; 4.88 px zero-shot on DLC open field (published) | n/a |
| Speed | 194 crops/s CPU, 1,439/s RTX 4060 | DLC: hours per video on CPU (user reports) | GPU recommended |
| Several animals | 2-4 tracked, names kept, contacts listed; points per crop | bottom-up, top-down, conditional top-down, identity heads | n/a |
| Unlabelled video used | no | LP: consistency losses, ensembles, smoother; DLC: video adaptation | n/a |
| Discovery | sticky Gaussian HMM, 14 features, 5 fits, permutation group tests | n/a | SLDS on aligned keypoints, noise model, 20 fits ranked by likelihood |
| Supervised behaviour | boosted trees, nested held-out kappa, people's range for supported rearing and head dips | n/a | n/a |
| In one installer, no terminal | yes | no | no |

**Measured this session (2026-11-25), section 9:** a lab left out of training, the DLC open field: Vole 14.1 px
mean, SuperAnimal 4.88 px (published).

## 3. What "the same level or better" will mean: bars set before building

Each bar compares like with like on data the model never saw. The reference is a person's labels where they
exist; another program only where they do not, and then it is said.

**Pose (P-bars)**
1. *Zero-shot, general model*: on at least four set-ups neither Vole nor SuperAnimal trained on (candidates:
   Labouesse; `movement` plus maze; BehaviorDEPOT; TriMouse, if left out of training; ADPT home cage; DAMM),
   Vole's nose, ear and tail-base errors at most SuperAnimal's on each. SuperAnimal is run in an academic
   evaluation environment, never shipped.
2. *Few labels*: after fine-tuning on 10, 25, 50, 100 and 200 frames of a held-out set-up, Vole's error at most
   that of DeepLabCut 3 (its best of RTMPose-m and HRNet-w32, from SuperAnimal), SLEAP and Lightning Pose with
   the same frames and held-out recordings. Report the curves, not one point.
3. *Several animals*: on TriMouse and UDMT, keypoint mAP at least DeepLabCut's best published TriMouse figure
   (0.959 on its leaderboard) and no more identity errors than SLEAP's tracker on the same video.
4. *Speed*: at least 30 frames/s per animal on the reference laptop's processor with the general model; it is
   194 now. A larger model for accuracy is allowed only as a GPU option, with a fast student for the CPU.
5. *Trust*: the frames Vole lists as doubtful contain most of its large errors. Lightning Pose's figure is
   85-100 true errors in the 100 frames it flags most.

**Phenotyping (D-bars)**
1. *Against people*: on Sturman's three raters, discovered patterns at least as aligned with people as
   keypoint-MoSeq run on the same points (normalised mutual information, adjusted Rand), keypoint-MoSeq run
   by us for evaluation.
2. *Stability*: agreement between fits at least keypoint-MoSeq's on the same data.
3. *Boundaries*: syllable changes fall where the movement changes. keypoint-MoSeq's test uses jerk and turning
   from the points, since we have no accelerometers.
4. *Known effect, no false alarms*: on the diazepam open field, the drug effect found at least as strongly, and
   random splits of saline mice flagged at the test's nominal rate. A second drug set (yohimbine, Zenodo
   8188683) is the replication.
5. *Transfer*: a classifier trained on one apparatus (Sturman open field) reaches kappa within 0.1 of people on
   the other (plus maze) after at most 20 labelled bouts there. Today it is about 0 with no labels.

## 4. Data: how a SuperAnimal-class model can be built under an open licence

Each source needs the right to train a shipped model on it. Every source below is CC BY 4.0 unless marked.

| Source | What it gives | Status |
|---|---|---|
| DLC open field, Labouesse 2022, Chan lab | hand labels, 3 labs | in use |
| **Bohacek lab DeepLabCut outputs** (Zenodo 11235915, 8188683, 8186065, 11235068, 22705644; Sturman 3608658) | the lab's own model's points on **700+ recordings**: open field, plus maze, light/dark box, three-chamber and others; 13 points in Sturman's files | **pseudo-labels**: frames chosen where their model is sure and agrees with Vole's outline; the same lab and tests that SuperAnimal's Bohacek component came from |
| TriMouse (Zenodo 5851157) | 161 hand-labelled frames, 3 mice, 12 points | Zenodo says CC BY 4.0; ask the authors to confirm |
| ADPT home-cage social mice (Zenodo 14218678) | labelled frames, 574 MB; contents unknown | download and look |
| Parenting (Zenodo 5851109) | 542 frames, adults and pups | licence conflict; ask |
| SLEAP `mice_hc` | 1,474 frames of white mice in pairs | no licence; ask (white mice are Vole's gap) |
| Bohacek lab's hand labels, Kiehn lab, Golden lab WhiteMice, Bolaños synthetic mouse | hand labels / rendered mice | not public or no licence; ask |
| Vole's own labels on CC BY videos | a person labels where the model is least sure | the owner gives no scoring; an AI labeller with a person's spot check is the fallback the project has used before |
| Unlabelled CC BY video (all the above, UDMT, DAMM, OpenBehavior) | millions of frames | for self-supervised pretraining and consistency losses: no labels needed |

**Points.** A Vole skeleton of the points every lab means the same way, with SuperAnimal's names where they match
(for interchange):
- head: nose, the two ears, head centre, neck;
- body: body centre, left and right sides, left and right hips;
- tail: tail base, tail middle, tail tip.

That is the Bohacek 13-point skeleton less two duplicates. A dataset teaches only the points whose meaning
matches (SuperAnimal's masking, Vole's rule since session 15). Ears are checked per lab: labs disagree by up to a
quarter of the body length.

## 5. The pose work, in order

- **P0 Benchmark first** (evaluation tools only, nothing shipped). Separate environments for DeepLabCut 3,
  SLEAP and Lightning Pose (and keypoint-MoSeq for D1), run on the RTX 4060. Fixed splits by recording and by
  lab, stored in `eval/results/parity/`. It scores Vole, SuperAnimal zero-shot and fine-tuned, DLC from
  ImageNet, SLEAP and Lightning Pose with the same frames. Outputs: a table per set-up and the few-label curves.
  This is the independent benchmark that does not exist; it also tells us which of P1-P6 matters.
- **P1 The data corpus**:
  - Download (owner's yes per set) and choose frames from the Bohacek outputs: frames where their model is sure,
    the points agree with Vole's outline and nose, and the picture differs from frames already chosen.
  - Add TriMouse and ADPT once their licences are clear.
  - Hold out whole labs.
  - Record every source's licence and credit in the model card.
- **P2 Training the general model**:
  - per-point masking across datasets;
  - a larger CSPNeXt (the "m" width) trained on the GPU, distilled into today's small network for the
    processor;
  - full-circle rotation, scale, blur and lighting augmentation;
  - 13 points.
  - Bar: P-bar 1.
- **P3 Self-supervised pretraining of the backbone** on the unlabelled CC BY video. Today Vole trains from scratch
  because no ImageNet weights have a clear licence. A backbone taught on mouse video by Vole itself has a clean
  licence and is the usual source of few-label gains. Bar: the few-label curve (P-bar 2) improves at 10-50 frames.
- **P4 Using the user's unlabelled video** (Lightning Pose's ideas, MIT, may borrow with credit):
  - a pose-PCA consistency loss and a temporal-difference loss when fine-tuning;
  - SuperAnimal's memory replay (unlabelled points filled from the general model);
  - "adapt to this video" (confident guesses as pseudo-labels), a button on the Run step;
  - two to five small models with their spread as each point's uncertainty, and a Kalman smoother over them.
  - The PCA loss and the spread feed the to-do list of doubtful frames (P-bar 5).
- **P5 Pose for animals that touch**: crops per animal from the multi-animal tracker already exist. Add
  conditional top-down: the network also receives the other animal's outline and points, so it does not jump to
  the neighbour (BUCTD's idea, from the paper). Evaluate on TriMouse, UDMT, DAMM and CalMS21 (CalMS21 for
  evaluation only: its points are MARS output). Identity stays Vole's (`vole.identity`). Bar: P-bar 3.
- **P6 The learned whole-frame finder** (DESIGN 6.3, still open): a small detector trained from the same corpus,
  so pose works where the fast tracker fails (the diazepam rig's 0% found). Bar: animal found on the rigs where
  the fast tracker fails, without a person's settings.
- **P7 Optional, owner's choice**:
  - 3D from two or more cameras: calibration board and triangulation; Anipose is BSD-2 and may be borrowed from.
  - Rats: Rat7M and PAIR-R24M are CC BY.
  - A live mode for closed-loop experiments.

## 6. The phenotyping work, in order

- **D1 keypoint-MoSeq beside Vole on the same points**: Sturman (20 open-field videos, three raters), diazepam,
  yohimbine, keypoint-MoSeq's own CC BY example points. Evaluation only, never shipped; the numbers decide D2's
  bar.
- **D2 Vole's switching model**, reimplemented from the paper:
  - aligned keypoints, PCA, autoregressive dynamics per pattern, a noise model weighted by each point's confidence
    (Vole's uncertainty from P4 plugs in here), sticky transitions;
  - fitted by EM or sampling in NumPy or PyTorch (no JAX);
  - 20 fits ranked by held-out likelihood;
  - outputs: median trajectory per pattern, example clips (exist), similarity tree and merging.
  - It replaces the Gaussian HMM only if it passes D-bars 1-4 better.
  - The 13-point model of P2 matters here: keypoint-MoSeq used 7-21 points.
- **D3 A pretrained movement representation**, trained on the open corpus's tracks (thousands of hours once P1
  runs). Recipe: masked-keypoint pretraining on shared points at a fixed rate; BehaveMAE (Apache-2.0) may be
  depended on after its licence is re-read. Its embeddings feed both the classifiers (aim: D-bar 5, transfer
  across apparatus with few labels) and discovery. This is where Vole can be better than keypoint-MoSeq rather
  than equal: cross-lab structure learned once, used by every lab.
- **D4 Supervised depth**:
  - labelling by bouts where the classifier is least sure (A-SOiD's idea);
  - per-lab fine-tuning of a shared classifier;
  - for grooming, a small network on the picture inside the outline. Grooming plateaued at kappa 0.58-0.60 with
    outline and points; the tools that see it use paws or pixels.
- **D5 Movement measures from 13 points**: gait (stride, step width, from the paws' proxies; hips and tail),
  spine curvature, posture indices. JABS's gait work is the reference; re-read its licence first.

## 7. Order, cost and what may go wrong

| Step | Needs | Rough cost (laptop, RTX 4060) |
|---|---|---|
| P0 | other tools' environments; academic-use licences | 2-3 sessions |
| P1 | downloads, tens of GB (109 GB free); frames kept, videos deleted after sampling | 1-2 sessions |
| P2 + P3 | GPU hours: pretraining ~1-2 days of GPU time in the background | 2-3 sessions |
| P4 | — | 2 sessions |
| D1 | keypoint-MoSeq environment (JAX on Windows may need WSL) | 1-2 sessions |
| D2 | — | 2-3 sessions |
| P5, P6 | TriMouse/ADPT licences | 3-4 sessions |
| D3, D4, D5 | P1-P2 tracks on the corpus | 4-6 sessions |

Proposed order: **P0 → P1 → P2/P3 → P4 → D1 → D2 → P5 → P6 → D3 → D4 → D5**, P7 if wanted. Milestone 7 (release)
can ship first with what exists; this work then arrives as updates. The other order (this before release) is the
owner's choice.

**Risks.**
- Pseudo-labels from one lab's model teach that model's habits: ear placement, tail swaps. Mitigation: hold that
  lab out in tests, check against people's labels from other labs, and keep only frames where two independent
  sources agree.
- Self-supervised pretraining may not beat training from scratch on 256 px grey crops. P0's curves will show it;
  then P3 stops.
- keypoint-MoSeq may need WSL on Windows for D1's comparison.
- "Better than SuperAnimal" may not be reached with open data. The plan reports the measured gap either way,
  and the few-label path (where Vole is already close to DeepLabCut) remains the default workflow.

## 8. Decisions for the owner

**Answered 2026-11-25:** plan approved, before release (milestone 7); the GPU may be used for all of it; downloads
and the test installs are approved; 3D, rats and a live mode are **out of scope** (P7 dropped); **no letters to
authors** (assume a source is usable unless it definitely is not); Vole is for internal use and will never be
commercialised, so non-commercial data and weights may be used where reasonable.

**What that changes:**
- **TopViewMouse-5K itself** (SuperAnimal's 13 datasets, 27 points) and the **MARS** and **CRIM13** labels join the
  training data.
- **SuperAnimal may be used as a teacher** for pseudo-labels on unlabelled video.
- **TriMouse, Parenting, ADPT and SLEAP's `mice_hc`** are used as found.
- A model trained on any of these carries "non-commercial use" in its card.
- Code rules are unchanged: nothing GPL or non-commercial is copied into Vole's source.
- No WSL on this machine (installing it needs administrator rights and a restart), so Lightning Pose (Linux
  only) is left out of P0 unless WSL is added. keypoint-MoSeq runs on the processor on Windows.

The questions as first asked:

1. Approve the plan and its order, or say what to change; and whether it comes before or after milestone 7.
2. Downloads: the Bohacek sets (several, up to tens of GB each), TriMouse, ADPT. Yes for all, or one by one?
3. Evaluation environments for DeepLabCut (with SuperAnimal), SLEAP, Lightning Pose and keypoint-MoSeq:
   - used only for benchmarking, never shipped;
   - SuperAnimal and keypoint-MoSeq allow academic, non-commercial use.
   - Confirm this use is covered by your university setting.
4. Letters to authors (I draft, you send): TriMouse and Parenting (Mathis labs), SLEAP `mice_hc` (Talmo Pereira),
   the Bohacek lab (hand labels), Bolaños et al. (synthetic mice). A yes from them widens the data.
5. In scope or not: 3D with several cameras, rats, a live mode (P7).
6. Later, not now: whether Vole should invite users to share labelled frames under CC BY (a shared label pool).
   This is how a model outgrows SuperAnimal over time. It needs hosting and a consent screen.

## 9. First measurement (session 24): how far Vole's general model is from SuperAnimal today

**Question:** on a lab neither model trained on, how close is Vole's model?

**Set-up.** SuperAnimal's paper held the DeepLabCut open-field set out of training and reports 95.2 mAP and a
mean error of **4.88 px** there (HRNet-w32, zero-shot). The shipped Vole model trained on that set, so its 3.6 px
there is not comparable. Vole's network was trained the shipped way (4,000 steps, RTX 4060) on the Labouesse and
Chan labs only (`eval/tools/pose_general.py --labs lab,chan`). It was then scored on all 1,065 hand-labelled
frames of the open-field set (`eval/tools/pose_on_labels.py`; crops centred on the labelled nose-tail midpoint,
which slightly favours Vole; a point counts where the model was sure, 98% of points).

**Result (measured)**, mean error in pixels (the mouse is about 260 px long):

| Point | Vole, open-field lab left out | SuperAnimal, open-field lab left out (published) |
|---|---|---|
| all four points | **14.1** (median 9.2) | **4.88** |
| nose | 8.8 (median 4.6; 2.9% of length) | not reported by point |
| tail base | 6.1 (median 3.6) | |
| ears | 19.7-22.1 (median 16-18) | |

`eval/results/parity/dlc_openfield_zero_shot_without_dlc.json`; card
`eval/results/pose/general_2lab_without_dlc_4000steps_card.json`.

**Meaning:**
- On the points every lab places the same way (nose, tail base), Vole is about 1.5x SuperAnimal's overall error.
- On the ears it is 4x. Most of that is the labs' ear conventions (the two training labs put the ears 0.25-0.33
  of the length behind the nose, this lab 0.08), not the network.
- With two labs' labels Vole is far from SuperAnimal's thirteen datasets. The gap is data, as section 1 says, and
  P1-P3 are aimed at it.
- The same network trained *with* this lab's frames scores 3.6 px on its held-out mice. A user who labels some
  frames is already in DeepLabCut's range; the zero-shot case is what this plan must close.

## 10. Progress (session 24, 2026-11-25)

**Built** (evaluation tools in `eval/tools/parity/`, product code in `vole.pose` and `vole.behaviour`):
- Evaluation installs, never shipped (`eval/envs/`, gitignored): DeepLabCut 3.0.2 with SuperAnimal-TopViewMouse
  (HRNet-w32, ResNet-50; no RTMPose for this model), sleap-nn 0.3.5, keypoint-MoSeq 0.8.7 (processor only: no GPU
  JAX on Windows). Runners write one shared prediction format; `score.py` scores any of them on a test set.
- Test sets in SuperAnimal's 27 point names (`testsets.py`, `corpus.py`): Labouesse (1,792 pictures), Parenting
  adult (377), DLC open field (1,066), TriMouse (112 pictures, 336 mice), Chan (1,625). Point mappings were checked
  against TopViewMouse-5K's own conversion of the same pictures. That corrected TriMouse's spine and Chan's sides:
  they are hips.
- Data: TopViewMouse-5K (5,460 pictures, 13 sources; Kiehn Lab Openfield's 787 annotations are empty in the
  published file), MARS top view (15,000 pictures, two mice each, CC BY-NC), TriMouse, Parenting. ADPT was
  downloaded and **left out**: its cameras look into a home cage at an angle, not from above.
- **Pseudo-labels** (`pseudo.py`): the Bohacek lab's own DeepLabCut points, kept only where every body point has
  likelihood ≥ 0.95 and the body length is within 25% of the recording's median. Frames are chosen far apart in
  posture and at least 2 s apart in time.
  - 3,552 frames from 296 recordings (light/dark box, fear-conditioning box, marble burying).
  - 4,224 frames from 352 open-field recordings; 59 recordings have no video in the archive.
  - Checked by eye on a sheet: points on the mice, frame numbering right.
- Training (`vole.pose.train`):
  - each animal's own length;
  - crop centred midway between nose and tail base;
  - pictures compressed in memory;
  - crops cut on threads;
  - wider or deeper networks;
  - warm-up;
  - **start from a trained model by point name** (SuperAnimal's keypoint matching; a `.pt` is now saved beside
    each model).
  - Label import keeps every animal of a multi-animal DeepLabCut file. The GPU runner reads the network's size
    from the card.
- **Movement syllables** (`vole.behaviour.syllables`, D2): keypoint-MoSeq's model reimplemented from the paper in
  two stages: a Kalman smoother with keypoint-MoSeq's confidence noise prior, on whitened pose dimensions, then a
  sticky autoregressive HMM by EM, with stickiness tuned to a 0.4 s median. On drawn mice with three known regimes
  and 2% wild low-confidence points: agreement with the truth 0.67-0.80 (adjusted Rand), fits agree 0.77-0.91.

**Measured: zero-shot, model A** (Vole's network, CSPNeXt-s, 4.5 M weights, trained on TopViewMouse-5K without
the DLC open field and TriMouse, 3,390 mice, 30,000 steps; `eval/results/parity/zero_shot.json`). The crops for
Vole, and SuperAnimal's "same boxes", are placed from the labels; "own detector" is how users run SuperAnimal.
Mean error in pixels:

| Set (who saw it) | Points | Vole A | SuperAnimal, same boxes | SuperAnimal, own detector |
|---|---|---|---|---|
| Labouesse (neither) | nose / ears / tail base | **3.1 / 3.8 / 3.1** | 4.2 / 4.6 / 3.8 | 5.6 / 5.9 / 5.5 |
| | centre / sides / tail end | 8.0 / 9.7 / 45 | 7.2 / 9.8 / 48 | 8.5 / 11.2 / **11** |
| Parenting adult (neither) | nose / ears / tail base | **8.1** / 9.5 / **9.0** | 9.9 / 10.4 / 10.2 | 9.5 / 9.4 / 12.8 |
| DLC open field (Vole: no; SuperAnimal's released weights: yes; its paper, held out: 4.88 overall) | nose / tail base / ears | 5.1 / 4.5 / 13.0 | 4.8 / 5.1 / 4.8 | 3.3 / 3.6 / 3.4 |
| TriMouse (as above; paper: 9.01) | nose / ears / tail base | 9.2 / 6.2 / 6.1 | 3.2 / 3.6 / 3.8 | 4.7 / 4.6 / 4.1 |

Meaning:
- On the two labs neither model saw, a network about a sixth of HRNet-w32's size, trained on two fewer sources,
  matches or beats SuperAnimal on the head and tail base.
- The tail end is lost whenever the crop is placed from the labels: it is two body lengths wide. SuperAnimal's own
  detector boxes include the tail.
- Spine points on TriMouse and Parenting are about 20-25 px off for both models on Parenting: the sources'
  conventions, not the network.
- The DLC open field's ears are the known convention gap (that lab puts them at 0.08 of the length behind the
  nose).

**Measured: zero-shot, model B** (model A's sources plus 7,776 pseudo-labelled frames from the Bohacek lab's
DeepLabCut outputs and 3,000 MARS pictures; 17,166 mice, 40,000 steps). Mean error in pixels, A → B:

| Set | nose | ears | tail base |
|---|---|---|---|
| Labouesse | 3.1 → 3.3 | 3.8 → 4.0 | 3.1 → 3.0 |
| Parenting adult | 8.1 → 7.3 | 9.5 → 10.0 | 9.0 → 9.8 |
| DLC open field | 5.1 → 4.7 | 13.0 → 14.1 | 4.5 → 4.1 |
| TriMouse | 9.2 → **6.9** | 6.2 → **3.9** | 6.1 → **3.8** |

Meaning: more mice from more labs helps most where the test lab looks least like the training labs (TriMouse,
now level with SuperAnimal on ears and tail base though SuperAnimal was trained on it); elsewhere it is level.
The pseudo-labels did not hurt. B is the starting point for the few-label benchmark.

**Measured: syllables on Sturman's open field (D1; D-bars 1-2)** (the Bohacek lab's 11 body points, 20 videos,
moments 10 per second inside the raters' span, 119,495 moments; `eval/results/parity/kpms_sturman*.json`,
`vole_syllables_sturman.json`). Agreement with the raters' majority (supported rearing, unsupported rearing,
grooming, none); keypoint-MoSeq 0.8.7 run by us at three stickiness settings (AR-HMM stage kappa 2.3e6 except the
first, 3 fits each, 100 full-model iterations, 2.3-3.2 h each on the processor):

| | Median syllable | Syllables used | NMI | AMI (chance-adjusted) | Fits agree (ARI) |
|---|---|---|---|---|---|
| keypoint-MoSeq, full-model kappa 2.3e6 | 2.76 s | 41-62 | 0.026-0.032 | 0.024-0.029 | 0.43 |
| keypoint-MoSeq, kappa 2.3e4 | 0.84 s | 47-68 | 0.023-0.039 | 0.020-0.033 | 0.37 |
| keypoint-MoSeq, kappa 2.3e3 | 0.52 s | 44-67 | 0.030-0.035 | 0.025-0.032 | 0.20 |
| **Vole syllables**, 5 fits (1.0 h) | 0.44 s | 31 | **0.061** | **0.049** | **0.42** |
| Vole's present discovery (windows, 20 patterns) | — | 20 | 0.137 | — | 0.51 |

Meaning:
- D-bar 1 (against people) and D-bar 2 (stability) are met: Vole's syllables line up with the raters about
  1.5-2 times as well as keypoint-MoSeq's at any stickiness, and agree between fits as well as or better.
  keypoint-MoSeq's fits agree less the shorter its syllables are.
- Neither tool's syllables line up with named behaviours as well as Vole's present window patterns: syllables
  are sub-second movements, the raters label behaviours lasting seconds. Syllables are a description of movement,
  not a replacement for the patterns; both can be offered.
- D-bar 4 (diazepam, no false alarms) is still to measure before syllables enter the application.

**Measured: D-bar 3, boundaries** (`eval/tools/parity/syllable_boundaries.py`,
`eval/results/parity/syllable_boundaries.json`). With points only, a movement-change score per frame (change of
the body-aligned pose's velocity plus change of turning speed, each z-scored) is averaged around syllable changes;
reported is its peak within 0.12 s minus its level 0.5-1 s away (z units), and the same for changes shuffled in
time (lengths kept), which gives about 0.

| | Median syllable | Peak at changes | Shuffled | Changes within 0.12 s of a movement peak (shuffled) |
|---|---|---|---|---|
| keypoint-MoSeq, kappa 2.3e3 | 0.52 s | **0.26** | 0.01 | **0.42** (0.30) |
| keypoint-MoSeq, kappa 2.3e4 / 2.3e6 | 0.84 / 2.76 s | 0.31 / 0.62 | 0.05 / 0.03 | 0.44 / 0.49 (0.31 / 0.30) |
| Vole syllables, 50 states | 0.44 s | 0.15 | 0.00 | 0.37 (0.30) |
| Vole syllables, less smoothing (pose noise x10), 2 fits | 0.44 s | 0.15 | 0.01 | 0.37 (0.30) |
| Vole syllables, 20 states, 2 fits | 0.40 s | 0.24 | 0.02 | 0.37 (0.30) |
| Vole syllables, 50 states, merged by BIC after fitting, 2 fits | 0.40 s | 0.14 | 0.02 | 0.36 (0.30) |

Meaning: both tools' changes fall where the movement changes, far above chance; keypoint-MoSeq's more sharply.
- Not the smoothing (pose noise x10: no change).
- Not duplicates in the likelihood's sense: merging by BIC merged almost nothing; with 300,000 moments any two
  syllables differ by more than BIC charges.
- Granularity: keypoint-MoSeq puts its use in 13-16 syllables above 0.5% of moments, Vole in 31. With 20 states
  Vole has 16 and its peak nearly matches (0.24 against 0.26), agreement with the raters held (AMI 0.047).

D-bar 3 is not met yet. Next: a prior that concentrates use in fewer syllables, as keypoint-MoSeq's hierarchical
Dirichlet process does (rather than picking 20 states on the test data), checked on the diazepam set, not Sturman.

**Measured: few labels, a new lab** (P1's benchmark; `eval/tools/parity/bench_few_labels.py`,
`eval/results/parity/few_labels_labouesse.json`). Labouesse's open-field recordings: every fifth recording is the
test (2,467 labelled points from recordings no method saw); N labelled frames from the others train each method.
Each tool run with its documented defaults on the same frames. Median error over all points in pixels (share of
points within 10 px):

| Frames | Vole from model B | Vole from scratch | SuperAnimal fine-tuned | DeepLabCut, ImageNet start | SLEAP |
|---|---|---|---|---|---|
| 10 | **3.16** (0.79) | 3.30 (0.77) | 3.47 (0.76) | 4.84 (0.62) | 14.1 (0.34; 7 missed) |
| 25 | **3.22** (0.80) | 3.36 (0.79) | 3.37 (0.78) | 4.05 (0.68) | 16.3 (0.28) |
| 50 | **2.97** (0.81) | 2.99 (0.80) | 3.18 (0.80) | 3.40 (0.75) | 4.55 (0.64) |
| 100 | 2.85 (**0.83**) | **2.82** (0.82) | 3.04 (0.82) | 3.12 (0.77) | 7.80 (0.47) |
| 200 | 2.91 (0.83) | **2.70** (0.83) | 2.82 (0.83) | 3.01 (0.80) | 4.54 (0.66) |
| Training time | about 3 min | about 3 min | 13-19 min | 12-18 min | 2.5-3 h |

Meaning:
- P-bar 2 (few labels) is met on this lab against DeepLabCut (SuperAnimal fine-tuned is its best start here)
  and SLEAP at every size, with one exception: at 200 frames Vole from model B is 0.09 px behind SuperAnimal
  fine-tuned on the median (Vole from scratch is ahead, and model B's mean error is lower). Lightning Pose is not
  run yet. From model B, Vole with 10 frames is as good as SuperAnimal fine-tuned with 25 and better than
  DeepLabCut from ImageNet with 50, and it trains about five times faster on the same card. From 100 frames on
  the start matters little: all but SLEAP are within 0.3 px. One lab, one split: a second held-out lab is due.
- The nose is where the start helps most: 3.1 px with 10 frames from model B against 4.2 from scratch.
- The tail end is lost by all (40-100 px): Vole's crop is two body lengths wide (the wide-crop model is being
  trained); SuperAnimal's and DeepLabCut's boxes or full frames include it but they place it badly with few labels.
- SLEAP with its default single-animal settings on full frames, on Windows, did poorly and slowly here; this is
  our installation of it, not its best, and is reported as such.

**Measured: a wider crop for the tail end** (model B's data and steps, crop three body lengths wide instead of
two; same 256 pixels, so the mouse is drawn at two thirds the size; `zero_shot.json`, `b3_tvm_pseudo_mars_s`).
Mean error in pixels, B → wide crop (SuperAnimal with its own detector):

| Set | nose | ears | tail base | tail end |
|---|---|---|---|---|
| Labouesse | 3.3 → 3.5 | 4.0 → 4.1 | 3.0 → 3.1 | 44 → **15** (11) |
| Parenting adult | 7.3 → 7.6 | 10.0 → 11.0 | 9.8 → 10.1 | 71 → 64 (97) |
| DLC open field | 4.7 → 5.2 | 14.1 → 16.3 | 4.1 → 5.0 | — |
| TriMouse | 6.9 → 10.8 | 3.9 → 6.3 | 3.8 → 5.3 | 72 → 27 (4.6) |

Meaning: the tail end comes back once it is inside the crop, but the head loses detail. Next, the same three
lengths at 384 pixels (128 pixels per body length, as now; about 2.3 times the work per animal, still well above
the speed bar). The crop size is now per model (`crop.size` on the card).

**Measured: D-bar 4, diazepam** (`eval/tools/parity/syllables_diazepam.py`, `eval/results/parity/syllables_diazepam.json`).
The Bohacek lab's diazepam open field, 32 mice (8 each after saline, 1, 2 and 3 mg/kg), first 10 minutes; the
same 11 body points for both tools, from Vole's general model B (no person's points exist for these videos).
Groups compared animal by animal as Vole's discovery does (share of time per syllable and transitions,
permutation tests, 2,000 permutations so the smallest p is 0.0005); false alarms counted on 40 random 4-against-4
splits of the saline mice (at p < 0.05 about 2 of 40 are expected by chance).

| | Median syllable | Syllables above 0.5% | Saline vs 3 mg: overall p | Syllables different (q < 0.05) | All four doses: p | False alarms (of 40) |
|---|---|---|---|---|---|---|
| keypoint-MoSeq, kappa 2.3e3, fit 1 / 2 / 3 (2.6 h) | 0.30 s | 36 | 0.018 / **0.0005** / **0.0005** | 6 / 5 / 2 | 0.32 / 0.069 / 0.059 | 1 / 0 / 1 |
| Vole syllables, 50 states (1.1 h, fits agree ARI 0.49-0.57) | 0.37 s | 46 | 0.005 | 6 | 0.11 | 0 |
| Vole syllables, 20 states (0.5 h, ARI 0.53-0.63) | 0.40 s | 19 | 0.0085 | 4 | 0.055 | 0 |
| Vole's present window patterns (recorded earlier) | — | 20 | 0.055 | — | 0.20 | 0 |

Meaning:
- Both tools find the drug effect and neither raises false alarms above chance. Syllables find it more clearly
  than Vole's present window patterns (p 0.005 against 0.055).
- keypoint-MoSeq's effect is stronger in two of its three fits and weaker in the third; Vole's is between (Vole
  reports one model, the best of its fits, so only that one was scored). D-bar 4 is met for "no false alarms" and
  for "effect found", not yet for "at least as strongly" as keypoint-MoSeq's better fits.
- 20 states loses little here (p 0.0085, all four doses closer) and nearly met D-bar 3 on Sturman; with a
  default chosen on neither test, 20 states is the candidate for the application. The yohimbine set is the
  planned replication.

**Measured: three lengths at 384 pixels** (`b3x384_tvm_pseudo_mars_s`; 128 pixels per body length as model B).
Mean error in pixels, B → 3 lengths at 256 → 3 lengths at 384:

| Set | nose | ears (left) | tail base | tail end |
|---|---|---|---|---|
| Labouesse | 3.3 / 3.5 / 3.6 | 3.9 / 4.0 / 3.9 | 3.0 / 3.1 / 3.3 | 44 / 15 / 15 |
| Parenting adult | 7.3 / 7.6 / **6.3** | 10.0 / 10.7 / **9.5** | 9.8 / 10.1 / **9.3** | 71 / 64 / 69 |
| DLC open field | 4.7 / 5.2 / **4.5** | 13.9 / 15.9 / 15.2 | 4.1 / 5.0 / 4.8 | — |
| TriMouse | **6.9** / 10.8 / 8.5 | **4.1** / 6.3 / 5.7 | **3.8** / 5.3 / 3.8 | 72 / 27 / 27 |

Meaning and decision:
- At 384 pixels most of the head's detail comes back (better than B on Parenting and on the DLC open field's
  nose, worse on TriMouse) and the tail end stays recovered.
- It costs about 2.3 times the work per animal and, on the 8 GB laptop card at 64 crops per batch, training
  took 29 hours instead of 3 (the card's memory overflowed into shared memory).
- No measure in Vole uses the tail end (keypoint-MoSeq's documentation also advises leaving it out of
  syllables). **The shipped model keeps two lengths at 256 pixels**; the tail end stays a reported gap against
  SuperAnimal. A wide-crop model remains possible per model (`crop.size`, `crop.body_lengths` on the card) for
  anyone who needs the tail end.

**Measured: the larger "m" network** (`bm_tvm_pseudo_mars_m`, CSPNeXt-m, model B's data and 40,000 steps, two
lengths at 256 pixels; 4.0 h on the laptop card). Mean error in pixels, B → m (SuperAnimal, same boxes / own
detector):

| Set | nose | ears | tail base |
|---|---|---|---|
| Labouesse | 3.3 → 3.4 (4.2 / 5.6) | 4.0 → 4.0 (4.6 / 5.9) | 3.0 → 3.1 (3.8 / 5.5) |
| Parenting adult | 7.3 → 7.1 (9.9 / 9.5) | 10.0 → 9.5 (10.4 / 9.4) | 9.8 → **8.7** (10.2 / 12.8) |
| DLC open field | 4.7 → 4.6 (4.8 / 3.3) | 14.1 → 13.0 (4.8 / 3.4) | 4.1 → 4.1 (5.1 / 3.6) |
| TriMouse | 6.9 → 6.7 (3.2 / 4.7) | 3.9 → 3.8 (3.6 / 4.6) | 3.8 → 3.5 (3.8 / 4.1) |

On the processor (ONNX Runtime, 8 crops per call, this laptop): small network 292 crops per second, m 120
(measured).

Meaning and decision:
- m is a little better on three of the four labs (at most 1.1 px, on Parenting's tail base and the DLC open
  field's ears) and level on Labouesse, for 2.4 times the work per animal.
- The two places where SuperAnimal is clearly ahead are not a matter of network size: TriMouse's nose (6.7
  against 3.2; SuperAnimal was trained on TriMouse) and the DLC open field's ears (that lab's ear convention).
- Distilling m into the small network could keep at most part of a gain under 1 px, so it is not built now.
  **Model C (the shipped general model) is the small network on all the data**; m stays possible per model
  (`--size m`) for computers with a graphics card.

**Done: model C installed as the application's general model** (2026-11-28; `c_all_s`, 22,509 mice from 19
sources, 40,000 steps, 2.8 h on the laptop card; `eval/tools/parity/ship_general.py`).
- Cut to the 11 points labelled in at least 7 sources (Sturman's 11 body points); the other 16 of the 27 come
  from 1-8 sources (ear tips, eyes, shoulders: one source each) and the tail end is cut off by the crop. The
  last layer is cut, nothing retrained: the kept heatmaps are identical (measured, difference 0).
- Card: non-commercial use only, every source credited, and, because nothing is held out, the error of model B
  (same recipe without these labs) on the two labs it never saw, on the kept points: nose 3.3 / 7.3 px (6.3 /
  5.3% of the animal's length), all kept points 5.9 / 13.7 px (spine points differ by lab convention).
- On BehaviorDEPOT's novel-object video (a lab neither model trained on; the reference is the authors'
  DeepLabCut, not a person), old 3-lab model → C: nose median 0.22 → 0.23 cm, p90 0.34 → 0.41; ears p90 0.61 →
  0.53 and 0.59 → 0.52 cm; tail base level; exploration 40.6 → 41.5 s against DeepLabCut's 41.2 s, kappa 0.921 →
  0.925 (`eval/out/bd_object_c/`, recorded run `eval/results/bd_object/` is the old model).
- P-bar 1 stands as measured on model B (zero-shot tables above); C cannot be measured zero-shot on these
  labs because it was trained on them.

## 11. Progress (session 25, 2026-11-30)

**P-bar 4 (speed) met with model C** (`eval/tools/parity/speed_pose.py`, `eval/results/parity/speed_general.json`;
measured on this laptop with nothing else running, processor only, ONNX Runtime default threads): 189 crops per
second in batches of 16; on the owner's 5.5-minute plus-maze video, 9,943 frames in 59.8 s, **166 frames per second
per animal** including decoding and cropping (bar: 30).

**The packaged build carries model C.** Rebuilt (setup program 202 MB); its self-check on the owner's plus-maze
video gives all 11 points (found on 88-97% of frames by point; ears lowest); installed, self-checked from another
folder and uninstalled by `eval/tools/install_check.py`: passed (`eval/results/install_check/2026-11-30.json`).

**A third lab neither model saw: SLEAP's `mice_hc`** (Pereira et al. 2022; the SLEAP team's own storage; no licence
stated, used for evaluation under the owner's rule; downloaded with the owner's yes, 872 MB). Pairs of white mice on
light bedding in a home cage, seen from above, hand-labelled snout, ears, tail base and tail tip.
`corpus.py` / `testsets.py` read SLEAP's `.pkg.slp` (people's instances only; pictures from inside the file):
`mice_hc` (its val and test splits, 296 pictures, 592 mice) and `mice_hc_train` (1,178 pictures). Left and right
ears are on the same side as in the other labs (99% of mice; checked by the sign of the ears across the body axis),
points checked on a picture by eye. The splits are random frames, so pool and test share recordings.
A wide search for further open, hand-labelled, top-view mouse sets from new labs found none usable without
writing to authors (MPD-OFT, 14,586 pictures with the right points, is only on request by email).

Zero-shot on `mice_hc` (mean error in pixels; the mice are about 165 px long):

| Model | nose | ears | tail base | tail end |
|---|---|---|---|---|
| Vole A (TopViewMouse-5K only) | 19.8 | 18.3 | 17.5 | 109 |
| Vole B | 7.1 | 13.0 | 10.4 | 91 |
| Vole B, "m" network | 7.0 | 12.8 | 9.8 | 89 |
| SuperAnimal, its own detector | finds 26 of 592 mice; those it finds 180-225 px off | | | |
| SuperAnimal, on Vole's boxes | 105 | 79-88 | 84 | 194 |

SuperAnimal does not recognise these pictures: its detector finds no mouse in almost all of them, and given the
right box its points scatter over the body in no order (looked at on pictures; the same tools give its expected
figures on the four other labs; making the pictures three-channel or half the size changes nothing). Vole B, which
never saw this lab either, is within 7-13 px on the head and tail-base points.

**A fix in the benchmark's bookkeeping:** DeepLabCut pads each picture's answer with empty animals (points at -1,
score -1); `sa_images.py` now drops them, so mice SuperAnimal's own detector misses are counted as missed. Errors
were unchanged (the scorer never matched the padding), but the earlier tables showed "missed 0": SuperAnimal's own
detector in fact misses 78 of 1,792 mice on Labouesse and 189 of 377 on Parenting (none on the DLC open field and
TriMouse, which it was trained on). Its errors on those two labs are over the mice it found.

P-bar 1 now stands on three unseen labs: on Labouesse and `mice_hc` Vole B is at most SuperAnimal on every head and
tail point; on Parenting on the nose and tail base but not the ears (10.0 px against 8.9-9.9). A fourth open lab
was not found.

**Few labels, a second lab: Parenting** (`bench_few_labels.py --set parenting_adult`,
`eval/results/parity/few_labels_parenting_adult.json`; 5 of 25 recordings held out, 87 test pictures, 916 labelled
points; mice about 145 px long; same methods and defaults as Labouesse; SLEAP not run). Median error over all points
in pixels (share within 10 px), and the mean of nose, ears and tail base:

| Frames | Vole from model B | Vole from scratch | SuperAnimal fine-tuned | DeepLabCut, ImageNet start |
|---|---|---|---|---|
| 10 | **8.49** (0.74); 7.1 | 10.68 (0.62); 13.1 | 9.21 (0.71); 7.8 | 19.37 (0.41); 31.9 |
| 25 | **8.29** (0.73); 7.1 | 9.63 (0.68); 8.5 | 8.60 (0.73); 7.3 | 12.37 (0.57); 18.3 |
| 50 | **8.19** (0.75); **6.7** | 9.18 (0.69); 8.4 | 8.43 (0.73); 6.9 | 9.70 (0.65); 10.1 |
| 100 | 8.37 (**0.76**); 6.5 | 8.67 (0.73); 7.7 | **8.07** (0.75); **6.2** | 10.13 (0.67); 9.1 |
| 200 | 7.92 (**0.78**); 6.4 | 8.13 (0.75); 7.4 | 7.74 (0.76); **6.3** | **7.64** (0.73); 7.6 |
| Training time | about 3 min | about 3 min | 9-11 min | 7-11 min |

Meaning:
- On this lab (errors two to three times Labouesse's for every method) Vole from model B is ahead of every other start at 10, 25 and 50
  frames, on the median and on the head and tail points. At 100 and 200 frames SuperAnimal fine-tuned is ahead by
  0.2-0.3 px on the median and on the head and tail points; Vole keeps the larger share within 10 px. P-bar 2 is
  met here up to 50 frames and missed narrowly above, as on Labouesse at 200.
- Model B's start matters more here than on Labouesse: from scratch, Vole needs 100 frames to match what model B
  gives with 10.
- The tail end is again lost by all (46-134 px).

**P-bar 5 (trust), first look on still pictures** (`eval/tools/parity/doubt.py`, `eval/results/parity/doubt.json`;
model B on the three labs it never saw). A large error is a head or tail-base point more than 0.15 of the animal's
length from the label: 9% of mice on Labouesse, 14-15% on Parenting and `mice_hc`. Signals: the model's own peak
height, the spread of guesses when the crop is turned and mirrored (8, 4 or 2 guesses), and how unusual the pose is
(PCA on the set's own guesses).

| Lab | best single signal, area under ROC | all three combined | large errors caught when 10% of mice are flagged | of the 100 most doubtful, large errors |
|---|---|---|---|---|
| Labouesse (1,792 mice) | spread 0.865, peak 0.844 | 0.868 | 53% (peak) | 63 (peak) |
| Parenting (375) | spread 0.873 | 0.885 | 46% (combined) | 42 |
| `mice_hc` (592) | spread 0.866, peak 0.864 | 0.868 | 44% | 54 |

Meaning:
- The model's own peak height, which costs nothing, already ranks the errors almost as well as anything else on
  still pictures. Two guesses (plain, and turned half a circle and mirrored) are nearly as good as eight; an unusual
  pose adds little.
- When 10% are flagged, about half of the large errors are caught. That is not yet "most", and below Lightning
  Pose's published 85-100 of 100 (on video, with signals over time, on its own data). Signals over time (a point
  jumping when the body did not) cannot be checked here: none of the labelled sets comes with its videos.
- The median of eight guesses as the answer lowers the mean error a little (Labouesse 5.87 → 5.72% of the length,
  `mice_hc` 6.84 → 6.47%) but not the share of large errors on Parenting (14.4 → 16.0%): not worth eight times the
  work.

**Adapting to a lab without labels** (`eval/tools/parity/adapt.py`, `eval/results/parity/adapt_<set>.json`):
model B labels a lab's pictures itself (the pool recordings of the few-label split, their labels unused except to
place each crop), keeps a point where its peak is at least 0.5 and the plain and the turned-and-mirrored guesses
agree within 0.05 of the length, and trains 3,000 steps further on those (about 3 minutes on the graphics card);
scored on the held-out recordings. Mean error of nose, ears and tail base in pixels:

| Lab | mice kept | before | adapted | from model B with 10 labelled frames | with 25 |
|---|---|---|---|---|---|
| Labouesse | 1,424 of 1,478 | 3.41 | 3.29 | 3.31 | 3.32 |
| Parenting | 257 of 290 | 8.33 | 7.18 | 7.06 | 7.12 |
| `mice_hc` | 441 of 508 | 9.46 (nose 6.3) | 8.83 (nose 5.4) | (not run) | |

Meaning:
- Without a single label, adapting brings the head and tail points to what ten hand-labelled frames give, on both
  labs where the comparison exists. On Parenting the tail base improves most (8.05 to 6.67 px) and the ears
  (10.8 / 9.2 to 8.1 / 8.8).
- It cannot learn a lab's own idea of the body points (mid-back, sides, tail): the all-point median does not move
  (Parenting 19.6 to 19.3 px) where ten labelled frames bring it to 8.5. For the head-and-tail tests (nose-based
  exploration, heading, rearing) adapting is enough; for a lab's own skeleton, labelling is still needed.
- One setting tried (peak 0.5, agreement 0.05); `mice_hc`'s pool and test share videos (its splits are random
  frames), which is the "this video" case.

**In the application: doubtful pose moments on Review** (`vole.pose.doubt`, Review's card 2). For a pose run
(Vole's model or imported points), Review lists the moments the model was least sure of the nose or the tail
base: a heatmap peak below 0.5, a point left out as too unsure, or the two points closer than 0.4 of the animal's
usual length (the model could not tell head from tail). Unsure frames within half a second are one moment; the
20 worst are listed, least sure first, and Next goes to each one's least sure frame with the moment marked on the
strip. The ears are left out: on the owner's plus-maze video their peak is below 0.5 on 35% of frames (nose 15%,
tail base 13%), so a list including them would hold everything. Threshold chosen on `mice_hc` with model C (the
one lab it never saw): a head or tail point below 0.5 marks 7.6% of mice, 61% of them with a large error, 47% of
all large errors. Only a sample is listed because peaks are not comparable between videos. On the owner's plus-maze
video: 75 moments (21 with the points run together); by eye, the worst include clear errors (nose drawn on the
tail base) and a black mouse sitting in the dark closed arm with low peaks but right points. Not measured against
a person on video (no labelled set has its videos).

**In the application: "Adapt the model to these videos"** (Run step; `vole.pose.adapt`; P4's button). Once the
videos are analysed with a pose model that has its training weights beside it (the general model now ships its
`.pt`, cut to the same 11 points; not in the packaged build, which has no PyTorch), on a computer with the
training add-on and a graphics card: 400 frames spread over the videos are guessed twice, sure points kept as
labels, 3,000 more steps; the adapted model is saved in the results folder and becomes the model in use, with a
card saying what it is. On the owner's plus-maze video, through the application: 307 of 400 frames kept, 172 s.
Checked on one more real video with the shipped model (BehaviorDEPOT demo 6, against the authors' DeepLabCut, not
a person; `eval/results/bd_object/summary_adapted.json`): large errors about halved (ears over 1 cm 3.8 to 2.1%,
nose near the object over 1 cm 2.8 to 1.6%), small ones slightly larger (nose median 0.217 to 0.227 cm),
exploration kappa 0.922 to 0.923. Lesson: `docs/notes/adapting-a-pose-model-without-labels.md`.

**D-bar 4 replicated: yohimbine** (`eval/tools/parity/syllables_yohimbine.py`,
`eval/results/parity/syllables_yohimbine.json`). The 20-state default (chosen on Sturman and diazepam) on the
Bohacek lab's yohimbine open field (Zenodo 8188683, CC BY 4.0): 32 mice, 8 each after vehicle and 1, 3 and 6 mg/kg,
the lab's own DeepLabCut points (the record has no videos), first 10 minutes, the same 11 body points and protocol
as diazepam. Fitting 15.5 min on the processor; fits agree with adjusted Rand index 0.53-0.61; median syllable
0.43 s; 19 syllables above 0.5%.

| Comparison | Overall p | Syllables different (q < 0.05) |
|---|---|---|
| Vehicle vs 6 mg/kg | 0.0005 (the floor of 2,000 permutations) | 13 |
| Vehicle vs 3 mg/kg | 0.0005 | 15 |
| All four groups | 0.0005 | 16 |
| Random halves of the vehicle mice | 1 of 40 below 0.05 (about 2 expected) | |

Meaning: on a drug set it was not chosen on, the default finds the effect as strongly as the test can show and
raises no more false alarms than chance. D-bar 4 is met for this default (keypoint-MoSeq was not run on yohimbine:
the effect is at the test's floor, so it could not be stronger). The 20-state default goes into the application.

**In the application: movement syllables in the Behaviours window** (`vole.behaviour.syllable_patterns`; "Find:
Movement syllables" beside window patterns). At most 20 syllables, five fits, from every pose point but the
tracker's body centre and the tail beyond its base, over each video's analysis window; the result takes the form of
window patterns (table, example clips, lanes, groups, methods paragraph, `syllables.csv` and the like), each
syllable described by the same plain features averaged over its moments. Refused in words without pose points on
every video. Through the window on six diazepam mice (3 saline, 3 at 3 mg/kg; Vole's pose points): 19 syllables,
median 0.40 s, 9 recurring in most fits, 469 s. Found on the way: the Behaviours player drew the tracking for the
frame requested, not the picture on show (fixed). Lesson: `docs/notes/movement-syllables-in-the-behaviours-window.md`.

## 12. Session 26 plan (2026-11-30): touching animals, deeper phenotyping, social motifs, fewer syllables

The owner chose, from the options at the start of session 26: P5, D3, D4, D5, social motifs for pairs, and
asked whether merging over-fragmented syllables (keypoint-MoSeq's HDP prior; VAME's and B-SOiD's trees) makes
sense. Release waits. Bars set before building, as in section 3; each piece ships only if it meets its bar.

**On the merging idea, before building.** Part of the premise is out of date: "31 syllables" was the 50-state fit;
the application uses at most 20 states, which puts its use in 16-19 syllables (keypoint-MoSeq: 13-16), and its
boundary peak (0.24) is close to keypoint-MoSeq's (0.26). Merging by BIC after fitting merged almost nothing
(section 10). What is still worth testing:
- *a sparsity prior* (the weak-limit sticky HDP-HMM, as keypoint-MoSeq): the number of syllables in use then
  follows the study rather than a fixed 20 chosen on two test sets. Bar M1: on diazepam, yohimbine and Sturman at
  least as good as the fixed 20 on D-bars 1, 3 and 4; and on a small study (4 videos) fewer syllables in use with
  fits agreeing at least as well.
- *a similarity tree of syllables cut into actions* (VAME, B-SOiD, keypoint-MoSeq's dendrogram). Bar M2: at the
  cut chosen on Sturman's training folds, agreement with the raters (NMI) rises towards the window patterns'
  (0.137) while the drug effects stay (diazepam, yohimbine overall p unchanged in kind).
If neither meets its bar, nothing ships and the note says why.

**P5, pose for animals that touch.** The pose network also gets where this animal and the others are (two
extra input channels: this animal's body ellipse and the others', from the tracker in the application and from the
labels with noise in training; BUCTD's idea of conditioning, Zhou et al. 2023, from the paper). Measured on mice
that touch (the nearest other mouse's centre within one body length) in MARS's pictures not used in training,
SLEAP's `mice_hc` test pictures and TriMouse (left out of model B). Bar P5a: points that jump (closer to the
neighbour's same point than to the own, and more than a quarter of the length off) at most half of model B's on
touching mice, with no worse error (within 3%) on mice alone. Bar P5b (P-bar 3): TriMouse keypoint mAP reported
against DeepLabCut's 0.959 (crops from the labels, so not the same task; said so). Real video: on UDMT's three
mice and DAMM's pairs, the share of frames where an animal's nose lies inside another animal's outline falls.

**D5, posture and gait from the 11 points.** Posture per frame: elongation (nose to tail base over the animal's
usual length), spine bend (angle at the body centre between neck and tail base), head turn (head against body
axis), body width (between the sides or hips), hunch index. Gait without paws (no open top-view paw labels exist):
stride frequency and length from the rhythmic side-to-side movement of the hips and tail base during straight
walking. Bars: posture measures agree between Vole's points and the lab's own DeepLabCut points on Sturman (ICC
at least 0.8 per video); stride frequency in the published range for mice (about 3-8 Hz), rising with speed, and
agreeing between the two sources of points. No claim of gait accuracy against paws: none can be measured here.

**D4, a picture-based grooming detector.** Movement inside the outline split by body region (head, middle, rear)
in the animal's own frame, and the pose network's own picture features, as a new feature tier for the classifiers.
Bar: open-field grooming kappa leave-one-video-out against the raters' majority from 0.58-0.60 to the people's
range (0.68 between raters); plus-maze grooming kept at 0.84 or better; the classifier stays a property of one
set-up (checked as before).

**D3, a pretrained movement representation.** Masked-keypoint pretraining on the Bohacek lab's DeepLabCut points
(hundreds of recordings, open field, plus maze, light/dark box; Sturman's recordings left out), embeddings as a
feature tier. Bar (D-bar 5): rearing and grooming trained on Sturman's open field reach kappa within 0.1 of people
on the plus maze after at most 20 labelled bouts there (today about 0 with none); leave-one-video-out on one
apparatus no worse than now.

**Social motifs for pairs** (SBeA, DeepOF, from their papers). Discovery over a pair as one subject: each
animal's posture relative to the other, distance, facing, closing speed, both animals' movement, symmetrised so
the names do not matter. Bar: on CalMS21's held-out videos, motifs line up with the expert's investigation,
mount and attack better than single-animal patterns (NMI), fits agree, and random splits raise no more false
alarms than chance. A group effect on real pairs is measured only if an open set with groups is found.

## 13. Progress (session 26, 2026-11-30)

**Merging syllables (M1, M2): not built; the 20-state default stays.** Trees cut into actions, by transitions or by
posture (`syllable_tree.py`): agreement with Sturman's raters falls at every cut (NMI 0.057 with all syllables,
0.002-0.05 merged), the diazepam effect weakens (p 0.0125 to 0.02-1.0) and false alarms rise to 3-5 of 40 when merged
by transitions. Fewer states fitted (10, what a sparsity prior would do): boundary peak 0.29 (keypoint-MoSeq 0.26,
20 states 0.24), fits agree better (ARI 0.68-0.79), diazepam effect kept (p 0.007, 1 false alarm of 40), but
agreement with the raters halves (AMI 0.024 against 0.047). A trade, not a gain:
`docs/notes/fewer-syllables-trade-behaviours-for-boundaries.md`.

**D5, posture and gait** (`vole.behaviour.posture`; `eval/tools/parity/posture_gait.py`,
`eval/results/parity/posture_gait.json`). Posture from the lab's DeepLabCut points against Vole's model C points
on Sturman's 20 open-field videos, per video, ICC (absolute agreement): spine bend 0.85, stretch at rest 0.93,
width 0.90, time stretched 0.83, time bunched 0.79, bend while walking 0.67 (bar 0.8: four of six met).
Gait: walking spectra against resting ones show a stride peak near 4.3 Hz with its harmonic, in all three sets.
Stride frequency rises with walking speed (yohimbine, the lab's points: 3.5 / 4.2 / 4.8 Hz at 1.5-2.25 / 2.25-3 /
3-4 body lengths per second; Sturman pooled: 4.0 and 4.4 Hz from either source of points). Per animal it needs
about 10 s of straight walking (8 windows of 1.28 s); Sturman's mice rarely give that in 10 minutes, and per-animal
agreement between the two sources of points is weak there (ICC 0.12-0.58 by criteria). Exploratory, drug sets:
diazepam (Vole's points) stride frequency 4.84 / 4.62 / 4.46 / 4.23 Hz at 0 / 1 / 2 / 3 mg/kg (p 0.008-0.018 at 2-3
mg/kg) and stride length 0.71 to 0.80 body lengths at an unchanged walking speed; yohimbine (the lab's points) wider
body and less time stretched or bunched (p 0.0002-0.003), stride frequency not different. In the application: the
Behaviours window's group comparison ("Posture and gait") and `posture_gait.csv`, over each video's analysis
window; the words say gait is from the sway, without paws.

**Social motifs** (`vole.behaviour.discover.pair_features`, `DiscoverSettings(pairs=True)`;
`eval/tools/social_motifs_calms21.py`, `eval/results/calms21/social_motifs.json`). CalMS21's 19 held-out videos, the
dataset's pose, 20 patterns, 3 fits, against the expert's labels:

| | NMI | fits agree (ARI) | attack F1 (best / joined) | investigation | mount | false alarms of 40 |
|---|---|---|---|---|---|---|
| the resident alone (present discovery) | 0.105 | 0.44 | 0.49 / 0.49 | 0.21 / 0.44 | 0.29 / 0.44 | 0 |
| the resident with its features towards the other | 0.292 | 0.52 | 0.47 / 0.47 | 0.35 / 0.65 | 0.63 / 0.80 | 2 |
| **the pair as one subject, symmetrised** | **0.299** | **0.77** | 0.45 / 0.53 | 0.32 / 0.69 | 0.59 / **0.87** | 1 |

Bar met: motifs of the pair line up with the expert about three times as well as one animal's patterns, fits agree
far better, false alarms at chance. ("Joined": the motifs mostly in that behaviour taken together, an upper bound.)
In the application: "Motifs of the pair" in the Behaviours window for two-animal videos (one subject per video,
lanes shown for both animals, groups compared video by video, `motif*.csv`). Not measured: a group effect on real
pairs (no open set with groups found).

**P5, pose for animals that touch: not shipped (bar P5a missed).** The network got this animal's and the others'
ellipses as two extra input channels (`PoseNet(in_ch=3)`, `TrainSettings.condition`, `run_pose` feeds the tracker's
ellipses). Same start for all three (model B, its data, 12,000 more steps): points that jump to a touching neighbour
on labelled pictures, B / plain control / conditioned: MARS pictures not trained on 1.63 / 1.46 / 0.91%; SLEAP
`mice_hc` 1.21 / 1.21 / 1.06%; TriMouse 1.90 / 2.17 / 1.63%; mice alone unchanged. Half of B's was the bar. Real
videos (the tracker's ellipses and outlines), nose inside another mouse's outline when touching, control /
conditioned: UDMT 11.3 / 12.9%, CalMS21 4.8 / 4.7, home cage 1.2 / 1.7, operant 0.1 / 0.1: no gain. Found on the way:
the shipped model C puts the nose on a touching neighbour more often than B (UDMT 14.5%, home cage 2.5%, operant
1.6%). Checked whether B should serve social tests: no (labelled pictures level or in C's favour; by eye, B
better on about 2% of UDMT's touching moments); C stays. P5b (TriMouse mAP) not computed: no model to ship. `docs/notes/telling-the-pose-model-where-the-neighbour-is.md`.

**D4, picture-based grooming: not wired in (bar missed).** Motion inside the animal's own cut-out in six body
regions (`vole.behaviour.picture`, a "picture" feature tier): open-field grooming kappa 0.602 to 0.617 (people
0.683), plus-maze grooming 0.845 to 0.844, other behaviours within 0.02.
`docs/notes/grooming-from-motion-inside-the-body-adds-little.md`.

**D3, a pretrained movement description: not in the application (D-bar 5 missed for rearing).** Masked modelling of
the 11 points on 505 of the Bohacek lab's recordings (about 100 hours; Sturman's left out; `vole.behaviour.embedding`,
`motion_pretrain.py`), 32 numbers per moment. Sturman's open field to plus maze with k labelled plus-maze bouts,
kappa against the raters' majority (`transfer_sturman.py`, apparatus and outline features left out): rearing with
hand-made features 0.10 / 0.10 / 0.13 / 0.13 at k = 0 / 5 / 10 / 20, with the learned description 0.11 / 0.17 /
0.22 / 0.26 (people 0.687; bar 0.59); grooming carries over without it (0.81 at 5 bouts, people 0.87; with it 0.77 /
0.80 / 0.79). Leave-one-video-out on one apparatus not completed (2.5 hours). `docs/notes/a-pretrained-movement-description-does-not-carry-rearing.md`.

**Session 26 in sum:** shipped in the application: posture and gait, motifs of the pair. Checked and not built:
merging syllables. Built, measured, bar missed, kept out of the application: P5 (conditioned pose), D4 (picture
motion), D3 (pretrained movement description); their code stays for later work.

## 14. Session 28 plan (2026-12-01): P6, the learned finder

The owner asked for P6 first, then release. P6 here is a finder that does not depend on the difference from the
empty arena, for the cases where that difference is faint or wrong: a white mouse on white or light bedding (DAMM's
three white mice: found in 0% of frames; CalMS21's white intruder: found as a small core, 90-95%, and most of the
contacts listed there come from losing it), and rigs where the tracker's assumptions fail (the diazepam open field:
0% found with the default band watched for hands, gap 21).

**How.** A small network (U-Net) sees the tracker's working picture (an animal about 40 pixels long, cut to the
floor and a margin, scaled to its own median and spread) and gives, per pixel, how likely it is to be a mouse's body.
Trained on DAMM's outlined pictures (CC BY 4.0, every mouse outlined by a person; 3,907 pictures from 24 sets for
the check model, 4,481 from 30 for the shipped one) with
random turns, sizes (0.7-1.45 of the expected length), light, blur, noise, compression, and mice pasted from other
pictures onto other floors. The tracker uses the map as it uses the brightness difference (`segment.scan_frame`
with `learned`); the band watched for hands and the coat's sign keep the brightness difference. Which way a video
uses is chosen from 30 frames before tracking (`finder="auto"`, the default): the learned finder only when it finds
the animals clearly more often, or as often while brightness sees less than half of the body. A rig where
"something reaching in" shows on most frames sampled for the empty arena gets the narrow band (0.2 body lengths)
without a setting.

Check model held out: the Golden lab's sets (DAMM's tracking clips), `mars_multi` (CalMS21's cage) and the white
mice on white bedding from above (`top_white_*`, the set-up of DAMM's `white3` clip). The shipped model is trained on
every mouse set.

**Bars (set before measuring):**
- F-bar 1. DAMM `white3` (three white mice on white bedding, set-up held out): found at least 80% of the person's
  mouse-frames (brightness: 0%), centre p95 at most 25% of a body length, no unlisted name change.
- F-bar 2. CalMS21 (10 test videos, cage held out): the white intruder found more often than by brightness, and
  investigation F1 from Vole's own tracking and pose up from 0.732 (rerun of the session 27 judge).
- F-bar 3. "auto" keeps brightness wherever brightness works: the drawn suites, the owner's sample videos,
  Sturman's videos, DAMM's single-mouse clips (5 of 6 at 100% found) and UDMT give the same results as before.
- F-bar 4. The diazepam rig: the mouse found on at least 95% of frames with no setting.
- F-bar 5. Speed: the learned finder at least 30 frames per second for one mouse at a 640 x 480 picture on the
  reference laptop's processor.

## 15. Progress (session 28, 2026-12-01): P6 built and in the application

Shipped: `vole.tracking.finder` (ONNX Runtime) with `src/vole/pose/models/mouse_finder.onnx` (not in git; card
`mouse_finder.json`), `finder="auto"` the tracker's default, the narrow band for rigs, a sentence on the Check step
and in the methods paragraph when either is used. Tools: `eval/tools/finder_damm.py` (pictures, train, check),
`finder_clips.py` (DAMM's single-mouse clips), `finder_choices.py` (which way each tracked video used),
`damm_real.py --finder`, `touching_calms21.py --finder --tag`. Note:
`docs/notes/a-learned-finder-for-mice-the-floor-hides.md`.

**The network.** First layer halves the picture, five levels, widths 24-192, 2.1 M weights, 14 min of training on
the laptop GPU. Tried and dropped: a plain U-Net with a full-resolution first layer (as accurate, 2.3 times slower);
a second channel with the difference from the empty arena (worse on white-on-white pictures: 7-27% found).

**Bars** (check model: the Golden lab, CalMS21's cage and the white-on-white sets held out; measured):
- F-bar 1, DAMM `white3`: **met, on little evidence.** One clip, 5.8 s judged by a person (three mice). The check
  model with the final rule ("auto", `white3_off_heldout_final.json`): found 83.7% of the person's mouse-frames
  (brightness 0%), centre p95 15% of a body length, names right 94.9%, no unlisted name change; "auto" chose the
  learned finder (brightness's regions covered none of the learned bodies, and none of them was a body to it). The
  band was narrowed there too (the bedding at the floor's edge changes). The shipped model saw this set-up in
  training: 100% found, p95 25% (`white3_off_auto.json`), not a fair test.
- F-bar 2, CalMS21: **not met.** "auto" keeps brightness on the CalMS21 clip (both ways find the mice; brightness on
  98% of sampled animals, the shipped finder 80%), so nothing changes there. Forced, the learned finder finds the white
  intruder less (DAMM's CalMS21 clip: 74% against 87%), with better centres (p95 19% against 28%) and names (90%
  against 88%). The judge was not rerun.
- F-bar 3, "auto" changes nothing that worked: **met** after one fix. 64 distinct videos tracked with the default
  (Sturman's 44, the owner's six, BehaviorDEPOT's plus maze and T-maze, DAMM's six single-mouse clips and five pairs,
  UDMT): brightness on all but `white3`, and no band narrowed except on `white3`; the recorded summaries of the owner's plus maze, Sturman's open field and plus maze, forced
  swim, BehaviorDEPOT freezing, T-maze and plus maze are identical number for number (the owner's Y-maze differs in
  total distance by 0.05%: its reference file is older than later tracker changes; arm entries identical); UDMT 0
  of 117 contacts listed, names right on all 94 of the person's frames; drawn suites as recorded (single: 2 bars
  missed, assay: 8, both as before). The first rule chose the learned finder on the drawn glare video (it took the
  glare spot for a white mouse; centre p95 2.4% to 19%); the rule now also needs brightness's regions to be mostly
  not bodies to the learned finder.
- F-bar 4, the diazepam rig: **met on sampled frames only.** 8 of the 32 videos, 40 frames each (the Check step's
  view, not whole tracking), default settings: found on every frame, nothing foreign flagged (it was 0% found with
  the default band).
- F-bar 5, speed: **met, just, with every processor thread.** Whole tracking with the learned finder 30 and 33
  frames per second on DAMM's open field and plus maze (working pictures 653 x 405 and 615 x 461); brightness 81 and
  108. After the review the finder is capped at 4 threads, as OpenCV is, so several videos can run at once: then 24
  and 26 frames per second for one video, **under the bar** (about real time for 25-fps video).

**After the independent review (pass with fixes, acted on):** the band narrowing is a recorded setting
(`narrow_band`; old records "off", so they reproduce exactly); the finder's file and checksum are in the run record
and reproduction refuses another finder; the version is 0.1.0 (batch results from before are not reused); the
build refuses to run without the finder and the install check fails without a working one; the methods paragraph
says who chose the finder, and no longer says what the thing beyond the floor was; the Check step says when the band
was narrowed. Left as known limits: band strength and the learned map's strength are compared on different scales
in `_foreign` (a hand on a learned-finder video may be judged faint; the frame stays marked); a batch keyed only on
the version will not notice a retrained finder.

**Not done.** The DAMM infrared pair, where the learned finder is better (found 80% against 75%, names 90% against
73%) but "auto" keeps brightness; no statistic tried separates it from CalMS21. No manual choice in the application
(the application passes no tracker settings at all). The finder is not used by the pose model's crops when the
fast tracker fails outright with no learned choice (DESIGN 6.3's "two ways to find the animal" is now the tracker's
own choice). Not seen on screen: the Check step's new sentence (tested in code).
