# Plan: behaviour classification and discovery (deep phenotyping)

Status: **approved by the owner 2026-11-20; B0, B1 and B2 done (session 19), see `docs/STATUS.md`.** The owner asked to plan this
module before milestone 7 (release), which waits until it is built. Evidence: `docs/research/deep-phenotyping-survey.md`.
The contract for everything else stays `docs/DESIGN.md`; this file adds a milestone to it (section 9).

---

## 1. The short answer

**Yes, it is possible now, and the project is ready for it.** The design reserved a place for it from
the start (DESIGN section 5, "behaviour layers"), and what it needs already exists: every video's
frame-by-frame track in one format whatever produced it; behaviour stored as labelled time intervals;
key-press scoring by hand; agreement statistics (kappa, intraclass correlation, event matching);
pose points from Vole's own model or imported from DeepLabCut and SLEAP; two to four animals with names;
batch runs and run records. Milestones 5 and 6 are not closed, but what is missing there (a person's
exploration scoring, the review burden for look-alike mice) does not block this work.

**Single animals first, then pairs, then groups only partly.**
- *Single animals*: fully. There is real data with three people's labels on disk already (Sturman et
  al. 2020: rearing, grooming, head dips, stretches), so every claim can be checked against people
  from the first step.
- *Pairs*: yes, for pairs whose names are reliable (a black and a white mouse, marked mice, or
  look-alikes whose contacts were checked). Behaviours with a direction (who attacks whom) inherit the
  name problem of milestone 6; the module will say when names are unchecked, as the social measures do
  now. An open data set with a person's attack, mount and investigation labels exists (CalMS21, CC BY).
- *Groups of three or four look-alike mice*: only behaviours that do not need names (huddling, time in
  contact), until the review burden of milestone 6 falls.

**Supervised first, unsupervised second.** A classifier the user trains ("this is grooming") can be
checked against people, and its result is a number a reviewer understands. Unsupervised discovery
(recurring movement patterns found without labels, in the manner of B-SOiD and keypoint-MoSeq) is the
more fashionable half, but nobody has shown its patterns reproduce across labs, and with only three
points per animal it has never been tried. It comes second, built on the same features, with checks
that guard against finding differences that are not there.

## 2. What the research taught (details and sources in the survey)

1. **Licences.** keypoint-MoSeq, DeepEthogram, SimBA, A-SOiD and LISBET are limited to academic or
   non-commercial use; B-SOiD, VAME, JAABA, LabGym, BehaviorDEPOT and BehaviorFlow are GPL-3. None can be
   copied into a BSD project; their published ideas can be reimplemented, with credit. JABS and DeepOF
   (MIT) can be read and borrowed from. We export tracks in the formats keypoint-MoSeq, B-SOiD and VAME
   read, so labs can still use them.
2. **The supervised recipe is settled and cheap**: features summarised over several time windows,
   boosted trees per behaviour, then gap-stitching and a minimum bout length tuned per behaviour. It
   trains in seconds to minutes on a processor. Labelling by *bouts*, chosen where the model is least
   sure, cuts the work several-fold (A-SOiD: about 12% of the labels gave full accuracy).
3. **The common ways tools mislead**, which we will design against: testing on random frames from the
   training videos (neighbouring frames leak); features in pixels or absolute position (the classifier
   learns the set-up); classifier files that work only on one install; frame-level scores where people
   disagree mostly on where a bout starts; unsupervised runs that change with the random seed; group
   tests on syllables that cannot reach significance with 5 animals per group yet are reported anyway.
4. **No classifier transfers reliably between labs without retraining or retuning.** So Vole does not
   promise "works on your videos out of the box"; it makes checking on your own videos the normal path,
   as it does for tracking (the two-minute check).
5. **Grooming is the hard case for a top camera without paws.** Tools that see it use paw points (JABS)
   or the image itself (DeepEthogram, LabGym). Our cheap equivalent is how much of the picture *inside
   the animal's outline* changes while the body stays put. The compartment tracker already measures
   this (`changed_share`, used for immobility and freezing); the arena tracker does not yet. Whether it
   is enough for grooming is the first open question this plan tests.
6. **A gap in the open data**: no openly licensed top-view video has a person's rearing, grooming or
   head-dip labels except Sturman's, whose labels sit in a GPL-3 repository. So we can *check* on them
   but not *ship* a classifier trained on them (project rule, `docs/notes/licence-boundaries.md`).
   Vole therefore ships rule-based detectors and the means to train; a pre-trained grooming or rearing
   classifier needs either the authors' permission or CC BY labels (section 10).

## 3. Principles

- **Features describe the animal, not the set-up**: body lengths, seconds, angles, speeds relative to
  body length per second; never pixels or absolute position. Distance to the wall and to zones are
  offered as separate, clearly named features (rearing against a wall needs them), and the classifier
  card says when it uses them.
- **Time from timestamps.** Features are computed on a fixed time grid (by default 30 per second) from
  the frame timestamps, so dropped frames and different frame rates do not change window lengths.
- **Gaps stay gaps.** Where the animal was not found, features are missing and the behaviour is
  "unknown", never "not grooming".
- **Checked against people on the user's own videos.** Every classifier result carries the agreement
  measured on videos held out of its training, and the application asks the user to score a few
  minutes of their own videos before a classifier made elsewhere is trusted.
- **Whole videos held out**, never random frames, in every accuracy figure.
- **Bout-level and per-video agreement beside frame agreement**, with a person-against-person figure
  next to it whenever two people scored.
- **Discovery is labelled exploratory** on screen, in exports and in the methods text, and its patterns
  are shown as example clips, never given behaviour names by the software.
- **A classifier is a file you can share**: the model, the feature version it needs, the behaviours, the
  videos and set-ups it was trained on, the labels per behaviour and its held-out agreement, with a
  fingerprint in every run record. Running one needs only ONNX Runtime (already shipped), so it works
  on any install, unlike JABS's files.

## 4. The pieces

### 4.1 One more signal from the arena tracker
`body_motion`: the share of the animal's outline whose pixels changed between frames a fixed time apart
(0.2 s, as for freezing; `docs/notes/freezing-needs-frames-a-fixed-time-apart.md`). It already exists in
the compartment tracker. Adding it to the arena tracker changes no position, but it is tracker code, so
the full check protocol of CLAUDE.md applies (harness, real-frame nose test, plus maze, Sturman).

### 4.2 Features (`vole.behaviour.features`, no Qt, no PyTorch)
Per frame and animal, from whatever the track holds, in three tiers; a classifier records which tier it
used and refuses tracks that lack it.
- **Outline tier** (the fast tracker alone): speed, acceleration, turning rate, body length, width, area,
  elongation and ellipse eccentricity (stretch-attend), their rates of change, `body_motion`, nose and
  tail-base movement relative to the body, distance to the floor's edge and to zones, whether the nose is
  outside the floor (head dips).
- **Pose tier** (Vole's model or imported points): distances and angles between points, head angle to
  the body, ear spread, each point's speed in the animal's own frame.
- **Pair tier** (two animals): distance between body centres and between outlines, nose to the other's
  nose, body and tail base, facing angle each way, closing speed, relative heading, outline overlap.
- **Over time**: mean, spread, minimum and maximum of each over centred windows of 0.1, 0.4, 1 and 2 s
  (MARS and JABS used windows of this kind). Analysis is offline, so windows may look ahead.
Every feature carries a plain definition and unit, like every measure. The full table is exportable for
R or Python.

### 4.3 Detectors that need no training (`vole.behaviour.rules`)
Published or simple rules, each with its settings, citation and its measured agreement with people:
- **Stretch-attend posture**: Holly et al. 2016 (outline eccentricity and speed).
- **Head dips** on the plus and zero mazes: the nose beyond the open arm's edge while the body centre
  is on the arm. No published validation exists; Sturman's raters labelled head dips, so we measure it.
- **Rearing** from the top: body length and area falling while the animal stays put, near a wall
  (supported) or not (unsupported). No published validation; Sturman's labels decide.
- Freezing and immobility exist already (compartment tests) and are brought into the same results.

### 4.4 Classifiers the user trains (`vole.behaviour.classify`)
- **Labels**: the existing scoring window, extended to behaviours that may overlap (grooming and
  stretch need not be exclusive) and to "unsure" stretches that are left out of training. Labels can
  come from earlier hand scoring, from BORIS files, or from correcting the classifier's own bouts.
- **Suggestions**: after a first model, the application proposes short clips where it is least sure
  (the A-SOiD idea, reimplemented from the paper), and clips from videos not yet labelled.
- **Model**: gradient-boosted trees per behaviour (scikit-learn, BSD, added to the standard install;
  its size is measured before deciding), class weights for rare behaviours, converted to ONNX for
  running. Neural networks on pixels are not in this plan (they need a GPU to train well and are the
  slowest to check); they could come later for what the trees cannot see.
- **Smoothing**: probability threshold, gap stitching and minimum bout, chosen by held-out videos,
  stored in the classifier file, changeable by the user with the agreement recomputed.
- **Checking**: leave-one-video-out (or by animal) during training; reports per behaviour the frame
  agreement (F1, kappa), bouts found and missed at 50% overlap, and seconds and bout counts per video
  against the person (intraclass correlation, Bland-Altman), with a learning curve ("10 more bouts would
  probably help" or "more labels are no longer helping").
- **Output**: a behaviour layer per behaviour (a new source, `auto:classifier:<name>`), the per-frame
  probability kept as a track signal, and the measures every behaviour gets: total time, % of the
  window, bouts, mean and longest bout, latency, time per minute, and time per zone (grooming in the
  centre, rearing in the closed arms).

### 4.5 Behaviours of pairs
The pair tier of features and the same classifier machinery, for attack, mounting, close investigation,
anogenital sniffing and following. A behaviour with a direction is written with the actor and the target
(the layer gains a `target` column). If the pair's contacts are not all checked, results say so, as the
social measures do; the measures without names (time either animal attacks) are reported apart.

### 4.6 Discovery without labels (`vole.behaviour.discover`)
Built only after 4.4 works, from the same features, reimplemented from published ideas:
- **Method**: features over short windows, reduced (PCA), grouped into a few dozen patterns by a model
  with a duration prior so patterns last at a behavioural timescale (a "sticky" hidden Markov model, the
  idea behind MoSeq), on the processor. Other choices (B-SOiD-style embedding and clustering) are compared
  in the evaluation and the simpler winner is kept.
- **Stability is part of the result**: fitted with many random starts, agreement between runs reported
  (adjusted Rand), the most typical run kept; patterns that do not reappear in a refit on half the data
  are marked unstable.
- **Description**: each pattern shown as a gallery of example clips, its typical posture and speed, how
  long it lasts, where in the arena it happens, and how it overlaps any behaviour a person scored.
- **Group comparison** at the level of animals, never frames: usage and transitions per animal,
  permutation tests that shuffle animals between groups, effect sizes, Benjamini-Hochberg across
  patterns, one overall test of the whole pattern of transitions (BehaviorFlow's idea, reimplemented),
  and a warning when the group sizes cannot reach significance after correction.
- **Exports** for keypoint-MoSeq, B-SOiD and VAME (DeepLabCut-format CSV) for labs that want those.

### 4.7 In the application
A **Behaviours** workspace, reached from Results and from the batch (behaviour is a study-level task,
not a step of one video):
1. *Find behaviours*: tick the detectors (rules, built-in or shared classifiers), see them on the
   timeline of Review as an ethogram (one coloured strip per behaviour), and their measures in Results
   and the group table.
2. *Teach a new behaviour*: name it, score examples in the scoring window, train (in a worker, seconds
   to a minute), see the held-out agreement in words, accept suggested clips, repeat; save the file.
3. *Check on my videos*: score a few minutes of a video it was not trained on; the comparison as on
   Validate, strips of the software, the person and where they differ.
4. *Discover patterns* (exploratory): choose videos and groups, run, browse the pattern gallery, compare
   groups with the warnings above.
The methods text states the detectors and classifiers used, their training data and held-out
agreement, and, for discovery, the method, number of runs and their agreement.

### 4.8 Data model changes
- `IntervalLayer` gains an optional `target` (the other animal) and `score` (mean probability) per
  interval; track format 3, older files still load.
- Per-frame probabilities as track signals (`p:<behaviour>`).
- Run records gain the feature version, each detector's settings and each classifier's fingerprint.

## 5. How it will be checked

| Question | Data | Measure | Bar |
|---|---|---|---|
| Does `body_motion` change nothing else? | Harness, nose test, plus maze, Sturman | every existing number | identical |
| Can a classifier trained in Vole match people on rearing and grooming? | Sturman open field, 20 videos, 3 raters, videos held out | seconds and bouts per video (ICC against each rater), frame kappa, bouts at 50% overlap | within the range of one rater against the other two; reported per behaviour, outline tier and pose tier separately |
| How many labels does it need? | same | learning curve by labelled bouts | reported; the target is the human range from ≤ 2 videos' labels |
| Does a classifier carry to another apparatus? | train on Sturman open field, test on Sturman plus maze (rearing, grooming) and back | as above | reported, no bar: this is what tells users to check on their own videos |
| Do the rules agree with people? | Sturman plus maze (head dips, stretches), open field (rearing) | as above | stretch-attend: Holly et al.'s figures; head dips and rearing: reported against the rater range |
| Pairs | CalMS21 task 1 test set, our tracking (black and white) and its own pose | per-behaviour F1 | reported against published MARS and A-SOiD figures on the same data |
| Does discovery find a real effect and only real effects? | Bohacek diazepam and yohimbine open-field sets (doses known) | group test on the true groups; the same test on shuffled groups | the dose effect found; shuffled groups significant in about 5% of shuffles, not more |
| Is discovery stable? | same, plus Sturman | agreement between runs and between halves | reported; unstable patterns marked |
| Do patterns mean anything people see? | Sturman open field | overlap with rearing and grooming | reported beside keypoint-MoSeq run on the same tracks as a reference (an evaluation run only, never bundled) |
| Speed | a 10-minute video | features + detectors + classifiers | under 10 s on the reference laptop; training a classifier under 1 min |

Synthetic videos cannot check behaviour (the drawn mouse does not groom), so this module is checked on
real data only, and the reports say so.

## 6. Order of work

Each phase ends with its numbers recorded, tests, and STATUS updated; the milestone ends with an
independent review.

| Phase | What | Proof |
|---|---|---|
| B0 | Data: Sturman labels and DeepLabCut points (on disk), Sturman's own published classifier figures read; diazepam set (2.1 GB) and CalMS21 task 1 (videos 28 GB) downloaded when their phase starts | licences recorded |
| B1 | `body_motion` in the arena tracker; features (all tiers); the three rules | tracker unchanged elsewhere; rules against Sturman's raters |
| B2 | Classifiers headless: training, smoothing, held-out checking, file format, ONNX running, measures | the rearing and grooming rows of section 5, learning curve, transfer |
| B3 | Behaviours workspace in the application (subagent on a tested session interface, as before); ethogram on Review; Results, group table, export, methods text | screens looked at; a scripted pass on Sturman videos equal to the headless numbers |
| B4 | Pairs: pair features, directed layers, CalMS21 | the pairs row |
| B5 | Discovery headless, then its application screens | the discovery rows |
| B6 | Independent review, harness recorded, packaged build rebuilt | review verdict acted on |

B1-B3 deliver something a lab can use (rearing, grooming, stretch-attend and head dips with checking);
B4 and B5 can be reordered if the owner prefers discovery before pairs.

## 7. What I expect to go wrong

| Risk | What happens then |
|---|---|
| Grooming is not seen from the outline and three points | Try the pose tier (ears, head angle); if neither reaches the human range, say so, and record that grooming needs a side camera, paw points or a pixel network, which would be a later addition |
| Supported and unsupported rearing look alike from above | Report them merged and separately; the wall distance is the obvious separator |
| Classifiers trained on one set-up fail on another | Expected (section 2); the workflow makes checking on one's own videos the normal path |
| Discovery on three points finds only "fast, slow, turning" | Reported plainly; the outline and pose tiers are the remedy; if they do not help, discovery is offered only with pose |
| scikit-learn makes the installer too big | Train with it only in the training add-on; running needs only ONNX Runtime |
| Black and white pairs only | Look-alike pairs get directed behaviours only where names are checked |

## 8. What this plan does not do

- No 3D, no depth cameras, no side views (the tracker is top-view).
- No neural network on pixels in this phase.
- No language-model features (AmadeusGPT style): they need an online service.
- No claim that discovered patterns are behaviours with names.

## 9. Change to the milestone plan (DESIGN section 13)

A milestone **"Behaviour" (B0-B6 above)** is inserted before milestone 7, which now follows it. The row
"Later: deep phenotyping" becomes this milestone.

## 10. Decisions for the owner

1. **Approve the plan, and the order** (single-animal classifiers and rules first; pairs; discovery
   last). The alternative is discovery earlier.
2. **Pre-trained classifiers.** Without CC BY labels, Vole ships rules and training but no pre-trained
   rearing or grooming classifier. One remedy is to ask Sturman et al. (Bohacek lab, ETH Zürich) whether
   their rater labels may be used under CC BY like their videos. That means writing to them, which I
   would not do without your word; you or I could. The other is to wait for open labels.
3. Nothing else is needed from you to start: the data is public and the download rule you set covers it.
