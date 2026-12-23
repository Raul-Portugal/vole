# Validation report

Vole 0.1.3 (pre-release, Windows). This report gathers every accuracy check recorded in this repository: what
was measured, on which data, against what, and with what result. It covers the cases where a bar was met and the
cases where it was missed.

## How the checks were made

**What was validated.** Finding the animal and placing its body centre; zone times, entries and the other position
measures of each test; immobility and freezing; body-part (pose) estimation; keeping the names of several animals
apart; named behaviours (rules and classifiers); behaviour patterns found without labels; speed, memory and
reproducibility.

**What Vole was compared with.** In order of strength:

1. **People's scoring.** Published datasets in which one or more people scored behaviour, placed points by hand,
   or named animals frame by frame. Where several people scored the same videos, Vole is also set against the
   agreement of the people with each other.
2. **Another tool.** DeepLabCut, SLEAP or SuperAnimal-TopViewMouse output, either published by the lab that
   recorded the videos or run by us for evaluation. These are strong references, not ground truth. The report
   says so each time.
3. **Blind AI labels.** Where no person's scoring exists, an AI model labelled still pictures or short strips
   without seeing any tracking. These are not a person's judgement and are named as such.
4. **Synthetic videos with known truth.** Videos drawn by Vole's own generator, where the exact position of the
   animal is known. They show the code does what was intended. They do not show that it works on real animals,
   and they are reported separately (see [Synthetic test videos](#synthetic-test-videos)).

**Rules followed in this report.**

- Every number was measured on the named data and comes from a recorded file in the repository. The source
  file is given after each section. Where a number was not recorded, the report says "not recorded".
- Thresholds and settings tuned on a dataset are reported on videos they were not tuned on (for example
  "leave one video out") whenever that was done. Where a setting was chosen on the same data, the report says so.
- "Not checked against a person" is written wherever that is true.
- Bars (acceptance limits) were set before measuring. A missed bar is reported as missed.
- Vole's own laboratory sample videos are not public. They are described only as "three plus-maze, three Y-maze
  and three tail-suspension videos from the author's lab". They were checked with blind AI labels, never by a
  person.

**Where the commands run.** All commands are run from the repository root with [uv](https://docs.astral.sh/uv/).
Most need the public dataset downloaded into `eval/data/` (not in git). Numbers were measured on one reference
laptop (Intel i5-13450HX, 16 GB, Windows 11, with an 8 GB NVIDIA laptop graphics card where a graphics card is
mentioned).

## Summary

Status key: **Meets** the bar set before measuring; **Below** the bar (or below people); **Not vs people**: no
person's scoring exists for this check, so it rests on another tool or on AI labels; **Partial**: some parts met,
some missed.

| Capability | What was measured | Data | Comparator | Result | Basis | Status |
|---|---|---|---|---|---|---|
| Body centre and zones, open field | Position, centre time, entries, distance | Sturman et al. 2020, 20 videos | Lab's own DeepLabCut | Centres 0.51 cm apart (median); centre time r = 0.998, mean abs. diff. 3.9 s | Real | Not vs people |
| Body centre and zones, plus maze | Position, arm times, entries, distance | Sturman et al. 2020, 24 videos | Lab's own DeepLabCut | Centres 0.40 cm apart; closed entries mean abs. diff. 0.29; open entries 1.4 fewer | Real | Not vs people |
| Plus maze, other labs | Zone, arm times, entries | `movement` test data; BehaviorDEPOT demo 3 (Gabriel et al. 2022) | SLEAP; BehaviorDEPOT's DeepLabCut and zones | Same zone 96.8% and 98.7% | Real | Not vs people |
| Head and tail direction | Frames with head and tail swapped | Sturman et al. 2020, 44 videos | Lab's own DeepLabCut | 0.35% (open field), 2.3% (plus maze) | Real | Partial (single-frame bar 0.5% missed on 570 frames: 1.9%) |
| Outline nose and heading | Nose, heading on single frames | DeepLabCut open field (Mathis et al. 2018), 570 frames | People's labels | Nose 3.3% of body length (median), heading 2.3° | Real | Partial |
| Forced swim immobility | Floating time, per-second agreement | Sturman et al. 2020, 10 videos | Four people | Version 3: 93.8% of seconds agree with majority (people with each other 89.2%); time error 10.4 s, r 0.987 (version 2: 92.6%, 20.1 s) | Real | Meets (within people's range) |
| Freezing | Freezing time, per-second agreement | BehaviorDEPOT demos 1-2 (Gabriel et al. 2022) | One person per video | 88% and 85% of seconds; kappa 0.67, 0.65 | Real | Partial (one person, two videos) |
| Tail suspension immobility | Immobile time per mouse, per-second agreement | iMOSS (Ye et al. 2026), 4 videos, 16 mice | One person (totals 16 mice, frame by frame 4); a force sensor | Version 4, threshold held out (not the signal: see 5b): r = 0.988, bias +1.1 s, mean abs. error 8.2 s, limits -21 to +23 s; 97% of seconds (4 mice; two people elsewhere agree on 92-94%). The sensor: 3.4 s. (Version 3: 17.5 s, limits -60 to +55 s) | Real | Meets on limited evidence (one person, one lab; the signal was chosen on the same mice) |
| Tail suspension immobility | Immobile vs moving, 4-s strips | Author's lab, 3 videos (12 mice) | Blind AI labels | Version 4 at the iMOSS threshold: 91.6% (kappa 0.83); held out 89.8%, 95.0%, 93.3% (version 3: 88.1%, 90.0%, 86.7%) | Real, AI labels | Not vs people |
| Plus maze, author's lab | Zone of the body centre | Author's lab, 3 videos | Blind AI labels | 104 of 104 judgeable frames | Real, AI labels | Not vs people |
| Light/dark box | Compartment | OpenBehavior (Pennington and Cai), 4 boxes | Blind AI labels | 147 of 149 moments (98.7%) | Real, AI labels | Not vs people |
| Y-maze zones | Arm of the body centre | Author's lab, 3 videos | Blind AI labels | 1,368 of 1,391 pictures (98.3%; bar 98%) | Real, AI labels | Partial (one video 97.7%) |
| Y-maze alternation | Order of arm entries | Author's lab, 3 videos | Blind AI four-paw labels | Alternation differs from labels by 1-19 points | Real, AI labels | Not vs people |
| T-maze | First choice per trial | BehaviorDEPOT demo 5 | BehaviorDEPOT's DeepLabCut | 9 of 12 trials | Real | Not vs people |
| Novel object | Nose position, exploration time | BehaviorDEPOT demo 6 | BehaviorDEPOT's DeepLabCut | Exploration 42.6 s vs 42.2 s; kappa 0.92 | Real | Not vs people |
| General pose model, unseen labs | Point error | Labouesse 2022; Parenting; SLEAP `mice_hc` | SuperAnimal-TopViewMouse; people's labels | Level or better on nose and tail base on 3 labs; ears behind on one | Real, people's labels | Partial |
| General pose model, zero-shot on two more labs | Mean point error | DeepLabCut open field, 1,066 frames; TriMouse, 336 mice | People's labels; SuperAnimal's published figures | 9.2 px vs 4.88 px; 22.9 px vs 9.01 px | Real | Below |
| Pose with few labels | Point error after 10-200 labelled frames | Labouesse 2022; Parenting | DeepLabCut, SLEAP, SuperAnimal fine-tuned; people's labels | Ahead at 10-50 frames (SLEAP on Labouesse only); 0.1-0.3 px behind SuperAnimal fine-tuned at 100-200 on one or both labs | Real | Partial |
| Pose, two mice, 24 frames | Point error on 20 held-out frames; whole-video tracking | Author's lab, 3 videos | DeepLabCut (SuperAnimal; trained), SLEAP; author-validated labels | Median 1.8 px taught (2.5 general) vs SLEAP 2.5, SuperAnimal 2.9, DeepLabCut 3.9; both mice found 99.9% vs 63-90% | Real, one person | Meets on little evidence |
| Several mice, look-alike | Unlisted name changes; contacts listed | UDMT, 3 mice, 7 min | Person's names every 4.5 s | 0 unlisted; 0 of 117 contacts listed (graphics card), 6 of 117 (installed program, processor) | Real | Meets (one video) |
| Several mice, five | Same | UDMT, 5 mice, 8 min | Person's names | 0 unlisted; 101 of 177 listed | Real | Below (review burden) |
| Several mice, other clips | Same | `movement` test data (Aeon, octagon) | Person-proofread SLEAP; SLEAP | 0 unlisted; 3 of 3 and 11 of 18 listed | Real | Partial (short clips) |
| Black and white pairs | Found, names right | DAMM (Kaul et al. 2024), 4 clips | Person's outline and name, every frame | Found 75-94%, names right 73-90%, 0 unlisted | Real | Partial |
| White mice on white bedding | Found, names right | DAMM, 1 clip (5.8 s judged) | Person's outlines | Found 84% (was 0%), names right 95% | Real, one clip | Meets on little evidence |
| Behaviour rules | Head dip, grooming, rearing, stretch | Sturman et al. 2020 | Three raters | Head dip and plus-maze grooming seconds at people's level; others below | Real | Partial |
| Behaviour classifiers | Seven behaviours, leave one video out | Sturman et al. 2020 | Three raters | Supported rearing kappa 0.85 (people 0.87); others below; transfer between apparatus fails | Real | Partial |
| Taught behaviours beside JABS and SimBA | Rearing, grooming, head dips, stretches | Sturman et al. 2020, 25 videos, same points and labels for all | Three people | Wall rearing 0.87 (JABS 0.70, SimBA 0.62), head dips 0.77 (0.60, 0.47): a lead that rests on knowing the arena; two mice (CalMS21): level | Real | Partial (16b) |
| Pair behaviours, dataset's pose | Investigation, mount, attack | CalMS21 (Sun et al. 2021), 19 test videos | Expert's frame labels | F1 0.85, 0.92, 0.77 (published 0.84, 0.90, 0.75) | Real | Partial (half of short attacks missed) |
| Pair behaviours, Vole's own tracking | Investigation, mount | CalMS21, 10 test videos | Expert's frame labels | F1 0.73 and 0.43 (dataset's points: 0.88, 0.87) | Real | Below |
| Patterns found without labels | Agreement with raters; drug effect; false alarms | Sturman; diazepam and yohimbine open field | Raters; known drug effect; keypoint-MoSeq | Agreement 1.5-2x keypoint-MoSeq's (measured with 50 states; 20 are shipped); syllables find both drug effects, window patterns miss diazepam (p = 0.055); false alarms at chance; syllable boundaries less sharp than keypoint-MoSeq's | Real | Partial (exploratory use) |
| Motifs of a pair | Agreement with expert | CalMS21, 19 test videos | Expert's labels | NMI 0.30 vs 0.10 for one animal | Real | Meets |
| Posture and gait | Agreement between two sources of points | Sturman et al. 2020, 20 videos | Lab's own DeepLabCut | Posture ICC 0.67-0.93 (four of six measures at 0.8 or more); stride rate -0.17 and stride length 0.08: not reliable per animal | Real | Partial (posture), Below (stride) |
| Speed | Frames per second | Author's lab plus-maze video; DAMM clips | Bars | Tracking 5.6x real time; pose 166 frames/s; learned finder 24-26 frames/s | Real | Partial |
| Reproducibility | Re-running a stored run record | Author's lab plus-maze video | Identity | 9,943 frames, 16 measures, none different | Real | Meets |

## 1. Body centre and zone measures: open field and elevated plus maze

**Data.** Sturman et al. 2020: 20 open-field videos (four fisheye cameras, 10 min) and 24 plus-maze videos
(10 min), CC BY 4.0, Zenodo record 3608658 (zenodo.org/records/3608658). Reference tracking: the DeepLabCut
output that the same lab trained on these set-ups, published in the DLCAnalyzer repository
(`github.com/ETHZ-INS/DLCAnalyzer`, GPL-3.0; used for evaluation only).

**Protocol.** Each video was tracked by Vole with default settings. The arena was built from DeepLabCut's own
arena points, and the measures from both tracks were computed by the same Vole code over the same window. Body
centres were compared frame by frame where DeepLabCut was confident. The plus maze assumes 30 cm arms.

**Results.**

| Open field (20 videos) | Vole | DeepLabCut | Mean difference | Mean abs. difference | Largest | r |
|---|---|---|---|---|---|---|
| Centre time (s) | 155.8 | 152.4 | +3.5 | 3.9 | 10.8 | 0.998 |
| Centre entries | 33.8 | 34.2 | -0.45 | 0.85 | 4 | 0.992 |
| Near-wall time (s) | 442.6 | 447.2 | -4.6 | 4.8 | 11.3 | 0.998 |
| Latency to centre (s) | 11.8 | 12.3 | -0.5 | 0.58 | 10.5 | 0.975 |
| Distance (cm) | 3,337 | 3,506 | -169 (5% lower) | 169 | 324 | 0.987 |

Body centres a median 0.51 cm apart (median of per-video medians); 95th percentile at most 1.15 cm on every video.
Mouse found in 99.4-99.8% of each test. Same zone 98.6% of the time.

| Plus maze (24 videos) | Vole | DeepLabCut | Mean difference | Mean abs. difference | Largest | r |
|---|---|---|---|---|---|---|
| Open-arm time (s) | 110.1 | 116.4 | -6.3 | 6.7 | 18.2 | 0.998 |
| Closed-arm time (s) | 362.0 | 355.6 | +6.4 | 7.9 | 27.2 | 0.998 |
| Centre time (s) | 90.1 | 90.2 | -0.1 | 6.9 | 25.6 | 0.990 |
| Open-arm entries | 15.1 | 16.5 | -1.4 | 1.6 | 5 | 0.981 |
| Closed-arm entries | 18.7 | 18.9 | -0.2 | 0.29 | 2 | 0.996 |
| Distance (cm) | 1,510 | 1,637 | -127 (8% lower) | 127 | 251 | 0.999 |

Body centres a median 0.40 cm apart; 95th percentile at most 1.67 cm. Mouse found in 98.0-100% of each test.
Same zone 95.7% of the time.

**Why Vole has fewer open-arm entries.** Mostly a convention, not a tracking error. Vole's body centre is the
centre of the outline (tail excluded, as in EthoVision). On a stretched mouse on an open arm it sits 0.35 cm
towards the tail of DeepLabCut's hand-trained mid-back point. Moving DeepLabCut's point 4% of the body length
towards the tail closes half the entry gap (1.38 to 0.62). On the 5 videos scored by raters, 75% of the seconds
DeepLabCut calls "open arm" and Vole does not fall in a rater-labelled head dip or stretch.

**Head and tail direction over whole videos** (Vole's nose and tail base against DeepLabCut's, every frame where
DeepLabCut is sure of both): wrong way round on 0.35% of open-field frames (0.8 swaps a minute) and 2.3% of
plus-maze frames (2.3 swaps a minute). The setting was chosen on the open field; the plus maze was the check. One
plus-maze video stays at 30%; it has not been examined which tool has that mouse backwards.

**Caveats.** DeepLabCut is a strong reference trained on these exact set-ups, but it is not a person. Which of
the two is nearer the truth for distance and open-arm time is not known. The open field was never compared with
a person's position scoring (the raters scored behaviours, not position).

**Reproduce.**
`uv run python eval/tools/sturman_dlc.py --test oft` and `--test epm` (about 20 min each; needs
`eval/data/sturman_dlc/`); head and tail: `uv run python eval/tools/head_tail_sturman.py --tracks-oft DIR
--tracks-epm DIR`.

Source: `eval/results/sturman_dlc/oft_summary.json`, `eval/results/sturman_dlc/epm_summary.json`,
`eval/results/sturman_dlc/open_arm_gap.txt`, `eval/results/head_tail/after_session21.json`,
`docs/notes/open-arm-gap-is-where-the-centre-sits.md`, `docs/notes/head-and-tail-need-the-ends-to-stay-put.md`.

### 1a. Sensitivity to how the arena outline is fitted

**Protocol.** On Sturman's 24 plus-maze videos, the arena outline was moved 0.3 cm (3.5 px) each way and the
measures computed again.

**Results.** Centre time changes by a median 17.6 s (largest 78.8 s), open-arm time by a median 9.1 s (largest
28.2 s), open-arm entries by a median 2 (largest 5). This is larger than the median difference between Vole and
DeepLabCut (centre time 4.3 s, open-arm entries 1). The fit of the outline matters more than the tracker here.
The application shows this range for every video on its Results step.

Source: `eval/results/sturman_dlc/arena_shift.txt`; `docs/STATUS.md` (Known gaps, item 2).

## 2. Plus maze from two further labs

### 2a. `movement` test data, against SLEAP

**Data.** The SLEAP plus-maze file and video in the `movement` project's test data (GIN
`neuroinformatics/movement-test-data`, CC BY 4.0). Tall walls seen in perspective; outline fitted by eye; scale
assumed from the mouse.

**Protocol.** Vole's tracking against SLEAP's centroid, 10 minutes, 18,485 frames.

**Results.** Vole found the mouse in 99.3% of frames; SLEAP was sure (score above 0.9) in 68%. Where both were,
body centres a median 7.2 px apart (5.7% of the mouse's length; 95th percentile 20.8 px); same zone in 96.8% of
frames. With SLEAP's points at a 0.6 cut-off: closed-arm time 137.0 s vs 136.1 s; closed entries 13 vs 13; open
entries 15 vs 16; open-arm time 100.1 s vs 112.2 s; centre time 62.9 s vs 50.4 s (the same direction as the
DeepLabCut comparison above).

**Reproduce.** `uv run python eval/tools/movement_epm.py [--reuse]`.

Source: `eval/results/movement_epm/summary.json`.

### 2b. BehaviorDEPOT demo 3, against their DeepLabCut and their zones

**Data.** BehaviorDEPOT demo data (Gabriel et al. 2022, eLife 11:e74314; GitHub `DeNardoLab/BehaviorDEPOT`,
GPL-3.0, evaluation only): a tethered mouse on a plus maze turned 45 degrees, seen at an angle, 8.3 min, 60 fps.

**Protocol.** Vole used BehaviorDEPOT's own five zone outlines. Their stored calibration (23 px/cm) was wrong
for this video, and with it Vole found the mouse on 6.6% of frames; the scale was taken from the mouse instead
(9.25 px/cm).

**Results.** Mouse found on 97.9% of frames. Body centre a median 0.47 cm from the DeepLabCut point their rule
reads (95th percentile 1.25 cm). Same zone on 98.7% of the 458.8 s both place. With the body centre and no entry
depth (their convention): open-arm time 276.9 s vs 263.7 s, closed 153.8 s vs 157.2 s, centre 59.8 s vs 49.6 s.
Entries depend on the counting convention far more than on tracking: theirs count every crossing (46 open,
36 closed); their DeepLabCut point through Vole's rule gives 25 and 22; Vole 20 and 18 (no entry depth).

**Reproduce.** `uv run python eval/tools/bd_epm.py` (about 1 min).

Source: `eval/results/bd_epm/summary.json`, `docs/notes/behaviordepot-demos-object-tmaze-plus-maze.md`.

## 3. The author's lab videos (not public; blind AI labels)

Three plus-maze, three Y-maze and three tail-suspension videos from the author's lab were used during
development. No person has scored them. They were checked against blind labels made by an AI model that saw
pictures without any tracking drawn. These results are not a person's validation.

- **Plus maze (zone of the body centre).** Mouse found in 99.6-100% of the 5-minute window. The labeller could
  judge 104 frames and agreed with Vole on 104 of 104; 76 frames were labelled "on a line" and not scored. The
  first 3 s of each video (maze empty) gave no position on any of the 90 frames.
- **Y-maze (arm of the body centre).** One picture per second, 480 per video. Agreement on 1,368 of 1,391
  judgeable pictures (98.3% pooled; bar 98%). Per video 99.1%, 98.2% and 97.7%: the last is under the bar. Every
  disagreement was within 3 cm of a zone edge.
- **Tail suspension (immobility).** 179 random 4-second strips of single mice. Threshold chosen on two videos and
  tested on the third: agreement 88.1%, 90.0% and 86.7% (kappa 0.76, 0.80, 0.74; session 33, frames repeated by the
  camera left out; before: 86.4%, 90.0%, 85.0%). Mice found in 97.9-100% of
  each window. Each mouse has its own start (mice are hung one after another), so no mouse has a full 6 minutes.

**Caveats.** AI labels on still pictures or short strips are not a person watching the video. The tail-suspension
threshold was chosen on these three videos (the held-out figures above are the fair ones); another set-up needs
its own check. Distances on these videos rest on assumed maze sizes.

**Reproduce.** `uv run python eval/tools/epm_real.py`, `uv run python eval/tools/ymaze_real.py`,
`uv run python eval/tools/tst_real.py`; blind checks `eval/tools/blind_zone_check.py`,
`eval/tools/blind_arm_sequence.py make|score`, `eval/tools/blind_immobility.py make|score`. These need the
private videos.

Source: `eval/results/epm_real/blind/report.json`, `eval/results/ymaze_real/blind_report.json`,
`eval/results/tst_real/blind/report.json`, `eval/results/tst_real/summary.json`,
`docs/notes/tail-suspension-each-mouse-has-its-own-start.md`.

## 4. Nose, tail base and heading from the outline

**Data.** DeepLabCut open-field labels (Mathis et al. 2018, Zenodo record 4008504, zenodo.org/records/4008504,
CC BY 4.0): 570 usable hand-labelled frames.

**Protocol.** Each frame analysed alone by Vole's outline-based estimate (no pose model), compared with the
person's nose and tail-base labels.

**Results.** Mouse found on 100% of frames. Nose error (where head and tail are the right way round): median
3.3% of body length (about 3.9 px), 90th percentile 9.4%. Tail base median 4.3%. Heading median 2.3°. Head and
tail the wrong way round on 1.9% of single frames (bar 0.5%: **missed**); see section 1 for whole videos.

**Reproduce.** `uv run python eval/spikes/nose_feasibility/run.py` (needs `eval/data/dlc-openfield/`).

Source: `eval/results/nose_feasibility.json`.

## 5. Forced swim test: immobility against four people

**Data.** Sturman et al. 2020 forced-swim videos (top view, one beaker; CC BY 4.0, Zenodo 3608658) and the
floating bouts of four raters (DLCAnalyzer repository, GPL-3.0, evaluation only). 10 videos. A rater whose marks
did not span the test was left out of that video (2 cases).

**Protocol.** One compartment around the beaker; immobility from the share of the outline changing per second.
The threshold was chosen leaving each video out (1.75 or 2.0); every figure is on a video its threshold never saw.

**Results.**

| | Software vs people's mean | Each person vs the other three |
|---|---|---|
| Floating time, mean absolute error | 20.1 s (mean bias -0.1 s, largest 36.1 s, r = 0.942) | 29.0 s (largest 91.4 s) |
| Seconds agreeing with the majority | 92.6% | 89.2% |
| Last 4 minutes, mean absolute error | 15.8 s (bias +2.6 s, largest 33.6 s, r = 0.944) | 24.9 s |
| Last 4 minutes, seconds agreeing | 90.8% | not recorded |

Mouse found in 100% of every window. The software's majority is of four people, a person's of three.

**Version 3 (session 33): the motion inside the mouse with its drift taken out** (`flow_residual`, threshold 0.225,
chosen in every held-out fold):

| | Software vs people's mean | Each person vs the other three |
|---|---|---|
| Floating time, mean absolute error | 10.4 s (mean bias -1.0 s, largest 20.3 s, r = 0.987) | 29.0 s (largest 91.4 s) |
| Seconds agreeing with the majority | 93.8% | 89.2% |
| Last 4 minutes, mean absolute error | 9.9 s (bias +1.2 s, largest 19.4 s, r = 0.979) | 24.9 s |
| Last 4 minutes, seconds agreeing | 92.0% | not recorded |

Source `eval/results/fst_sturman/summary_flow_residual.json`.

**Caveats.** One set-up (Sturman's beakers, top view, 25 fps). The threshold (0.225) is not tail suspension's (0.30)
and the error rises fast either side of it (15 s at 0.20 or 0.25); every other set-up needs its own check (the
Validate step suggests one from the user's scoring).

**Reproduce.** `uv run python eval/tools/fst_sturman.py [--reuse]` (about 6 min; the shipped rule;
`--signal changed_share` gives the table of version 2).

Source: `eval/results/fst_sturman/summary.json`, `docs/notes/forced-swim-against-four-people.md`.

## 5b. Tail suspension: immobility against a person (iMOSS)

**Data.** iMOSS (Ye et al. 2026, Frontiers in Behavioral Neuroscience; github.com/addy9908/iMOSS, release V1.0.0,
MIT; evaluation only): 4 side-view videos (1920x1080, 30 fps), 16 male C57BL/6J mice, four per video in
compartments, hung together when a shelf is pulled away, tails in a climbing tube, 8 saline and 8 imipramine. One
person's total immobile time for all 16 mice (0 to 193 s) and their frame-by-frame scoring for 4 (M05-M08). A load
cell under each mouse (80 Hz); its scoring (iMOSS-AS, re-implemented here) matches the person's totals with mean
absolute error 3.4 s (r = 0.999), as the paper reports.

**Protocol.** The person's compartment boxes; the compartment tracker unchanged; immobility measured over the
person's 6-minute window (the sensor's automatic start for the 12 mice without frame-by-frame scoring: 0.3 s after
the person's on the four that have it). Threshold either the shipped 3.5 (chosen in session 6 on the author's lab
videos, never on these) or chosen on three videos and tested on the fourth.

**Results.**

| | Immobile time per mouse against the person (16 mice) |
|---|---|
| Shipped threshold 3.5 | r = 0.942, bias -5.0 s, limits -52 to +42 s, mean abs. error 15.9 s, largest 55 s |
| Threshold chosen on the other videos (3.5, 4.0, 3.5, 3.5) | r = 0.909, bias -2.1 s, limits -60 to +55 s, mean abs. error 17.5 s, largest 86 s |
| The force sensor (iMOSS-AS) | r = 0.999, bias +3.0 s, limits -4 to +10 s, mean abs. error 3.4 s |
| Shape signal (swing taken out by a shift) / frames 0.2 s apart, held out | r = 0.80 / 0.74, mean abs. error 27.0 / 31.9 s |

Seconds agreeing with the person on the 4 mice scored frame by frame: 91.7% at 3.5. The disagreements sit on both
sides of the threshold: seconds only Vole calls immobile have a signal around 2.8 (small real movements: the sensor
calls 72% and 82% of them mobile on M06 and M07; on M05 it sides with Vole) and seconds only the person calls immobile around 4.1-4.4
(the passive swing; the sensor calls 65-92% of them immobile). One imipramine mouse (M07) is 59 s too immobile.

**Frame rate.** The same videos with every other frame dropped (15 fps): before session 33, 17.9 s more immobile
per mouse on average (3 to 54 s); with the signal tail suspension now uses (frames about 1/30 s apart, slower videos
scaled), 3.4 s on average, largest 13 s; 2 of 16 mice move more than 2 percentage points. At 30 fps every number
above is unchanged.

**Two people against each other (another lab).** TST Score Helper (Triplett et al. 2026, eNeuro, CC BY 4.0)
publishes two people's frame-by-frame scoring of two trials: 91.9% and 93.9% of seconds agree (kappa 0.84 and 0.63),
totals 11.4 and 5.3 s apart; the paper reports two scorers on 109 trials with limits of agreement -30 to +39 s. So
Vole's seconds agree with the iMOSS person about as well as two people agree with each other, but its totals spread
about 1.6 times as wide. Different labs and mice: a guide, not the bar of the plan.

**Tried and not better (session 33).** Lining the previous outline up by shift and rotation before comparing, filled
holes, the body without tail and tube, limbs alone, area change: held out mean abs. error 17.0 to 36.3 s against
16.5 s for the outline as shipped (same frames, threshold chosen on the other videos); brightness change inside the
mouse 15.6 s. Source `eval/results/tst_imoss/t1_t2.json`, `features_analysis.json`.

**The signal tail suspension uses since version 4 (session 33).** Measured first in an experiment: The motion inside the mouse (optical flow) after
subtracting its rigid swing: held out by video r = 0.976, mean abs. error 10.9 s, limits -31 to +29 s, 96.5% of
seconds (kappa 0.90) on the 4 frame-scored mice; on the same frames the shipped signal gives r = 0.94, 14.4 s, -46 to
+48 s, 91.7%. On the author's blind strips (section 5): 89.8%, 93.3%, 95.0% held out against 88.1%, 90.0%, 86.7%.
At 15 fps it reads 6 s more immobile per mouse than at 30 fps. Source `eval/results/tst_imoss/outside_review.json`.
In the tracker (crop around the mouse, slower videos scaled by (gap x 30)^0.2; its values run higher, threshold 0.30),
held out by video: r = 0.988, bias +1.1 s, limits -20.6 to +22.9 s, mean abs. error 8.2 s, largest 27 s; at 0.30, 97.4%
of seconds (kappa 0.90). On the author's blind strips the threshold chosen here (0.30) gives 91.6% (kappa 0.83). At
15 fps: within 2.0 s per mouse of 30 fps on average (1 of 16 mice over 2 points). Source
`eval/results/tst_imoss/summary_flow_residual.json`.

**Vole's own start (version 5).** Until version 4 the start (present 5 s) opened every window at 0 s, because the
mice sit on the shelf before it is pulled away. Since version 5 it is the release: within 0.9 s of the load cell's
start on 14 of 16 mice (median 0.73 s early); the 2 others keep the old start (6.6 and 9.5 s early). Immobile time in
Vole's own window against the person, at 0.30: mean abs. error 8.2 s, bias +0.6 s, r 0.987 (with the old start 9.5 s,
bias +4.3 s).

**What "held out" covers here.** Only the threshold was chosen without the mouse it is judged on. The *signal*
(motion inside the mouse less its rigid swing) was picked after comparing many signals on these same 16 mice, so the 8.2 s
is likely kinder than the error on a new lab's videos. What supports the signal from outside these mice: the author's
blind strips (91.6% at the threshold chosen here), and forced swim, where the same signal halved the error against four
people (section 5). The plan's bar, no further off than a second person, could not be tested: nobody else scored these
videos.

**Caveats.** One person, one lab, 16 mice; no second person on these videos. The results above the last paragraph
use the person's window. A 6-minute window is 360 s, so the limits of agreement are about ±16 percentage points (DBscorer
reports -7 to +18 points on its own data).

**Reproduce.** `uv run --with openpyxl python eval/tools/tst_imoss.py prepare`, then `track` (about 3 min per
video) and `score [--signal NAME]` (needs `eval/data/imoss/`, 1.4 GB).

Source: `eval/results/tst_imoss/`, `docs/notes/tail-suspension-against-a-person-and-a-sensor.md`.

## 6. Freezing against a person

**Data.** BehaviorDEPOT demo videos 1 and 2 (Gabriel et al. 2022, GPL-3.0, evaluation only): a conditioning
chamber with a grid floor (50 fps, 2 min) and a mouse with a head implant and cable (30 fps webcam, 2 min). One
person's frame-by-frame freezing scoring per video (20 bouts, 27.4 s; 27 bouts, 45.1 s).

**Protocol.** Freezing from the share of the outline changing between frames 0.2 s apart, averaged over 1 s,
under a threshold for at least 1 s. Threshold chosen on the other video.

**Results (held out).**

| | Demo 1 (threshold 0.95, from demo 2) | Demo 2 (threshold 0.8, from demo 1) |
|---|---|---|
| Seconds agreeing | 88.3% | 85.0% |
| Frames agreeing / kappa | 86.8% / 0.67 | 84.4% / 0.65 |
| Freezing time, software vs person | 37.4 s vs 27.4 s (+10.0 s) | 35.7 s vs 45.1 s (-9.4 s) |
| Freezing bouts, software vs person | 17 vs 20 | 11 vs 27 |

The shipped threshold (0.9) lies between the two and was chosen with both videos, so its own figures
(+6.9 s, -3.6 s) are too kind. Short freezes are often joined or missed. The earlier rule (consecutive frames,
threshold 0.5) found no freezing at all on either video.

**Caveats.** Two videos, one person each: no person-against-person baseline exists for these videos.

**Reproduce.** `uv run python eval/tools/bd_freezing.py [--reuse]` (about 2 min).

Source: `eval/results/bd_freezing/summary.json`, `docs/notes/freezing-needs-frames-a-fixed-time-apart.md`.

## 7. Light/dark box

**Data.** OpenBehavior video repository, "Pennington_mouse_light dark box_exploration_01", donated by Zachary
Pennington and Denise Cai (CC BY 4.0): four boxes in one 320 x 180 picture, 25 fps, 12 min, black mice, the dark
compartment uncovered.

**Protocol.** Each box analysed alone with its own outline (measured by eye; scale assumed). 40 random moments per
box labelled blind by an AI model from crops without marks, before the tracker ran (light, dark, or "on the
line").

**Results.** Right compartment at 147 of 149 clearly placed moments (98.7%; boxes C and D 75 of 75). Mouse found
in 95-99% of each window. In one box a fold of the floor cloth changed mid-test and was followed instead of the
mouse; a tracker fix (follow a much stronger moving region over a still faint spot) raised that box from 35 to 38
of 39.

**Caveats.** AI labels, not a person. The latency to the dark side means nothing on this recording (the mice start
in the dark half). The fix was made after seeing this video.

**Reproduce.** `uv run python eval/tools/ldb_openbehavior.py run|sheets|score` (about 1 min).

Source: `eval/results/ldb_openbehavior/score.json`, `eval/results/ldb_openbehavior/summary.json`,
`docs/notes/light-dark-box-first-real-video.md`.

## 8. Y-maze spontaneous alternation

**Data.** The three Y-maze videos from the author's lab (not public). No public Y-maze video with a person's
scoring was found.

**Protocol.** Every place where the body centre crosses into an arm was shown as 8 full-resolution pictures; AI
labellers (one per video, no tracking drawn) said whether all four paws went past the line. Several entry rules
were then compared with these labels.

**Results.** Alternation depends strongly on the entry rule: 33-38% when the body centre crossing the line counts
as an entry, 57-71% with the default rule (85% of the body outline in the arm, the convention of ANY-maze's Y-maze
guide). The default had the fewest differences from the four-paw labels (13 over the three videos, against 18-51
for other rules), but with three videos and one labeller each that is not distinguishable from 1-4 cm entry
depths. The labels count more returns into the same arm, so their alternation is lower (56, 52, 41% against
57, 71, 58%).

**Status.** **Not validated against a person.** The application says so on its Results step and exports
alternation under four named conventions.

**Reproduce.** `uv run python eval/tools/ymaze_real.py`; `uv run python eval/tools/dense_arm_entries.py` (needs the
private videos).

Source: `eval/results/ymaze_real/dense/report.json`, `eval/results/ymaze_real/summary.json`,
`docs/notes/y-maze-alternation-depends-on-the-entry-rule.md`.

## 9. T-maze

**Data.** BehaviorDEPOT demo 5 (Gabriel et al. 2022, GPL-3.0, evaluation only): a tethered mouse, 7.4 min, twelve
runs, lifted to a home cage between runs.

**Protocol.** Trials taken from DeepLabCut's runs in the maze; the goal arm entered first, by Vole's rule (85% of
the body outline in the arm) and from their DeepLabCut point.

**Results.** First choice the same on 9 of 12 trials. The other three are half-entries near the junction that a
single DeepLabCut point counts and Vole's rule does not. The arms must be drawn out to the far wall's foot (drawn
tighter: 6 of 8 trials agreed, 4 without a choice). Doors the experimenter moves were found as the animal while
the mouse was out of the maze (about 130 s).

**Caveats.** Another tool, not a person. One video.

**Reproduce.** `uv run python eval/tools/bd_tmaze.py` (about 1.5 min).

Source: `eval/results/bd_tmaze/summary.json`, `docs/notes/behaviordepot-demos-object-tmaze-plus-maze.md`.

## 10. Novel object exploration

**Data.** BehaviorDEPOT demo 6 (Gabriel et al. 2022, GPL-3.0, evaluation only): 10 min, 1080p, one object, a lab
the general pose model never saw.

**Protocol.** Vole's exploration rule (nose within 2 cm, head pointing at the object, not on it) applied to Vole's
pose-model nose, Vole's outline nose and their DeepLabCut nose. Scale taken from the mouse (9 cm nose to tail
base, assumed).

**Results (shipped general model, run of 2026-12-23).** Nose a median 0.22 cm from DeepLabCut's (90th percentile
0.34 cm; near the object 0.24 cm); outline nose 0.36 cm. Exploration 42.6 s from the pose model, 35.6 s from the
outline, 42.2 s from DeepLabCut; moment kappa 0.92 (pose model) and 0.82 (outline). Changing the scale by ±15%
moved exploration by 1 to 3 s on both sides alike. The nose was not seen for 3.5 s of the 10 minutes.

Until 0.1.2 these times were all 5% shorter (40.6 and 40.3 s): exploration was counted in frames of equal length, and this
video's frames are not equal (32 ms, one in ten 48 ms). Both sides had the same fault, so the agreement hid it.

**Caveats.** Another tool, not a person. No openly licensed video of novel object, object location,
three-chamber or hole-board with a person's scoring was found.

**Reproduce.** `uv run python eval/tools/bd_object.py` (about 3 min).

Source: `eval/results/bd_object/summary.json`, `docs/PARITY.md` (section 10).

## 11. The general pose model

**What it is.** Vole ships one general top-view mouse model with 11 points (nose, head midpoint, neck, ears,
centre, mid-sides, hips, tail base). It was trained on 22,509 mice from 19 sources, including
SuperAnimal-TopViewMouse-5K and MARS, which are licensed for **non-commercial use only**. The model is therefore
for non-commercial use only; its card says so and credits every source.

**How its error is known.** Because nothing was held out of the shipped model, its error on unseen labs cannot be
measured directly. The numbers below come from a **comparison model trained the same way without the test labs**,
as the model card states. On the two labs that comparison model never saw: nose 3.3 and 7.3 px (6.3% and 5.3% of
the animal's length), all kept points 5.9 and 13.7 px.

### 11a. Labs the model never saw, against SuperAnimal-TopViewMouse

**Data.** Hand-labelled frames from Labouesse et al. 2022 (Zenodo 6448595, CC BY 4.0), the Parenting adult set
(Zenodo 5851109), and SLEAP's `mice_hc` (Pereira et al. 2022; no licence stated, evaluation only).

**Protocol.** Mean error in pixels against people's labels. SuperAnimal-TopViewMouse (HRNet-w32) run in an
evaluation environment, both with its own detector (how users run it) and on the same boxes as Vole.

| Lab (mouse length) | Point | Vole comparison model | SuperAnimal, same boxes | SuperAnimal, own detector |
|---|---|---|---|---|
| Labouesse | nose / ears / tail base | 3.3 / 4.0 / 3.0 | 4.2 / 4.6 / 3.8 | 5.6 / 5.9 / 5.5 |
| Parenting adult | nose / ears / tail base | 7.3 / 10.0 / 9.8 | 9.9 / 10.4 / 10.2 | 9.5 / 9.4 / 12.8 |
| `mice_hc` (about 165 px) | nose / ears / tail base | 7.1 / 13.0 / 10.4 | 105 / 79-88 / 84 | finds 26 of 592 mice |

SuperAnimal's own detector misses 78 of 1,792 mice on Labouesse and 189 of 377 on Parenting; its errors there are
over the mice it found.

**Bar.** Vole at most SuperAnimal on nose, ears and tail base on every unseen lab. **Met on Labouesse and
`mice_hc`; on Parenting met for nose and tail base, missed for the ears** (10.0 px against 8.9-9.9). The
model is behind on two further labs (11b). The tail end (beyond the tail base) is lost by Vole's crop (two body lengths wide)
and is not offered.

### 11b. Zero-shot on DeepLabCut's open field and TriMouse

**Protocol.** The comparison model of 11a (trained without either lab) on all 1,066 hand-labelled pictures of the
DeepLabCut open field (Mathis et al. 2018) and the 112 pictures of three mice of TriMouse (Lauer et al. 2022), against
SuperAnimal's published figures with those labs held out.

| Lab | Vole, all points | SuperAnimal, published, held out | Vole: nose / ears / tail base |
|---|---|---|---|
| DeepLabCut open field | 9.2 px | 4.88 px | 4.7 / 13.9-14.3 / 4.1 |
| TriMouse (11 points) | 22.9 px | 9.01 px | 6.9 / 3.6-4.1 / 3.8 |

**Below on both.** Part of the gap is where labs put their points: the ears on the open field, and on TriMouse the
points along the back and tail (23 to 72 px), which the labs define differently and which Vole's crop cuts off at the
tail's end; nose and tail base are closer. An earlier network trained on two labs gave 14.1 px on the open field.
Corrected on 2026-12-23: this section used to say the gap had not been measured again, and left TriMouse out.

### 11c. Against people on held-out recordings

The three-lab model that preceded the shipped one, on held-out recordings of the Chan lab (Zenodo 4556331,
CC BY 4.0) against the person's labels: nose median 2.3% of the animal's length (4.1 px), 90th percentile 13%;
tail base median 2.0%; sure of the nose on 100% of frames.

**Reproduce.** `uv run --extra train python eval/tools/parity/bench_zero_shot.py --vole NAME=MODEL.onnx`;
`uv run python eval/tools/pose_on_labels.py MODEL.onnx PROJECT_DIR`. SuperAnimal, DeepLabCut and SLEAP run in
separate evaluation environments under `eval/envs/` (not in git).

Source: `eval/results/parity/zero_shot.json`, `eval/results/parity/dlc_openfield_zero_shot_without_dlc.json`,
`eval/results/pose/chan_heldout_general_3lab_nt.json`, `docs/PARITY.md` (sections 9-11).

### 11d. When the model is unsure, and adapting it without labels

- **Doubt on still pictures.** The model's own peak height ranks large errors (a head or tail-base point more
  than 0.15 of the length off) with area under the ROC curve 0.84-0.86 on three unseen labs. Flagging 10% of mice
  catches 44-53% of the large errors. That is below the bar ("most of the large errors") and below Lightning
  Pose's published figure, which was measured on video. Not measured on video (no labelled set has its videos).
- **Adapting to a lab without labels** (the model labels the lab's own pictures, keeps what it is sure of, trains
  3 minutes further): mean error of nose, ears and tail base 3.41 to 3.29 px on Labouesse and 8.33 to 7.18 px on
  Parenting, about what 10 hand-labelled frames give (3.31 and 7.06). It does not learn a lab's own body points.

Source: `eval/results/parity/doubt.json`, `eval/results/parity/adapt_labouesse.json`,
`eval/results/parity/adapt_parenting_adult.json`.

## 12. Pose models trained with few labelled frames

**Data.** Labouesse et al. 2022 (every fifth recording held out; 2,467 labelled test points) and Parenting adult
(5 of 25 recordings held out; 916 test points). People's labels.

**Protocol.** N labelled frames from the other recordings train each method with its documented defaults; the
same frames for all. Median error over all points (share of points within 10 px).

**Labouesse:**

| Frames | Vole from its general model | Vole from scratch | SuperAnimal fine-tuned | DeepLabCut, ImageNet start | SLEAP |
|---|---|---|---|---|---|
| 10 | **3.16** (0.79) | 3.30 (0.77) | 3.47 (0.76) | 4.84 (0.62) | 14.1 (0.34) |
| 25 | **3.22** (0.80) | 3.36 (0.79) | 3.37 (0.78) | 4.05 (0.68) | 16.3 (0.28) |
| 50 | **2.97** (0.81) | 2.99 (0.80) | 3.18 (0.80) | 3.40 (0.75) | 4.55 (0.64) |
| 100 | 2.85 (0.83) | **2.82** (0.82) | 3.04 (0.82) | 3.12 (0.77) | 7.80 (0.47) |
| 200 | 2.91 (0.83) | **2.70** (0.83) | 2.82 (0.83) | 3.01 (0.80) | 4.54 (0.66) |
| Training time | about 3 min | about 3 min | 13-19 min | 12-18 min | 2.5-3 h |

**Parenting adult** (SLEAP not run):

| Frames | Vole from its general model | Vole from scratch | SuperAnimal fine-tuned | DeepLabCut, ImageNet start |
|---|---|---|---|---|
| 10 | **8.49** (0.74) | 10.68 (0.62) | 9.21 (0.71) | 19.37 (0.41) |
| 25 | **8.29** (0.73) | 9.63 (0.68) | 8.60 (0.73) | 12.37 (0.57) |
| 50 | **8.19** (0.75) | 9.18 (0.69) | 8.43 (0.73) | 9.70 (0.65) |
| 100 | 8.37 (0.76) | 8.67 (0.73) | **8.07** (0.75) | 10.13 (0.67) |
| 200 | 7.92 (0.78) | 8.13 (0.75) | 7.74 (0.76) | **7.64** (0.73) |

**Bar** (Vole at most DeepLabCut's best start and SLEAP at every size): **met at 10-50 frames on both labs; missed
narrowly above** (Labouesse at 200 frames 0.09 px behind SuperAnimal fine-tuned from the general model, though
ahead from scratch; Parenting 0.2-0.3 px behind at 100 and 200). Lightning Pose was not run. SLEAP was run with
its default single-animal settings on full frames on Windows; this is our installation, not necessarily its best.
The "general model" start here is the comparison model of section 11, not the shipped one.

**Reproduce.** `uv run --extra train python eval/tools/parity/bench_few_labels.py [--set labouesse|parenting_adult]
[--n 10,25,50,100,200]`.

Source: `eval/results/parity/few_labels_labouesse.json`, `eval/results/parity/few_labels_parenting_adult.json`,
`docs/PARITY.md` (sections 10-11).

### 12a. Two mice, the author's lab: Vole, DeepLabCut and SLEAP on the same frames

**Data.** Three 5-minute videos of two black mice in an open field from the author's lab (not public). Nose, ears
and tail base of both mice labelled on 84 frames by an AI model, then corrected and validated by the author in a
label editor; only the 44 frames the author validated are used: 24 to train (none from the third video), 20 held
out (8 with the mice touching or within a body length). Six slips found after validation were corrected.

**Protocol.** Each tool trained with its documented defaults on the same 24 frames, except where a default broke
with so few frames (listed below); prebuilt models run without training. Held-out mice paired with each tool's
mice by the smallest mean distance; a mouse over half a body length away is missed. "Within 5 px" counts every
labelled point (12.4 px per cm), so points not given count against a tool.

| Approach | Median error (px) | Within 5 px | Mice missed (of 40) | Both mice found, whole videos | Swap proxy per min | Training time |
|---|---|---|---|---|---|---|
| Vole, taught on the 24 frames | **1.81** | **96%** | 0 | 99.9% | 1.5 | 2.6 min |
| Vole, general model (no labels) | 2.50 | 85% | 0 | 99.9% | 1.0 | none |
| SLEAP 0.3.5 (sleap-nn), top-down | 2.51 | 76% | 1 | 90.3% | 5.0 | 74 min |
| DeepLabCut 3.0.2, SuperAnimal-TopViewMouse (no labels) | 2.93 | 62% | 11 | 62.6% | no identities | none |
| DeepLabCut 3.0.2, multi-animal, trained | 3.85 | 44% | 14 | 64.6% | 16.3 | 5.1 min |

On the third video, which no training frame came from (4 frames, a sign only): Vole taught 1.7 px, general 2.5,
SLEAP 3.2, DeepLabCut trained 3.9.

**Defaults changed.** SLEAP's early stopping checks itself on 10% of the training frames (two here) and kept an
untrained instance network, so that network was trained a fixed 60 epochs. DeepLabCut's ellipse tracker linked no
detections with four points per mouse, so its box tracker was used; its "best snapshot", chosen on the test frames
(here the held-out frames), was switched off. SuperAnimal's -1 placeholders for animals not found are read as
missing. Whole-video measures have no truth: they describe behaviour, not accuracy.

**Caveats.** Made by Vole's maintainer; the labels are the author's validation of AI labels, one person; 20
held-out frames, one lab, one set-up. Every tool could be tuned further.

**Reproduce.** `eval/tools/si_compare/` (each script's docstring; needs the private videos and the DeepLabCut and
SLEAP installations in `eval/envs/`).

Source: `eval/results/si_compare/comparison.json`, `eval/results/si_compare/labels.json`,
`eval/results/si_compare/label_corrections.json`, `docs/notes/comparing-pose-tools-needs-each-tools-traps-checked.md`.

## 13. Several mice sharing an arena: names and contacts

**What is measured.** Vole follows two to four mice. Wherever names could have been exchanged (a "contact"), it
either decides the names itself or lists the contact for the user to check. The hard bar: **no name change may go
unlisted.** The second measure is the review burden: the share of contacts listed.

### 13a. UDMT: three and five look-alike black mice

**Data.** UDMT videos and manual annotations (Zenodo records 14580256 and 20355567, CC BY 4.0): three unmarked
black mice on bedding, 7 min at 67 fps, a person's box and identity every 4.5 s; and five mice, 8 min.

**Protocol.** Vole's tracking with and without learned identity (a network that learns each animal's look from
the video and may decide contacts only after passing an exam it was not trained on). Judged against the person's
names.

**Results, three mice (117 contacts):**

| Setting | Contacts listed | Unlisted name changes | Person's frames with all names right |
|---|---|---|---|
| Tracking alone | 51 (44%) | 0 | 46 of 94 |
| Learned identity on a graphics card, names pooled over the whole video | **0** | **0** | **94 of 94** |
| Learned identity on the processor, with the learned splitter (as installed) | 6 | 0 | 72 of 94 |

Mice found in 99.9-100% of frames (99.3-99.5% before 2026-12-03, when frames with a faint change outside the floor beside a mouse stopped being thrown away whole). Every contact decision the person's frames can judge was right (11 of 11).

**Results, five mice (177 contacts):** learned identity could not learn the mice apart (silhouette 0.35, below its
threshold) and was not used; 101 of 177 contacts listed (57%), no unlisted name change.

**Caveats.** One video of three mice; some rules were set on this same video. No second real video of 2-4
look-alike mice with a person's names was found. On the processor, learning the look takes about 15 minutes per
7-minute video.

**Reproduce.** `uv run --extra train python eval/tools/udmt_real.py [--identity auto|off] [--reuse]` (needs
`eval/data/udmt/`).

Source: `eval/results/udmt/mice_3_off.json`, `eval/results/udmt/mice_3_auto_p6.json`,
`eval/results/udmt/mice_3_auto_split_pool_cpu.json`, `eval/results/udmt/mice_5_auto.json`, `eval/results/udmt/mice_3_auto_s30.json` (graphics card, 2026-12-03), `docs/TOUCHING.md`.

### 13b. `movement` test data: Aeon arena and an octagon

**Data.** `movement` test data (CC BY 4.0): three mice in Project Aeon's arena, 12 s, SLEAP centroids proofread by
a person; two mice in a dim octagon, 3 min, SLEAP tracking (not proofread).

**Results.** Aeon: found 100%, centre a median 4.1 mm from the person-proofread position; one exchange while all
three huddled, listed (3 of 3 contacts listed); no unlisted change. Octagon: found 98.4%, centres a median 14.7 mm
from SLEAP's (Vole's outline sits on a grey-lit mouse's dark underside); 12 name changes against SLEAP, all at
listed contacts; 11 of 18 contacts listed. Neither clip is long enough for a swap rate.

**Reproduce.** `uv run python eval/tools/multi_real.py [--clip aeon|octagon] [--reuse]`.

Source: `eval/results/multi_real/aeon.json`, `eval/results/multi_real/octagon.json`.

## 14. A black and a white mouse together

**Data.** DAMM tracking sets (Kaul et al. 2024, Hugging Face `gauravkaul/DAMM_mouse_detection`, CC BY 4.0): short
clips with a person's outline and name on every frame. Four clips pair a darker and a lighter mouse.

**Protocol.** Vole with the setting for "some mice darker and some lighter than the floor"; floors drawn by eye;
learned identity off.

**Results:**

| Clip (judged length) | Found | Names right | Contacts listed | Unlisted name changes |
|---|---|---|---|---|
| Home cage (49 s) | 94% | 90% | 0 of 13 | 0 |
| Operant chamber (14 s) | 91% | 87% | 0 of 1 | 0 |
| CalMS21 resident-intruder cage (65 s) | 87% | 88% | 3 of 12 | 0 |
| Infrared cage (37 s) | 75% | 73% | 5 of 6 | 0 |

"Names right" counts found frames within half a body length of the right mouse, so it falls with position misses
too. A white mouse on white bedding under infrared hardly differs in grey (the infrared clip).

**Positions while touching.** On these clips a mouse touching the other is found on 91-96% of frames (apart:
87-99%); body-centre error while touching is 0.84-1.6 times the error when apart (bar 1.5: met on three of four
clips, missed on the home cage). On UDMT's three mice, centre error while touching is a median 3.5% of a body
length (95th percentile 11.2%) with the learned splitter, against 4.6% (15.2%) without.

**Reproduce.** `uv run --extra train python eval/tools/damm_real.py [--clip NAME|all] [--reuse]`;
`uv run python eval/tools/touching_positions.py [--clip NAME|all]`.

Source: `eval/results/damm/homecage_off_auto.json`, `operant_off_auto.json`, `calms21_off_auto.json`,
`infrared_off_auto.json` (all in `eval/results/damm/`; rerun 2026-12-03 as `*_off_auto_s30.json`), `eval/results/touching/positions_*.json`,
`docs/TOUCHING.md`, `docs/notes/black-and-white-mice-need-both-sides-of-the-floor.md`.

## 15. White mice on white bedding: the learned finder

**Problem.** Vole normally finds an animal by its difference from the empty arena. Three white mice on white
bedding (a DAMM clip filmed with a phone) were found on 0% of frames that way.

**What was built.** A small network (2.1 M weights) that says per pixel how likely it is a mouse's body, trained
on DAMM's outlined pictures (CC BY 4.0). For each video, Vole tries both ways on 30 frames and uses the learned
finder only when brightness clearly fails ("auto", the default).

**Results** (a check model with this set-up, the Golden lab and CalMS21's cage left out of training):

- DAMM white mice on white bedding, one clip, 5.8 s judged by a person: **found 84% of the person's mouse-frames**
  (brightness: 0%), body centre 95th percentile 15% of a body length, names right 95%, no unlisted name change.
  Bar: 80% found, 95th percentile at most 25%: **met, on little evidence.** The shipped model was trained on this
  set-up, so its 100% there is not a fair test.
- Pictures from held-out sets: white-on-white 41% and 62% of mice found (two cameras), other held-out sets 89-100%.
- **CalMS21 white intruder on light bedding: bar not met.** "Auto" keeps brightness there; forced, the learned finder
  finds the intruder less (74% against 87%).
- DAMM infrared pair: forced, the learned finder would be better (found 80% against 75%, names 90% against 73%),
  but "auto" keeps brightness.
- **Nothing that worked changed.** On 64 distinct real videos (Sturman's 44, the author's six, BehaviorDEPOT, DAMM's
  single-mouse clips and pairs, UDMT) "auto" chose brightness on all but the white mice; the recorded summaries
  of Sturman's open field and plus maze, forced swim, freezing, T-maze and plus maze were identical number for
  number.
- **Rigs that look like a hand on every frame.** On the Bohacek lab's diazepam open field (walls hugging the
  floor, the mouse reflected in them) Vole found the mouse on 0% of frames with default settings. It now narrows
  the band it watches for hands on such rigs without a setting: the mouse was found on every one of 40 sampled
  frames on each of 8 videos. Sampled frames only, not whole tracking.

**Reproduce.** `uv run --extra train python eval/tools/damm_real.py --clip white3`; `uv run python
eval/tools/finder_damm.py check MODEL.onnx`; `uv run python eval/tools/finder_choices.py DIR` (which way each
video was found).

Source: `eval/results/damm/white3_off_heldout_final.json`, `eval/results/finder/check_mouse_finder_heldout_fast24.json`,
`eval/results/finder/choices.json`, `eval/results/finder/clips_auto.json`, `docs/PARITY.md` (section 15),
`docs/notes/a-learned-finder-for-mice-the-floor-hides.md`.

## 16. Named behaviours: rules and classifiers against three raters

**Data.** Sturman et al. 2020: 20 open-field videos and 5 plus-maze videos scored by three raters (videos
CC BY 4.0; labels GPL-3.0, evaluation only).

**Protocol.** Thresholds (rules) and classifiers (gradient-boosted trees on windowed features) chosen leaving each
video out, so every figure is on a video never used for its choice. "People" is each rater against each other
rater. Kappa is moment by moment; ICC is absolute agreement of per-video seconds.

**Rules (no training):**

| Rule (videos) | Kappa, software / people | Seconds ICC, software / people |
|---|---|---|
| Head dip (plus maze, 5) | 0.61 / 0.76 | 0.87-0.96 / 0.82-0.94 |
| Grooming (plus maze, 5) | 0.78 / 0.87 | 0.98-0.99 / 0.98-0.995 |
| Rearing against the wall (open field, 20) | 0.66 / 0.87 | 0.39-0.65 / 0.80-0.94 |
| Grooming (open field, 20) | 0.33 / 0.68 | about 0 / 0.64-0.81 |
| Stretch-attend, Holly et al.'s published rule (plus maze, 5) | 0.22 / 0.48 | 0.07-0.28 / 0.38-0.74 |

Rules give head-dip and plus-maze grooming seconds per video as close to people as people are to each other; bout
counts from rules are too high.

**Classifiers trained on the lab's own videos (outline features; with the general pose model's points in
brackets where measured):**

| Behaviour (videos) | Kappa, software / people | Seconds ICC, software / people |
|---|---|---|
| Supported rearing (open field, 20) | 0.85 (0.87) / 0.87 | 0.87-0.94 / 0.80-0.94 |
| Unsupported rearing (open field, 20) | 0.54 (0.61) / 0.70 | 0.79-0.89 (0.90-0.95) / 0.91-0.94 |
| Grooming (open field, 20) | 0.58 (0.60) / 0.68 | 0.40-0.64 / 0.64-0.81 |
| Head dip (plus maze, 5) | 0.66 (0.77) / 0.76 | 0.85-0.91 (0.91-0.97) / 0.82-0.94 |
| Grooming (plus maze, 5) | 0.84 (0.85) / 0.87 | 0.99 / 0.98-0.995 |
| Stretch (plus maze, 5) | 0.33 (0.27) / 0.48 | 0.27-0.60 / 0.38-0.74 |
| Rearing (plus maze, 5) | 0.22 (0.45) / 0.69 | 0.38-0.84 / 0.67-0.97 |

**At people's level:** supported rearing; head dips with pose points; plus-maze grooming seconds. **Below people:**
unsupported rearing, open-field grooming, stretches, plus-maze rearing (five videos are too few for rare
behaviours). For scale, Sturman et al.'s own rearing classifier agreed with the raters on 86 ± 3% of frames
(published; a different measure from kappa).

**Transfer between apparatus fails.** Rearing trained on the open field and judged on the plus maze (or the
reverse): kappa about 0. With a learned movement description and 20 labelled plus-maze bouts: 0.26 (people 0.69;
bar 0.59: **missed**). A classifier is a property of one set-up; the application asks users to score some of their
own videos and shows the held-out agreement.

**Reproduce.** `uv run python eval/tools/behaviour_sturman.py rules --test oft|epm`;
`uv run python eval/tools/behaviour_classify_sturman.py [--parts lovo,curve,transfer] [--source b1|pose]`
(about 40 min); transfer with the learned description `uv run python eval/tools/parity/transfer_sturman.py
--model MODEL.onnx`.

Source: `eval/results/behaviour_sturman/rules_epm.json`, `rules_oft.json`, `classify.json`,
`classify_lovo_pose.json` (in `eval/results/behaviour_sturman/`), `eval/results/parity/transfer_sturman.json`,
`docs/notes/behaviour-rules-against-three-raters.md`, `docs/notes/behaviour-classifiers-need-the-users-own-videos.md`,
`docs/notes/a-pretrained-movement-description-does-not-carry-rearing.md`.

### 16b. Beside JABS and SimBA, on the same points and labels

**Protocol.** Sturman's videos with the lab's own DeepLabCut points; the behaviour is what at least two of the three people
marked; every tool taught on the same videos and judged on the one left out. JABS 0.53.0 and SimBA 5.6.1 run by us at their
defaults. Every tool's probabilities get the same tidying (smoothing, threshold, joined gaps, shortest bout: one list of 216
combinations, chosen for each video on the others). Mean kappa with each person.

| Behaviour (videos) | Vole | Vole without the arena | JABS | SimBA, own layout / 8 points | People |
|---|---|---|---|---|---|
| Rearing against the wall (open field, 20) | 0.87 | 0.69 | 0.70 | 0.42 / 0.62 | 0.87 |
| Free rearing (open field, 20) | 0.49 | 0.41 | 0.44 | 0.25 / 0.35 | 0.70 |
| Grooming (open field, 20) | 0.53 | 0.50 | 0.49 | 0.27 / 0.44 | 0.68 |
| Head dip (plus maze, 5) | 0.77 | 0.48 | 0.60 | 0.21 / 0.47 | 0.76 |
| Stretch (plus maze, 5) | 0.31 | 0.29 | 0.18 | 0.12 / 0.14 | 0.48 |
| Rearing (plus maze, 5) | 0.33 | 0.26 | 0.37 | 0.06 / 0.16 | 0.69 |
| Grooming (plus maze, 5) | 0.84 | 0.82 | 0.84 | 0.62 / 0.78 | 0.87 |

**Vole's lead on wall rearing and head dips comes from knowing where the arena's edge is, not from a better classifier.** Without
it Vole is level with JABS on the first and behind on the second. JABS given the open field's four corners matches Vole (taught
on 16 videos, the same for both): wall rearing 0.87 against 0.89, free rearing 0.52 against 0.51, grooming 0.49 against 0.55.
JABS cannot be given a plus maze's edges this way, and SimBA's drawn regions were not tried. As the tools come, without the shared
tidying, JABS and SimBA are lower (JABS: free rearing 0.17, open-field grooming 0.14), because they leave threshold and smoothing to
the user.

**How sure.** Drawing the videos again (95% range), Vole minus JABS: wall rearing 0.16 (0.13 to 0.19), free rearing 0.04 (0.01 to
0.07), open-field grooming 0.04 (-0.03 to 0.10), head dips 0.17 (0.12 to 0.23), stretches 0.13 (0.05 to 0.21), plus-maze rearing
-0.04 (-0.16 to 0.15), plus-maze grooming 0.00. Vole without the arena minus JABS: wall rearing -0.01 (-0.04 to 0.02), head dips -0.13
(-0.26 to -0.02), stretches 0.10 (0.02 to 0.18).

**On CalMS21 the tools are close** (no arena; same tidying): mean F1 0.86 for Vole, 0.85 for JABS and 0.85 for SimBA; Vole minus JABS
0.004 (-0.010 to 0.014), minus SimBA 0.013 (0.001 to 0.044). Attack 0.80, 0.78 and 0.77; investigation 0.85 for all three. As they come:
0.85, 0.77 and 0.82. The tidying was chosen on the other test videos, so these are slightly kinder than 17a. It is chosen
by F1 there: attack is in only 5 of the 19 test videos, and choosing by the mean kappa per video, as first done, rewarded
marking nothing and showed a lead for Vole (attack 0.80, 0.67, 0.69) that was not real. An independent review found it.

**Limits.** We make Vole and ran the comparison. Vole's measures were developed on these Sturman videos. Five plus-maze videos: a tenth of
kappa on stretches and rears means little. JABS ran at its default window (0.44 s; Vole looks at up to 2 s) and has no place for 5 of the
13 points; SimBA's outlier correction was skipped. Someone who knows JABS or SimBA well may get more out of them.

**Reproduce.** `docs/BH-COMPARE.md`; `eval/tools/bh_compare/score.py TOOL`, `report.py`. Source: `eval/results/bh_compare/`.

## 17. Behaviours of pairs (CalMS21)

**Data.** CalMS21 task 1 (Sun et al. 2021, CaltechDATA record s0vdx-0k302, data.caltech.edu/records/s0vdx-0k302,
CC BY 4.0): a black resident and a white intruder, one expert's frame labels. 70 training videos and 19 test
videos with different animals.

### 17a. From the dataset's own pose points

**Protocol.** Classifiers trained exactly as the application trains them, judged once on the test set; frame F1
over all test videos joined (the dataset's rule).

| Behaviour | F1 | Precision / recall | Bouts matched | Published (LISBET model card) |
|---|---|---|---|---|
| Investigation | 0.849 | 0.82 / 0.88 | 775 of 1,068 | 0.84 |
| Mount | 0.924 | 0.92 / 0.93 | 163 of 195 | 0.90 |
| Attack | 0.765 | 0.87 / 0.68 | 138 of 258 | 0.75 |
| Mean | 0.846 | | | 0.83 |

Attack is level with the published figure in time, but only about half of the attack bouts are found: the chosen
smoothing drops short ones. Measured again on 2026-12-23 with the classifier as it has been since the session 22 review
(folds by recording, smoothing chosen inside them); the classifier before that gave attack 0.655 and a mean of 0.809.
Published figures were read from the LISBET model card and not rerun. JABS and SimBA on the same points: section 16b.

### 17b. From Vole's own tracking and pose model

**Protocol.** 10 of the 19 test videos (48 min), Vole's own tracking and the general pose model, same 5 folds by
video for both sources, against the expert. Names after a correct review of listed contacts are assumed.

| | From Vole's tracking | From the dataset's points |
|---|---|---|
| Investigation F1 | 0.732 | 0.877 |
| Investigation seconds per video, r / mean abs. difference | 0.93 / 26 s | 0.99 / 8 s |
| Mount F1 | 0.429 | 0.871 |
| One fixed nose rule, F1 | 0.63 | 0.77 |

**Below** the bar set before tuning. The biggest single loss is finding the white intruder on light bedding (found
as a small core, lost near the walls). Vole's nose lies inside the other mouse's outline on 15% of touching
moments; social nose measures now leave such moments out and report their time.

**Reproduce.** `uv run python eval/tools/calms21.py convert` then `check` (about 30 min);
`uv run --extra train python eval/tools/touching_calms21.py track` then `judge`.

Source: `eval/results/calms21/task1_pairs.json`, `eval/results/touching/calms21.json`,
`docs/notes/pair-classifiers-on-calms21.md`, `docs/TOUCHING.md`.

## 18. Patterns found without labels, movement syllables, motifs of a pair, posture and gait

These tools describe movement without being told what to look for. Their patterns are not named behaviours, and
the application presents them as exploratory.

### 18a. Agreement with people (Sturman open field)

**Data and protocol.** Sturman's 20 open-field videos, 11 body points, 119,495 moments inside the raters' span;
agreement with the raters' majority (supported rearing, unsupported rearing, grooming, none). keypoint-MoSeq 0.8.7
was run by us at three stickiness settings for comparison.

| | Median syllable | NMI with raters | AMI | Fits agree (ARI) |
|---|---|---|---|---|
| keypoint-MoSeq (three settings) | 0.52-2.76 s | 0.023-0.039 | 0.020-0.033 | 0.20-0.43 |
| Vole syllables (50 states) | 0.44 s | 0.061 | 0.049 | 0.42 |
| Vole window patterns (20) | n/a | 0.137 | not recorded | 0.51 |

Vole's syllables line up with the raters about 1.5-2 times as well as keypoint-MoSeq's and agree between fits as
well or better (bars met). Neither tool's syllables match named behaviours as well as Vole's window patterns;
those hold 49% of supported rearing at 61% precision, and no pattern captures unsupported rearing. Syllable
boundaries fall where the movement changes, but less sharply than keypoint-MoSeq's (peak 0.24 with 20 states
against 0.26): **bar not met.**

### 18b. Known drug effects and false alarms

**Data.** Bohacek lab open field after diazepam (Zenodo 11235915) and yohimbine (Zenodo 8188683), CC BY 4.0;
32 mice each, 8 per dose, first 10 minutes. No behaviour labels exist for these videos.

| Data and method | Main comparison: overall p | Patterns different (q < 0.05) | False alarms in 40 random splits of control mice |
|---|---|---|---|
| Diazepam, window patterns | saline vs 3 mg/kg: 0.055 | 0 | 0 |
| Diazepam, Vole syllables (20 states, the default) | 0.0085 | 4 | 0 |
| Diazepam, keypoint-MoSeq (three fits) | 0.018 / 0.0005 / 0.0005 | 6 / 5 / 2 | 1 / 0 / 1 |
| Yohimbine, Vole syllables (20 states), chosen on other data | vehicle vs 6 mg/kg: 0.0005; vs 3 mg/kg: 0.0005 | 13; 15 | 1 |

0.0005 is the smallest p 2,000 permutations can give. About 2 false alarms in 40 are expected by chance. The
20-state default was chosen on Sturman and diazepam and replicated on yohimbine. On diazepam the window patterns
missed the effect (p = 0.055), which the classic centre time shows (p = 0.039): **bar not met for them.** Points: Vole's pose model for
diazepam, the lab's own DeepLabCut points for yohimbine.

### 18c. Motifs of a pair (CalMS21)

19 held-out videos, the dataset's pose, against the expert: NMI 0.299 for the pair as one subject against 0.105
for one animal alone; fits agree (ARI) 0.77 against 0.44; mount F1 0.87 for the motifs mostly in mount taken
together (an upper bound); 1 false alarm in 40. **Bar met.** No open set with groups of pairs was found, so a group
effect on real pairs is not measured.

### 18d. Posture and gait

Posture measured from the lab's DeepLabCut points and from Vole's general pose model on Sturman's 20 open-field
videos, ICC per video: spine bend 0.85, stretch at rest 0.93, width 0.90, time stretched 0.83, time bunched 0.79,
bend while walking 0.67 (bar 0.8: four of six met). Stride from the sway of nose and hips during straight walking
(no paws): about 4.3 Hz, rising with walking speed. Per animal it needs about 10 s of straight walking; per-animal
agreement between the two sources of points is absent for stride rate (ICC -0.17) and stride length (0.08): do not read
them per animal. No claim of gait accuracy against paws.

**Reproduce.** `uv run python eval/tools/parity/syllables_sturman.py`; `uv run python eval/tools/parity/kpms_sturman.py
fit|score`; `uv run python eval/tools/parity/syllables_diazepam.py vole|kpms|score`; `uv run python
eval/tools/parity/syllables_yohimbine.py vole|score`; `uv run python eval/tools/diazepam.py discover`;
`uv run python eval/tools/social_motifs_calms21.py`; `uv run python eval/tools/parity/posture_gait.py`.

Source: `eval/results/parity/kpms_sturman*.json`, `eval/results/parity/vole_syllables_sturman.json`,
`eval/results/parity/syllable_boundaries.json`, `eval/results/parity/syllables_diazepam.json`,
`eval/results/parity/syllables_yohimbine.json`, `eval/results/discover/diazepam.json`,
`eval/results/discover/sturman_oft_pose_k20.json`, `eval/results/calms21/social_motifs.json`,
`eval/results/parity/posture_gait.json`, `docs/PARITY.md` (sections 10-13),
`docs/notes/discovered-patterns-are-not-named-behaviours.md`, `docs/notes/movement-syllables-in-the-behaviours-window.md`.

## 18e. Home cage: four mice for days (drawn videos, plus real two-mouse home-cage videos)

No open overhead video of four group-housed mice with sleeping heaps and known names exists, so these numbers come
from Vole's own drawn home-cage videos (four black mice, bleached marks, a shelter, a nest, heaps, cage changes)
and are **not** a validation on real animals. The one real check: DAMM's two overhead home-cage clips (two mice
each, a person's names on every frame) gave the same results with home-cage tracking on and off (94% found, names
90% right on the 49 s clip; 75% and 73% on the 37 s infrared clip; no unlisted name change).

**Real home cages filmed from above (session 35, 2026-12-06), run as the Home-cage study window runs them** (cage
mode, about 5 tracked frames a second, several files at once; no four-mouse heaps in either, so heaps and sleep are
still untested on real video):
- *CalMS21* (CC BY 4.0): 10 infrared videos (48 min) of a black resident with a head cable and a white intruder in
  the resident's home cage on wood-chip bedding. Both mice found on 93.4% of tracked frames (the every-frame
  several-animal tracker: 90.8%); body centres a median 2.3 cm from MARS' pose (a network, so agreement, not error).
  Home-cage measures from Vole's tracks against the same measures from MARS' tracks: time near each other agrees on
  88.9% of seconds (per video, Vole's total from 26% below to 24% above MARS'); time moving agrees on 79% (resident)
  and 73% (intruder) of seconds;
  distance 0.70-1.00x MARS for the resident, 0.80-1.56x for the intruder. 73% of the seconds the expert scored as
  attack, investigation or mount are "near" seconds. **Names as tracked: 61% right; 90% after a person answers every
  listed contact** (the every-frame tracker: 71% and 93%). Cage mode lists more of the contacts for checking: 53%
  (562 an hour) against 41% on every frame, because the coat can decide a contact only with ten tracked frames of
  each mouse alone on each side, two seconds at 5 frames a second. Asking for the same time instead of the same
  number of frames listed a quarter fewer but decided a few wrongly; not kept. Home cages of look-alike mice are
  named by the learned look per file instead (H3).
- *SLEAP mice_hc* (no licence stated: internal use only): 102 s of two white mice in a clear home cage on light
  bedding, people's points and names on every frame. With cage mode 90.1% of the person's mice found (every frame
  89.7%), both together 67.6% (71.4%); centres a median 2.3 cm from the middle of the person's ears and tail base
  (90th percentile 3.0 cm, a steady offset between an outline's centre and that point); names as tracked 51%
  (same coat; 12 of 19 contacts listed); time near agrees on 98.6% of seconds with the person's points, time moving
  on 68-73%, distance 0.73-0.91x. A mouse's reflection in the clear wall stays outside the floor.

| What (drawn) | Result | Bar |
|---|---|---|
| An hour asleep in one heap: mice found or reported in the heap | 98.5% and 99.4% (two hours; 0% before home-cage tracking); 99.6-99.7% tracking every 2nd or 3rd frame | 99%: met on one of the two full-rate hours |
| A busy hour after lights-off: mice found | 92.7% (as before; mice under the shelter 79%) | 99%: **not met** |
| An hour with a cage change: mice found | 79.4% (78.7% before) | 99%: **not met** |
| No position reported for a mouse inside a heap | 2.9-3.8% of heap frames still get one (at the heap's edge, or when it breaks into parts) | none: **not met** |
| A cage change inside a file: name changes not listed | 0 (9 before) | 0: met |
| Names across 14 files over a week, marks fading: best guess right on later files | 95.9% (61.9% of frames sure) | 99.5%: **not met** |
| Names across files: sure names that were wrong, in the names and in the file the measures read | 0 and 0 | 0: met |
| Sleep in a heap / nest time / time near each other, against the drawn truth | asleep and busy hours: 95-98% / 97-105% / 87-100%; the cage-change hour: 0% / 26% / 62% (the heap before the change is not repaired: that file has no neighbouring hours) | like with like, reported |
| Sleep alone, against the drawn truth | 0.54-3.7x (asleep hour: 667 s tracked against 181 s at full rate, 98 s every 3rd frame; busy and cage-change hours 0.56-0.65x) | reported (limited by mice under the shelter and position jitter) |
| Distance and time moving, against the drawn truth | 1.3-1.6x at full rate (busy hour 1.42x every 3rd frame); on the asleep hour tracking every 3rd frame, 274 cm against 100 and 39 s moving against 13 (162 cm and 17 s at full rate) | reported: **worse every 3rd frame on a sleeping cage** |
| Every 3rd frame instead of every frame (15 fps drawn) | as many mice found (busy hour 91.9% against 92.7%); no unlisted name change | reported |
| One cage-day at 5 tracked frames a second | about 48 min with eight files at once through the study screen's own path (14 drawn files: 151 tracked frames a second, 6.6 times one process); one process 30 tracked frames a second on a busy hour (27 before the faster outline step), so about 4 h | 3 h in one process: **not met** (in a home cage the learned splitter of touching mice is 58% of the time); met with several processes, which the study screen now runs |
| Infrared home-cage video | real infrared overhead home cage, two mice (CalMS21, above); no real infrared four-mouse footage | partly done |

Source: `eval/results/homecage/` (`h2_cage*.json`, `h3_names.json`, `h4_measures*.json`, `h5_speed.json`,
`calms21_cage.json`, `sleap_mice_hc.json`; tools `eval/tools/homecage_calms21.py`, `homecage_sleap_hc.py`),
`eval/results/damm/*_off_cage.json`; method and lessons in `docs/HOMECAGE.md` section 10 and
`docs/notes/sleeping-heaps-vanish-into-the-learned-cage.md`,
`docs/notes/names-across-files-need-whole-mice-and-own-cuts.md`,
`docs/notes/home-cage-hours-need-a-frame-step-and-several-processes.md`.

## 19. Speed and memory

All on the reference laptop, processor only unless stated.

| What | Result | Bar |
|---|---|---|
| Tracking, one 1280 x 720 plus-maze video (331 s, 9,943 frames), machine idle | 5.6x real time with the cores free; 4.6x confined to one core | 5x on one core: **not met** |
| General pose model, same video | 166 frames per second per animal including decoding (189 crops/s in batches of 16) | 30 frames/s: met |
| Learned finder (white mouse on white bedding), whole tracking, 4 threads | 24 and 26 frames per second (brightness finder: 81-108) | 30 frames/s: **not met** with 4 threads (30-33 with all 16) |
| Memory, one hour of 1080p video | Peak 488 MB, the same as on a 10-second clip | under 500 MB: met |
| Learned identity on the processor | about 15 min per 7-minute video | none set |

Source: `eval/results/parity/speed_general.json`, `docs/STATUS.md` (Speed and Memory rows),
`docs/PARITY.md` (section 15), `docs/RELEASE-NOTES.md`.

## 20. Reproducibility

- **A stored run record, run again,** on one of the author's lab plus-maze videos: 9,943 frames; positions, frame
  states and all 16 measures identical; 57.8 s.
- **Installed program, from another folder without Python:** the setup program installed quietly, the installed
  copy's self-check analysed Sturman's EPM_6 video in 176.5 s (pose model, learned splitter and finder, and
  PyTorch's training step run inside it), and uninstalling removed the folder, shortcut and registry entry while
  keeping settings. This was the developer's machine, not a clean one.
- **After the learned finder was added,** the recorded summaries of Sturman's open field and plus maze, forced swim,
  freezing, T-maze and plus maze were identical number for number.

Every result stores its run record (settings, version, code revision, video fingerprint, arena, test definition,
and the finder's file and checksum when used). A record made from uncommitted code says so and cannot be tied to
exact code.

**Reproduce.** `uv run python eval/tools/reproduce_real.py --dir eval/out/epm` (needs the private videos);
`uv run python eval/tools/install_check.py`.

Source: `eval/results/epm_real/reproduce_check.json`, `eval/results/install_check/2026-12-01.json`,
`docs/PARITY.md` (section 15).

## Synthetic test videos

**This section is synthetic.** The videos are drawn by Vole's own generator, which knows the true position of the
animal on every frame. They test that the code does what was intended and catch regressions. They do not show
accuracy on real animals. The harness checks each video against bars (for example median body-centre error at
most 2 mm, zone time within 1% of the test); "gated" bars on standard scenarios must pass.

**Latest recorded runs** (`single` and `assay` 2026-12-23, before the version was raised to 0.1.3, every accuracy number as on 2026-12-01; social
suite 2026-11-20, run again on 2026-12-22 with the same share of contacts listed and no unlisted name change):

- **`single`** (12-second videos, 17 scenarios): 2 gated bars missed. Standard open field, plus maze and Y-maze:
  animal found on 100% of frames, body-centre median error 1.12, 0.82 and 0.77 mm, heading 1.0-1.5°, head and
  tail never confused. Missed: the Y-maze's distance (ratio 1.020 against a limit of 1.02), and a hand in the
  empty arena giving 16 positions where there is no animal. The hard scenarios record known weaknesses (not
  gated): very low contrast (found 43%), dark animal on dark floor (49% of frames marked doubtful), distance
  credited to a resting animal under uneven light, glare and shadow (10, 7 and 17 cm per minute; bar 1), and
  behind an occluder (-30 cm per minute).
- **`assay`** (full-length tests, 13 scenarios): 8 gated bars missed. Open field 10 min, T-maze 3 min and place
  preference 15 min pass every bar. Missed: body-centre median 2.9, 2.6 and 2.9 mm on the 5-minute plus mazes and
  8-minute Y-maze (bar 2 mm); 2 Y-maze zone entries wrong (of the true entries; the order of arm entries is right);
  zero maze 95th-percentile error 10.02% of a body length (bar 10%); Barnes maze worst quadrant time 2.5% of the
  test and 2 entries wrong; water maze distance credited at rest 7 cm per minute (an artefact of 4.6 s of rest).
  Not gated: a dark animal resting across two floor colours on a plus maze (head and tail the wrong way round on
  94% of frames, centre 14.7 mm off).
- **`social`** (two to four drawn mice, 2-3 min, 6 videos): **no name change left unlisted** on any. Contacts
  listed: 0% (marked pair), 9% and 24% (look-alike pairs), 56%, 56% and 58% for a pair that climbs over each other,
  three and four mice (bar at most 50%: **missed** on these three). Body-centre median 1.1-1.5 mm.

**Reproduce.** `uv run vole-eval run --suite single|assay|social` (`single` about 3 min, `assay` about 25 min,
`social` about 6 min).

Source: `eval/results/history.jsonl` (last `social` record dated 2026-11-20; the run of 2026-12-22 is in `docs/REVIEW-3.md`).

## What has not been validated

**Not compared with any person's scoring:**

- Y-maze alternation. It depends strongly on the entry rule (33-38% to 57-71% on the same tracks).
- The plus maze and Y-maze measures on the author's lab videos (blind AI labels only). Tail suspension has one
  person's scoring from one lab (section 5b).
- Open-field position measures (compared with DeepLabCut only; Sturman's raters scored behaviours, not position).
- Novel object, object location, three-chamber and hole-board exploration (one novel-object video against
  DeepLabCut only); the T-maze (one video against DeepLabCut).
- Social measures (sniffing, approaches, contact time) against a person, beyond the CalMS21 classifiers.

**Not run on any real video:** zero maze, water maze, Barnes maze, place preference. They pass drawn videos and
worked examples only (with the misses listed above).

**Known limits measured but not solved:**

- **A slanted camera.** Zones follow the perspective, distances and speeds do not: they use one scale for the whole
  floor. On a drawn floor filmed at a strong slant a true 611 cm read 415 cm along the far wall and 783 cm along the
  near one. The results and the methods paragraph say so when the scale differs by more than 15% across the floor.
- **Pixels that are not square** (DVD, analogue capture): distances are off by as much as the pixels are; said on
  the Videos step and with the results.
- **Arena fit.** Moving the outline by 0.3 cm moves plus-maze centre time by a median 17.6 s, more than the
  difference between Vole and DeepLabCut.
- **Two floor colours.** When the animal stands across a light and a dark floor, the body centre shifts towards
  the light floor by up to about 1 cm on the author's videos. Not fixed.
- **Head and tail on the plus maze.** 2.3% of frames wrong way round over whole videos; one video at 30%.
- **An animal in one spot for more than about 98% of the video** can be lost (reported as not found).
- **A floor that changes during the test** (bedding moved, cloth dragged) can be picked up as a faint animal.
- **Distance for a resting animal** is wrong under uneven light, glare, shadow and occlusion (synthetic).
- **Very low contrast** (animal 5 grey levels from the floor): found in 43% of frames (synthetic).
- **Implant cable** taken for the tail on 17-29% of frames of the cable scenario (synthetic; body centre
  unaffected).
- **Forced swim** has been checked on one set-up only; **freezing** on two videos with one person each; **tail
  suspension**'s threshold was chosen on three videos against AI labels. Each new set-up needs its own check.
- **Several mice:** the review burden is over half the contacts for look-alike mice that climb over each other and
  for groups of three or four on drawn videos, and 57% on five real mice (beyond the four Vole follows in the
  application). The real-video proof of names rests on one 7-minute video of three mice and short clips.
- **A light mouse on light (not white) bedding** (CalMS21) and **mice under infrared light** are not helped by the
  learned finder; the white-on-white result rests on one clip of 5.8 s.
- **Mount in social tests** from Vole's own tracking: F1 0.43 against 0.87 from a lab's specialised pose.
- **Pose:** ears on one unseen lab (Parenting) behind SuperAnimal; zero-shot error on DeepLabCut's own lab and on
  TriMouse about twice SuperAnimal's published figures; the tail end is not estimated; the
  model's doubt catches about half of its large errors on still pictures, and was never checked on video.
- **Behaviours:** classifiers do not transfer between apparatus; open-field grooming, unsupported rearing,
  and stretches are below people; about half of short attacks are missed.
- **Speed:** 4.6x real time on one core (target 5x); learned finder under 30 frames per second with 4 threads.
- **Platforms:** only Windows has been built and tested, and not on a clean machine. Rats, 3-D and live camera
  recording are not supported.

Source: `docs/STATUS.md` (Known gaps), `docs/RELEASE-NOTES.md` (Known limits), `docs/TOUCHING.md`, `docs/PARITY.md`.

## Data credits

Every public dataset used for validation or training. Licences as recorded in this repository. "Evaluation only"
means the data were used to measure Vole and were never copied into Vole or used to train a shipped model.

| Dataset | Authors, year | Licence | Where (as recorded) | Used for |
|---|---|---|---|---|
| Open field, plus maze and forced swim videos | Sturman et al., 2020 | CC BY 4.0 | Zenodo record 3608658, zenodo.org/records/3608658 | Sections 1, 5, 16, 18 |
| Rater labels and DeepLabCut tracking for the above | Sturman et al., 2020 (DLCAnalyzer) | GPL-3.0 repository; evaluation only | github.com/ETHZ-INS/DLCAnalyzer | Sections 1, 5, 16, 18 |
| Tail-suspension videos, a person's immobility scoring, load-cell recordings | Ye et al., 2026 (iMOSS) | MIT repository; evaluation only | github.com/addy9908/iMOSS, release V1.0.0 | Section 5b |
| Two people's immobility scoring of two tail-suspension trials (Extended Data 7-10; no video used) | Triplett et al., 2026 (TST Score Helper, eNeuro) | CC BY 4.0 | eneuro.org, ENEURO.0318-25.2026 | Section 5b |
| DeepLabCut open-field labels | Mathis et al., 2018 | CC BY 4.0 | Zenodo record 4008504, zenodo.org/records/4008504 | Sections 4, 11; pose training |
| Open-field labels | Labouesse, Gershbaum, Greenwald, Kellendonk, 2022 | CC BY 4.0 | Zenodo record 6448595 | Sections 11, 12; pose training |
| Open-field labels (tethered mice) | Chan lab, Northwestern University | CC BY 4.0 | Zenodo record 4556331; github.com/saviochan/Deeplabcut-OpenFieldArena | Section 11; pose training |
| maDLC Parenting | Lauer et al., 2022 (Zenodo, doi 10.5281/zenodo.5851109) | Zenodo CC BY 4.0 (website CC BY-NC) | Zenodo record 5851109 | Sections 11, 12; pose training |
| maDLC TriMouse | Lauer et al., 2022 (Zenodo, doi 10.5281/zenodo.5851157) | Zenodo CC BY 4.0 (benchmark site CC BY-NC) | Zenodo record 5851157 | Pose training and benchmarks |
| SLEAP `mice_hc` | Pereira et al., 2022 | No licence stated; evaluation only | the SLEAP team's storage (storage.googleapis.com/sleap-data) | Section 11 |
| SuperAnimal-TopViewMouse-5K | Ye et al., 2024 | Academic, non-commercial | Zenodo record 10618947, zenodo.org/records/10618947 | Pose training (shipped model is non-commercial) |
| MARS pose annotations | Segalin et al., 2021 | CC BY-NC 4.0 | CaltechDATA 10.22002/D1.2011 | Pose training (shipped model is non-commercial) |
| CalMS21 task 1 | Sun et al., 2021 | CC BY 4.0 | CaltechDATA s0vdx-0k302, data.caltech.edu/records/s0vdx-0k302 | Sections 14, 15, 17, 18 |
| DAMM tracking sets and outlined pictures | Kaul et al., 2024 | CC BY 4.0 | Hugging Face `gauravkaul/DAMM_mouse_detection` | Sections 14, 15; finder and splitter training |
| UDMT videos and manual annotations | Li et al., 2024 (Zenodo, doi 10.5281/zenodo.14580256) | CC BY 4.0 | Zenodo records 14580256 and 20355567 | Section 13 |
| `movement` test data: SLEAP plus maze; three mice in Project Aeon's arena (shared by Chang Huan Lo, Sainsbury Wellcome Centre); two mice in an octagon (Rastogi, Duan et al.) | as listed | CC BY 4.0 | GIN `neuroinformatics/movement-test-data` | Sections 2a, 13b |
| BehaviorDEPOT demo videos, annotations and DeepLabCut tracking | Gabriel et al., 2022 (eLife 11:e74314) | GPL-3.0; evaluation only | github.com/DeNardoLab/BehaviorDEPOT | Sections 2b, 6, 9, 10 |
| Light/dark box video | Zachary Pennington and Denise Cai (OpenBehavior; year not recorded) | CC BY 4.0 | edspace.american.edu/openbehavior/project/light-dark-box-video-donated-zachary-pennington-denise-cai/ | Section 7 |
| Diazepam open field | Bohacek lab (von Ziegler et al., 2024) | CC BY 4.0 | Zenodo record 11235915 | Sections 15, 18 |
| Yohimbine open field (DeepLabCut points) | Bohacek lab | CC BY 4.0 | Zenodo record 8188683 | Section 18 |
| DeepLabCut outputs used as training labels (open field; light/dark box, fear conditioning box, marble burying) | Bohacek lab | CC BY 4.0 | Zenodo records 11235915, 8188683, 8186065, 11235068 (as listed in `docs/research/`) | Pose training (pseudo-labels) |

Methods reimplemented from papers (no code copied): keypoint-MoSeq's model (movement syllables), idtracker.ai's
2025 contrastive identity method, BUCTD's conditioning, Panoptic-DeepLab's grouping (the learned splitter).
keypoint-MoSeq 0.8.7, DeepLabCut 3.0.2 with SuperAnimal-TopViewMouse and sleap-nn 0.3.5 were installed separately
for evaluation only and are not part of Vole.

Source: `docs/notes/licence-boundaries.md`, `docs/research/stack-licences-datasets.md`, `docs/PARITY.md`
(section 10), `eval/results/ldb_openbehavior/SOURCE.txt`.
