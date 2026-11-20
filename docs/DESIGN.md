# Design: an open, free rodent behavior analysis platform

Status: **approved by the owner on 2026-11-12.** Progress, measured results and known gaps: `docs/STATUS.md`.
Working name: **Vole** (a placeholder; see section 16).
Date: 2026-11-12. Revised once after an independent review (section 17).

**How to read the evidence.** A number marked **measured** was produced on this project's reference laptop (Intel i5-13450HX, 16 GB RAM, Windows 11) from the sample videos in `20261012/`. **Published** means taken from the cited project's own documentation or paper. **Unverified** means I believe it but have not checked it. The records behind each claim are in `docs/research/`.

---

## 1. What we are building

A desktop application that takes a folder of rodent videos and produces assay results the user can defend to a reviewer. It finds the animal quickly on an ordinary laptop, lets the user see and correct what it found, computes the standard measures for the standard assays using documented and adjustable definitions, and exports open files together with a complete record of how each number was produced. A second mode adds multi-body-part pose estimation for the assays that need it. It is free, open source, and installs from a single installer without a terminal.

## 2. What the existing tools taught me

I read the source code of the main open tools rather than their descriptions. Each solves one part well, and users suffer in the gaps between them.

| Tool | What it does well | Where it falls short for our users |
|---|---|---|
| **ezTrack** (GPL-3) | Simple background-difference tracking; region masks; cable removal by a shape filter. | Position is the centre of mass of the most-changed fraction of the image, so it **reports a position on every frame, even when the animal is absent or hidden**. One animal, no heading. Runs as notebooks. |
| **AnimalTA** (MIT) | The best correction screen of the classical tools: swap identities, interpolate, jump to lost frames, re-track a section. Size filters in real units. | No appearance model, so identity after contact is repaired by hand. |
| **idtracker.ai** (GPL-3) | Identity for many animals by training a network on the video itself. | A GPU is "highly recommended" by its own documentation (its install test takes 10–50 min on CPU); it needs animals to separate cleanly and enough frame rate for shapes to overlap between frames. |
| **TRex** (AGPL-3) | Very fast; finds head and tail from the outline. | Requires a conversion step first. Its validation videos contain no mice. |
| **ToxTrac** | Fast; identity by matching each animal's brightness pattern (97.4% of crossings correct, published). | Its source code could not be found, so I could only read its paper. Detection assumes dark animals on a constant bright background; identity is weak for look-alike animals by its authors' account. |
| **OptiMouse** (no licence file) | The strongest non-neural nose and tail finder I found: peel the outline to remove the tail, take the farthest point as the nose, then repair flips. | MATLAB. No accuracy figures on mice were found for this or any other outline-based method. |
| **DeepLabCut 3** (LGPL-3) | Mature label-train-refine loop; large user base; per-point likelihood. | Full-frame inference with its standard network runs at about 3–7 frames per second on a CPU (published). No assay measures. |
| **SLEAP** (BSD-3-Clause-Clear) | Fast labelling; good multi-animal tooling. | Its own help pages say some videos are "not reliably seekable" and must be re-encoded. No assay measures. |
| **SimBA** | Assay and classifier layer on top of pose. | Requires pose from another tool first; its licence restricts it to academic use. Its zone analysis has no protection against an animal jittering across a zone line. |
| **EthoVision, ANY-maze** | Complete workflow, trusted conventions. | Paid. |

Installation and dependency trouble is the most frequent theme among the issue reports I read for ezTrack, DeepLabCut, SLEAP, TRex and idtracker.ai. I read issue titles, not every thread, so this is an impression, not a count.

Four conclusions drive the design:

1. **Nothing turns uncertainty into a to-do list.** None of the classical trackers I read writes a per-frame quality score. Pose tools give a likelihood per point, but the user still has to find the bad frames. We will score every frame and take the user straight to the doubtful ones.
2. **The tracker must be able to say "I cannot see the animal".** A gap that is visible and fixable is safe. A confident wrong position is not.
3. **Speed is not the hard part.** A deliberately naive tracker ran at 335 frames per second on your 1280×720 videos, working at half resolution (**measured**). That is eleven times faster than real time, and the margin can be spent on robustness.
4. **Installation decides whether a biologist uses a tool at all.**

## 3. What your own videos showed

I examined the nine sample videos (three each of elevated plus maze, Y-maze and tail suspension). An independent reviewer repeated the measurements marked † and got the same numbers.

- **Dropped frames are real.** † The three Y-maze videos are each missing 14–16 s of about 496 s (2.8–3.2%); two of the three tail-suspension videos are missing about 3 s (0.8%); the plus-maze videos are complete (**measured**). Software that computes time as frame number ÷ 30 would misreport every duration and speed by those amounts, differently for each video. All timing here comes from the timestamp stored with each frame.
- **Dark animal on dark floor.** In the plus maze the black mouse spends much of the test in dark closed arms. The reviewer measured the closed-arm floor at about 50 on a 0–255 scale and the mouse about 24 levels darker, against image noise of about 1.5, so the animal is detectable there. The naive tracker found an animal in 99.3% of frames (**measured**; I inspected only 12 overlays by eye, so this is a feasibility signal, not an accuracy figure).
- **Things that are not the animal.** † A foot and an arm are in frame at the start of the plus-maze videos; lamps produce glare on both sides of the Y-maze; a cable crosses the image.
- **Several animals in one frame, physically separated.** † Each tail-suspension video holds four mice in four compartments.
- **Decoding is cheap.** Reading every frame timestamp of an 8-minute video takes 0.4 s. Decoding to greyscale runs at about 425 frames per second on one processor core (the reviewer's figure) and about 900 with default threading (mine). Jumping to an arbitrary frame takes 27 ms (**measured**).

## 4. The stack, and why

*In short: one language (Python), a native interface toolkit (Qt), the standard open video library (FFmpeg), and a small neural-network runtime that needs no GPU. The table gives the reasoning for readers who want it.*

| Layer | Choice | Why this and not the alternatives |
|---|---|---|
| Language | Python 3.12 | The people who will extend and audit this are scientists who read Python. The heavy work runs inside compiled libraries. |
| Interface | Qt 6 through PySide6 (LGPL), with our own video display | Native on all three systems; one language for the whole program; DeepLabCut and SLEAP use the same toolkit, so contributors exist. We will **not** use Qt's built-in video player, which has an open bug report for landing on the wrong frame, and will not build on napari, which is heavy. |
| Video | PyAV (FFmpeg) with a table of every frame's timestamp | Frame-exact seeking and true timestamps. OpenCV's video reader has a long-standing open bug on inexact seeking (errors up to 33 frames reported on videos with uneven frame timing). |
| Image processing | OpenCV (Apache-2.0), NumPy and SciPy (BSD) | Standard, fast, permissive. |
| Running neural networks | ONNX Runtime (MIT) | About 20 MB, needs no GPU driver, and uses a GPU when one is present. |
| Training neural networks | PyTorch (BSD), **not in the standard installer** | Training needs it; most users never train. It comes either in a second, larger "with training" installer or as an in-app download. |
| Project files | A SQLite database for the study and its job list; one HDF5 file per video for frame-by-frame data | SQLite survives crashes and interrupted runs. The per-video file follows the layout of the `movement` package (BSD), so it opens directly in existing Python tools. |
| Packaging | One installer per system (PyInstaller or Briefcase, decided by a trial in milestone 1); `pip`/`uv` for people who prefer it | The standard application needs no conda, no terminal and no driver step. |

**Licence: BSD-3-Clause** for our source code. It matches the tools we most want to interoperate with (`movement`, `sleap-io`, napari, the NWB pose extension) and lets anyone build on it, including core facilities and companies.

What this choice rules out:

- We cannot copy code from ezTrack, idtracker.ai, BehaviorDEPOT, DLCAnalyzer, Pathfinder or DBscorer (GPL-3), or from TRex or DeepLabCut-live (AGPL-3). We may reimplement published ideas, and will credit them.
- We cannot use the Ultralytics YOLO models (AGPL-3 or paid).
- We cannot bundle the DeepLabCut "SuperAnimal" mouse weights: their model card restricts them to academic, non-commercial use and forbids passing them on. Users may download them themselves.

**An open licence question on FFmpeg, which I am putting to you (section 16).** The standard PyAV download describes its FFmpeg as LGPL but contains the x264 and x265 video encoders, which are GPL code (**measured** from the file itself). Our source would stay BSD, and shipping BSD code next to GPL code is allowed, but an installer that includes that build would itself carry GPL obligations. That weakens the reason for choosing BSD. My recommendation is to develop with the standard build and, before the first public release, produce our own FFmpeg build without those two encoders so the whole download is permissive. The cost is one extra automated build per system. We never call those encoders in either case: review videos are written with the operating system's own H.264 encoder on Windows and macOS (so they play in PowerPoint), and in an open format on Linux, which has no system encoder.

## 5. Architecture

The program is a library with an interface on top, not an interface with code behind the buttons. Everything the application can do can also be called from a script or the command line, which is what makes batch runs, automated testing and reproducibility possible.

```
 ┌──────────────────────────── Interface (Qt) ─────────────────────────────┐
 │  Guided flow · video display · review · results · assay builder        │
 └───────────────▲──────────────────────────────────────▲─────────────────┘
                 │ reads results, sends requests         │ progress
 ┌───────────────┴───────────────┐        ┌─────────────┴────────────────┐
 │ Project store                 │◄──────►│ Worker processes (batch)     │
 │ study database · job list ·   │        │ one video each, restartable  │
 │ one track file per video      │        └─────────────┬────────────────┘
 └───────────────▲───────────────┘                      │
                 │                                      ▼
 ┌───────────────┴──────────────────────────────────────────────────────┐
 │ Core library (no interface code)                                    │
 │ video → tracking (classical · pose · manual) → tracks + confidence  │
 │      → zones and events → assay measures → export                   │
 │ calibration · quality checks · agreement statistics · run records   │
 └──────────────────────────────────────────────────────────────────────┘
```

**Separate processes for heavy work.** Tracking and training run in worker processes. The interface does not wait on them, and a crash on a corrupt video cannot take the application down. Each job's state lives in the project database, so closing the lid or losing power costs at most the video in progress.

**One data model for every tracking method.** Whatever produced it, a track holds the same things: for each frame, a timestamp; for each animal, a set of named points with a confidence each, **the body outline** as a compact polygon where one exists, and outline measures (area, long-axis direction, length, width). The fast tracker fills in "body centre", "nose", "tail base" and the outline. A pose model fills in more points. Manual tracking and imported DeepLabCut or SLEAP results fill in points only. Every assay measure reads this one structure; rules that need an outline say so and fall back to a point-based rule when there is none.

**Room for deep phenotyping later.** Alongside the points, each video carries any number of *behaviour layers*: lists of time intervals, each with a label, an animal and a source. Manual scoring is one layer. Automatically detected immobility is another. A future supervised classifier or unsupervised syllable model (in the manner of B-SOiD, VAME or Keypoint-MoSeq) writes another layer, and the comparison, plotting and export tools already work on it. Tracks export to the formats those tools read today.

**Coordinates are stored raw.** Pixel positions are never overwritten. Calibration, smoothing and corrections are stored as separate, reversible steps.

**The study, not just the video.** The project records animals, groups, treatments, sessions and trials, so results can be summarised by group and by time bin. Group labels and file names can be hidden during review and correction so the person fixing tracks is blind to condition. Excluding a video or an animal requires a stated reason, which is exported.

## 6. Tracking

### 6.1 General detection: fast, no GPU, the default

Analysis is done on recorded video, so the tracker may look at the whole recording before deciding anything. The design uses that.

1. **Learn the empty arena.** For each pixel, estimate its usual value and its usual variation from about 100 frames spread across the video. Where the video begins with an empty arena, as your plus-maze videos do, those seconds are used directly. For a dark animal on a lighter floor a high percentile is used in place of the median, so an animal that sits still for most of the recording is not absorbed into the background (a failure ezTrack's documentation warns about). The user may also supply an empty-arena image. **Where the scene itself changes** (bedding pushed around, water moving, an object shifted) the estimate is rebuilt over successive stretches of the video, not once.
2. **Score each pixel by how unusual it is**, relative to that pixel's own normal variation and after correcting each frame for overall brightness changes. A patch of glare flickers a lot and is automatically trusted less; a dark closed arm is quiet, so even a small darkening counts.
3. **Find the animal as a shape.** Connected regions are kept only if their size in real units is plausible for the species. The search starts near where the animal was expected and widens to the whole arena if nothing is found. If nothing plausible exists, the frame is recorded as "not found".
4. **Strip what is not body.** Thin structures (tail, implant cable, a reflection along a wall edge) are separated from the body by a width filter sized from the animal. The body centre is computed without the tail, which keeps it stable.
5. **Heading, nose and tail base** from the outline: locate the tail base where the tail was stripped, take the nose as the farthest point along the body from it, then decide front versus back over the whole track at once using direction of travel and continuity. On 570 human-labelled open-field frames the nose was a median 3.3% of body length from the label (about 3 mm) and heading within 2.3° (**measured**; `docs/research/feasibility-nose.md`). That is one laboratory and one camera, so nose-dependent assays still need validating against manual scoring on their own videos.
6. **Score every frame.** Each frame gets a *confidence* between 0 and 1 from: its size compared with this animal's usual size, how many competing candidates there were, how far it jumped, and whether shapes merged. Frames are labelled *good*, *doubtful*, *not found* or *corrected by user*.
7. **Find when the trial starts.** The analysis window begins when the animal is present and nothing large and foreign (a hand, a foot) is in the arena. The detected start is **shown to the user for confirmation** and can be moved. The window length is set by the assay (for example 5 minutes).
8. **Hidden zones.** Where part of the apparatus cannot be seen (the dark side of a light/dark box, a shelter), a zone can be marked hidden; an animal that disappears through its doorway is counted as inside it until it reappears.

Gaps are not silently filled. Short gaps may be interpolated up to a limit the user can see and change, and interpolated frames stay marked as such in every export.

**Limits I expect.** A partly buried animal, an animal the same brightness as its floor, and strong reflections on water are where this method is most likely to fail. The answer for those is the learned finder in 6.3, not more tuning.

### 6.2 More than one animal

- **Animals in separate compartments** (four tail-suspension mice, several open fields under one camera): each compartment is tracked independently and identity comes from the compartment. This arrives in milestone 3.
- **Animals sharing an arena** (milestone 6): predict each animal's next position, assign shapes to animals by best overall match, detect when shapes merge, split merged shapes where possible, and end the track fragment at any contact that cannot be resolved. Fragments are then joined across the whole video using motion, size and any visible difference between animals.

**I will not promise "identity that does not swap", because nobody can keep that promise for unmarked, same-coloured mice on a laptop CPU.** TRex reports 95–99.98% on its own four videos with a GPU, none of them mice. What the application will do:

- **List every contact where a swap could have happened**, with a one-key swap, and report how many there were. Be aware that for unmarked look-alike mice these can be numerous and some cannot be decided by eye either.
- **Recommend marking animals** (tail marks, a shaved patch, different coats) and use any such visible difference automatically.
- **Report the social measures that do not need identity** (time in contact, distance between animals) separately from those that do (who approached whom).
- **Measure the review burden** (contacts to review per hour of video) and report it alongside accuracy.

Learned identity for look-alike animals, as idtracker.ai does it, needs a GPU and is not in this phase.

*Amended 2026-11-19 (session 17, the owner asked for multiple-animal tracking to work well, and for GPU use wherever it helps, said in the application):* learned identity is added after all, following idtracker.ai's 2025 contrastive method (reimplemented from the paper). It runs when PyTorch is installed (the `train` add-on), on an NVIDIA or Apple GPU when there is one and on the processor otherwise (minutes instead of seconds; the Run step says which). It may decide a contact only after passing an exam it was not trained on: agreeing with the contacts the frame-to-frame match was certain of (at least 8, 95%). Identical animals fail that exam, and everything above still holds for them.

### 6.3 Pose mode: several body parts per animal

The slow part of DeepLabCut and SLEAP on a CPU is running a large network over the whole frame. We avoid that:

- Something cheap finds the animal, and the pose network sees only a small crop around it (256×256).
- **Two ways to find the animal.** Normally the fast tracker of 6.1. Where that fails, a **small learned finder** that looks at the whole frame at low resolution; it is trained from the same labelled frames as the pose model, so it costs the user nothing extra. This is what makes pose mode a genuine fallback and not a second layer on the same weakness.
- The pose network is a small modern keypoint model of the RTMPose family (Apache-2.0 code), run through ONNX Runtime. The published figure is about 4.5 ms for a 256×192 crop on a desktop processor; our crop is somewhat larger. The target is at least 30 frames per second on the reference laptop without a GPU.
- We write this model ourselves in plain PyTorch (a few hundred lines) and do not depend on the MMPose toolbox, whose last release was January 2024. Starting weights come only from sources with a clear open licence; the licence of each is recorded before it is used.
- **Labelling:** choose a skeleton preset or define one. The application proposes varied frames to label; after a first model exists it proposes the frames that model is least sure of, with its predictions filled in so the user corrects them.
- **Training** runs in the background with progress shown and finishes by reporting error on frames it never saw, in pixels and millimetres. It works on a CPU (slower) and on NVIDIA or Apple GPUs.
- **A general mouse model** trained by us on openly licensed data, so common top-view setups work with little or no labelling.

**What the feasibility test showed (2026-11-13).** A 4.5-million-parameter network of this kind ran at 52 frames per second on one CPU thread, reached a usable model from 100 labelled frames in under 6 minutes without a GPU, and came within 1.0–1.2× of DeepLabCut's published error on held-out animals (**measured**; `docs/research/feasibility-pose.md`). Starting weights were not needed. The test used heatmaps, not the SimCC output first planned, because heatmaps cope better with an off-centre crop. How good a *general* model can be when trained only on openly licensed data is still unknown.

**Importing from DeepLabCut and SLEAP.**

| What | Supported? |
|---|---|
| DeepLabCut and SLEAP **labelled frames** | Yes. Users keep their labelling investment and retrain in our model. |
| DeepLabCut and SLEAP **tracking results** (their output files) | Yes, and this is the biggest win: a lab with a working pose pipeline can use our assay measures, review tools and exports at once. |
| **Trained models** from SLEAP's new PyTorch engine and from Lightning Pose | Yes, through the ONNX export those tools provide (SLEAP marks its own as experimental). |
| **Trained models** from DeepLabCut 3 (PyTorch) | Through a small converter that requires DeepLabCut to be installed. DeepLabCut has no ONNX export of its own. |
| **Trained models** from DeepLabCut 2 or SLEAP 1 (TensorFlow) | **No.** I found no dependable way to run them without TensorFlow. Their labels still import. |

### 6.4 Manual tracking and scoring

- **Manual tracking:** click the animal on every Nth frame; the application interpolates between clicks.
- **Manual behaviour scoring:** hold or toggle keys while the video plays at any speed, as in BORIS.
- **Side-by-side comparison** of manual and automatic results on one timeline, with: position error (median and 95th percentile); for scored behaviours, per-video totals compared by correlation, intraclass correlation and Bland–Altman limits, and moment-by-moment agreement by Cohen's kappa and by event precision and recall.
- **A two-minute check built into the guided flow.** After a run the application shows a random sample of frames plus the doubtful ones; the user clicks where the animal really is, or confirms. The result is a measured error on the user's own setup, which is what "validated" means here.

### 6.5 Behaviours that are not positions

Immobility in tail suspension and forced swim, and freezing in fear conditioning, are measured from how much the animal's silhouette changes within its compartment over a fixed time interval, with a threshold and a minimum duration. In tail suspension the body swinging as a whole, without changing shape, is removed first, because the scoring convention does not count passive swinging as mobility. These signals write into the same behaviour layers as everything else.

## 7. Arenas and assays

**Arena templates.** Each standard apparatus is a shape with handles (a plus with four arms and a centre; a Y with three arms and a centre; a circle with quadrants and a platform; a rectangle with a centre zone) that the user drags to fit a frame of their video. Entering one real dimension, such as arm length, calibrates pixels to centimetres in the same step. A four-corner fit corrects for a camera that is not directly overhead. Zones are drawn on the floor, not on wall tops. Correction for lens distortion is a later addition.

**Assay definitions are data, not code.** An assay is a readable file that names the zones it needs, the rule for being "in" a zone, and the measures to compute. The built-in assays are written in this same format, so a user who builds a new assay in the editor (draw zones, pick measures from a list, combine them with a simple formula such as `(novel − familiar) / (novel + familiar)`) gets exactly what the built-in ones get. Assay files carry a version and can be shared between labs.

**Zone entry rules are the main place the field disagrees**, so they are explicit and adjustable per assay:

- **which part of the animal counts:** body centre (EthoVision's default); nose; any or all tracked points; or a chosen share of the body outline inside the zone (ANY-maze's approach, where 80–85% stands in for "all four paws");
- **how far inside** the animal must be before an entry counts, how far outside before an exit counts, and **how long** a visit must last. Without these, an animal sitting on a line generates dozens of false entries; ANY-maze's own documentation warns of this for centre-point crossings.

**Our default is the body centre (tail excluded) with an entry depth and a minimum visit time.** It works identically for automatic, manual and imported tracks, and it does not depend on the outline being clean in the darkest part of the maze, where the reviewer's check found the detected area varied several-fold. The share-of-body rule is offered wherever an outline exists. Milestone 1 will report how much the two rules differ on your plus-maze videos, so the default is chosen on evidence.

**Distance travelled has the same trap.** Summing raw frame-to-frame steps counts tracking jitter as movement, so a sitting animal "walks". ezTrack sums raw steps; EthoVision offers smoothing and a minimum-distance filter whose two modes give different totals. We apply a stated smoothing and minimum step, record both, and report the raw sum beside the filtered one.

**Why this care is warranted.** Sturman et al. (2020) ran the same animals through three systems and found significantly different distances, different rearing counts between every pair of systems, and a drug effect on head dips that one commercial system missed and human scorers found.

**Every measure is documented in the application**: its definition, its formula, the citation it follows, and the settings that affect it. The application can write a methods paragraph for a run stating all of them. Where two conventions are both common, **both are exported under unambiguous names**.

Proposed defaults where conventions differ most (all adjustable; detail and citations in `docs/research/assay-conventions.md`). I will review each assay's definitions with you before building it.

| Assay | Proposed default | Alternatives offered |
|---|---|---|
| Elevated plus maze | 5 min from the confirmed trial start. Zones: two open arms, two closed arms, centre. Time in the centre is reported as its own row. Open-arm time and open-arm entries are each reported as a share of arms only (open ÷ (open + closed)) and of the whole test. Walf & Frye (2007) define an entry as all four paws in the arm; the entry depth is set to approximate that. | Share-of-body rule; centre merged into arms. |
| Y-maze, spontaneous alternation | 8 min (Prieur & Jadavji 2019). Alternation % = alternations ÷ (arm entries − 2) × 100, counted over overlapping sets of three entries. A return to the same arm counts as an entry and is also reported separately. Videos below a minimum number of entries are flagged, not excluded; the protocols I read give no agreed minimum, so the user sets it. | Denominator without the −2; same-arm returns not counted; 5 min. |
| Open field | Centre = the central 50% of floor area. Distance, centre time, entries, latency, share of time near the wall. | Central 25%; a fixed band from the wall in cm. |
| Novel object | Exploration = nose within 2 cm of the object and pointed at it, not climbing on it. Discrimination index (novel − familiar) ÷ (novel + familiar) and recognition index novel ÷ (novel + familiar) both reported. Animals under 20 s total exploration flagged (Lueptow 2017). | 3 cm; fixed time versus fixed exploration. |
| Tail suspension | All 6 min scored (Can et al. 2012). Immobility time, latency to first immobility, longest bout. Threshold and minimum bout must be validated against manual scoring on each setup; the two-minute check and the comparison view exist for this. | Threshold; minimum bout; window. |
| Forced swim (mouse) | Last 4 of 6 min scored. | As above. |
| Forced swim (rat) | Swimming, climbing and immobility are scored **manually** in this phase, by the 5-second sampling convention. Telling climbing from swimming automatically needs a classifier and belongs to the later phase. | — |
| Morris water maze | Latency, path length, speed, mean distance to platform (Gallagher's proximity measure; Maei et al. 2009 found it the most sensitive), share of time in target quadrant, platform crossings, share of time near the wall. | Wall-zone width; crossing radius; probe length. |
| Three-chamber | Chamber time and entries, and nose time in a zone around each cup (the protocol gives 3–5 cm; the user sets it). Preference indices are offered and labelled as a convention of software vendors: the primary protocol papers compare raw times. | Chamber time alone. |

Also planned, with definitions already collected: elevated zero maze, Y-maze novel-arm, T-maze, Barnes maze, object location, light/dark box, fear-conditioning freezing, conditioned place preference, hole-board. Search-strategy classification for the water and Barnes mazes comes later.

*Marble burying is not a tracking assay.* The measure is a count of marbles at least two-thirds buried at the end of the test. I propose a simple image-based counting aid late in the plan.

## 8. Batch runs and visual confirmation

- **Batch:** add a folder; the arena from one video is proposed for the rest, and the application compares each video's background with it and warns if the camera or maze moved. Jobs run in parallel on spare processor cores, can be paused, and resume after a restart.
- **Results gallery:** one card per video showing the path over the arena, a heat map, and the share of frames that were doubtful or not found, sorted worst first.
- **Review screen:** the video with the overlay, a timeline coloured by confidence, and a "next doubtful frame" key. Fixes: drag a point, swap two animals from here on, mark a span as not visible, or re-track a span with different settings. Measures are recomputed after each fix, and fixes can be undone.
- **Overlay videos** for records and presentations.

## 9. Scientific trust

- **Every result carries a run record:** all settings, the software version and exact code revision, a fingerprint of the video file, the arena and calibration, and a fingerprint of any model used. The same run record on the same video gives the same numbers; this is tested automatically.
- **Results go out of date visibly.** If a setting changes, results computed with the old setting are marked as such and are not mixed with new ones.
- **Exports:** tidy CSV for Excel, Prism and R (one row per animal per measure, and one row per frame for raw tracks); the run record as a file beside every export; the per-video track file readable by `movement` and xarray in Python; NWB and DeepLabCut-format export for other pipelines. Reading the track file from R will be shown with a worked example.
- **A citation file** and a stated way to cite the version used.

## 10. Interface

The first screen asks one question: *what do you want to analyse?* From there a single guided path stays visible on the left:

**Videos → Assay → Arena → Check tracking → Run → Review → Validate → Results**

- Each step shows one thing to do and a live preview of its effect on the user's own video.
- Tracking starts from automatic settings. The intent is that most users see one choice ("the animal is darker / lighter than the floor") and a preview, with the rest behind "Advanced". Whether automatic settings are good enough for that is tested on your videos and the public ones in milestone 1.
- Words are the user's: "Find the animal", not "segmentation threshold".
- Errors say what happened and what to do next.
- Long operations show progress and can be cancelled.
- Visual style: quiet neutral colours with one accent, generous spacing, light and dark themes.

I will check every screen myself from screenshots at each milestone and fix what looks wrong before reporting.

## 11. Efficiency targets

| Measure | Target on the reference laptop | Basis |
|---|---|---|
| Start to first window | under 2 s | Neural libraries are loaded only when used |
| General detection, one animal, 720p | at least 5× real time | Naive version at half resolution: 11× (**measured**) |
| Memory, one-hour 1080p video | under 500 MB | Frames are streamed, never held |
| Opening a one-hour video | under 5 s | Timestamp table: 0.4 s per 8 min (**measured**) |
| Jump to any frame | under 100 ms, the exact frame every time | 27 ms (**measured**). My test script landed on the exact frame 28 times in 30; the cause is not yet known and the real video layer must reach 30 in 30. |
| Standard installer | under 300 MB | To be measured in milestone 1 |
| Training a usable pose model from 100 labelled frames | under 10 min without a GPU | 2.7 min from a pretrained start, 5.7 min from scratch (**measured**, `docs/research/feasibility-pose.md`) |

## 12. How accuracy will be measured

An evaluation harness is built in the first milestone and run on every change. Results are stored with history, so accuracy cannot quietly get worse.

**Sources of ground truth, and what each can and cannot show**

1. **Synthetic videos with exact answers.** A jointed mouse shape moved along known paths over real empty-arena backgrounds, with controlled difficulty: contrast down to dark-on-dark, lighting drift, glare, shadows, a cable, reflections, occlusion, dropped frames, and several animals that cross. "Standard conditions" below means contrast and lighting like your Y-maze videos with nothing covering the animal. *Limit:* I write both the generator and the tracker, so synthetic data can show that the software does what I intended and that it has not regressed. It cannot show that it works on real animals.
2. **Real data from milestone 1 onward.**
   - *DeepLabCut open-field set* (CC-BY 4.0): 1,066 frames of 7 mice with nose, ears and tail base labelled by people. Used for real position, nose and heading error of the fast tracker.
   - *The empty seconds at the start of your plus-maze videos*, with the experimenter's foot and arm in view: real frames where the correct answer is "no animal".
   - *Still frames from your videos labelled blind.* An independent reviewer who has not seen the tracker's output marks, for several hundred sampled frames, whether an animal is visible and which zone it is in. This gives a real check on zone assignment without waiting for anyone.
   - *Sturman et al. 2020* (videos CC-BY 4.0): 24 plus-maze, 20 open-field and 29 forced-swim videos. Of the human scoring, I have so far confirmed only the forced-swim floating labels, and they sit in a GPL-3 repository, which we can use for testing but not redistribute.
3. **What does not exist publicly.** I found no open Y-maze or tail-suspension videos with human scoring, and no openly licensed set of same-coloured mice with verified identities. CalMS21 (CC-BY 4.0, over a million frames of mouse pairs) pairs a black with a white mouse and its body points were produced by software, so it suits training more than testing. **For your three assays, agreement with human scoring can only be reported if your lab supplies manual scores** (section 16). Identity will be tested on synthetic crossings and on clips whose contacts I review by hand, and the report will say that plainly.

**What is measured, and the bar for each**

| Question | Measure | Bar |
|---|---|---|
| Is the position right? | Distance from true body centre, in mm and as % of body length | Synthetic standard: median ≤ 2 mm, 95th percentile ≤ 10% of body length. Real open-field frames: median ≤ 5 mm. Each hard condition reported separately. |
| Does it know when it cannot see the animal? | Positions reported when no animal is present, on synthetic and on the real empty-arena seconds | Zero |
| Is the animal found? | Share of frames where a visible animal is found | ≥ 99.5% standard; reported per hard condition |
| Are nose and heading right? | Nose distance and heading error on real open-field frames; rate of front-back flips | Nose median ≤ 8 mm; heading median ≤ 15°; flips ≤ 0.5%. **If the nose bar is missed, nose-dependent assays require pose mode.** |
| Is distance travelled right? | Error against truth; distance credited to a motionless animal | Within 2% on synthetic; under 1 cm per minute for a motionless animal |
| Do doubtful frames point at the real errors, without crying wolf? | Share of large errors that fall in frames marked doubtful; share of all frames marked doubtful | ≥ 90% of large errors caught, **with ≤ 5% of frames marked** on standard conditions |
| Do identities hold? | Swaps that were not listed for review; contacts listed per hour of video | Zero unlisted swaps on synthetic crossings; review burden reported, and a result that lists most contacts is reported as a failure |
| Are the assay numbers right? | Time-in-zone and entry counts against truth | Synthetic: time within 1%, entries exact. Blind-labelled real frames: zone agreement ≥ 98%. Against your lab's manual scores, where supplied: intraclass correlation ≥ 0.90. |
| Is immobility right? | Agreement with human scoring per video | r ≥ 0.90 on the Sturman forced-swim labels; on your tail-suspension videos where scores are supplied |
| Is pose right? | Point error on **a setup the model was not trained on**, and on held-out frames after fine-tuning, against published results for the same data | General model: reported, no bar until the feasibility test shows what is achievable. Fine-tuned: within 1.5× of DeepLabCut's published error on the open-field set, at ≥ 30 frames per second without a GPU |
| Is it fast and light? | Frames per second, peak memory, start time, training time | Section 11 |

For scale, published agreement figures: two human raters r ≈ 0.96 on forced-swim floating (Sturman 2020); automated immobility r² = 0.87–0.90 (DBscorer); automated freezing r = 0.97 (VideoFreeze).

Where a bar is not met, the report will say so with the number.

**Independent review.** At the end of every milestone a separate reviewer with no knowledge of my work checks it against your brief and this document: reruns the evaluation, recomputes a sample of assay measures by hand from the raw tracks, and uses the interface as a new user would. This document went through that process; section 17 lists what changed.

## 13. Milestones

Each milestone ends with evaluation numbers, an independent review, a git commit, and a short report to you with the outcome first.

| # | Milestone | What you can do at the end | Proof |
|---|---|---|---|
| 0 | **Foundations and two feasibility tests** | Nothing visible yet. Exact-timestamp video reading, the project store, the synthetic video generator, the evaluation harness, automated tests. Feasibility: (a) train and run the small pose model on public data on the reference laptop; (b) measure the outline-based nose on real labelled frames. | Exact frame on every seek across all nine sample videos; harness runs; the two feasibility results reported, with any change to this plan they imply. |
| 1 | **Elevated plus maze, end to end** | Open a video, fit the plus-maze template, confirm trial start, check tracking, run, see path and heat map, export CSV. First Windows installer. | Position and "no animal" bars on synthetic and real data; zone agreement on blind-labelled frames from your three plus-maze videos; the two entry rules compared; speed, memory and installer size. |
| 2 | **Trust and review** | Confidence timeline, jump to doubtful frames, corrections, manual tracking and scoring, the two-minute validation check, manual-versus-automatic comparison, run record on every result, generated methods text. | Doubtful-frame bar including the 5% cap; reproducibility test; agreement statistics checked against hand calculation. |
| 3 | **Batch, and your other two assays** | Run a folder; pause, resume, survive a restart; results gallery; group summary export. Y-maze alternation. Tail suspension with four animals per video in separate compartments. | Stop-and-resume test; interface stays responsive during a batch; Y-maze arm sequences and tail-suspension immobility compared with a hand score (yours if supplied; otherwise a blind label by the reviewer on a sample). |
| 4 | **Assays that need only position, and the no-code assay builder** | Open field, zero maze, light/dark box, T-maze, water maze, Barnes maze path measures, place preference, forced swim, freezing; build a new assay without code. | Each measure tested against a worked example from its cited definition; Sturman open-field and forced-swim results compared with the human scoring available. |
| 5 | **Pose mode, and the assays that need the nose** | Label, train, run; import DeepLabCut and SLEAP labels and results; general mouse model. Novel object, object location, three-chamber, hole-board, Barnes hole visits. | Pose bars; import tests on real DeepLabCut and SLEAP projects; exploration time compared with manual scoring on a sample. |
| 6 | **Animals sharing an arena** | Two to four animals with identity, contact review, social measures with and without identity. | Zero unlisted swaps on synthetic crossings; swap rate and review burden on hand-reviewed real clips. |
| 7 | **Release** | Installers for three systems, in-app help, sample data, a first-run walk-through. | Clean-machine install on each system; a person who has never seen it reaches a plus-maze result unaided. |
| B | **Behaviour** (inserted 2026-11-20 at the owner's request, before milestone 7; plan in `docs/PHENOTYPING.md`, proposed) | Rule detectors (stretch-attend, head dips, rearing), classifiers the user trains and checks, behaviours of pairs, then discovery without labels, written into the behaviour layers that already exist. | Against three people's labels (Sturman 2020), CalMS21 for pairs, known drug effects for discovery; see the plan's section 5. |

Nose-dependent assays were to move earlier if the outline-based nose passed its bar in milestone 0. It passed on the one public dataset tested (`docs/research/feasibility-nose.md`), but they stay with pose mode in milestone 5, because they need validating against manual scoring on their own videos.

## 14. Where I am departing from the brief

1. **"Identity that does not swap."** Replaced with listing every possible swap for review, and an honest account of the review burden (6.2).
2. **"Import existing DeepLabCut/SLEAP models."** Labels and results yes; newer models yes; TensorFlow-era models no (6.3).
3. **"Real time."** I read this as processing speed on recorded video. Recording from a live camera is a different product, and I have left it out of this phase.
4. **Marble burying** is treated as end-of-test image counting, not tracking.
5. **Pose is not the default.** Most standard assays need only body centre and heading, which the fast tracker provides without training. Pose mode is for assays that need more (object exploration, social sniffing, rearing, grooming).
6. **"A typical laptop CPU with no GPU" for pose training** is a target I cannot yet promise; milestone 0 finds out.

## 15. Risks

| Risk | What I will do about it |
|---|---|
| The fast tracker fails on a setup I have not seen (heavy bedding, water reflections, animal matching the floor) | The learned finder in pose mode does not depend on it. The confidence score makes failure visible. Real data enters the evaluation from milestone 1. |
| The outline-based nose is not accurate enough | Measured in milestone 0. If it fails, nose-dependent assays require pose mode, and the plan already orders them that way. |
| A general mouse pose model trained only on openly licensed data is not good enough | Measured in milestone 0 and 5. The fallback, labelling 50–200 frames, is the normal workflow in DeepLabCut and SLEAP today. |
| Pose training is too slow without a GPU | Measured in milestone 0. If so, the documentation says plainly that training wants a GPU or patience, and running a trained model stays fast. |
| I can only test on Windows from this machine | macOS and Linux testing needs a hosted repository with automated builds (section 16). Until then, those systems are untested and I will say so. |
| Installer signing | Unsigned installers trigger warnings on Windows and macOS. Free signing exists for open-source projects on Windows. Apple charges a yearly fee, with a waiver for some educational institutions according to a 2018 report; current terms are unchecked. Both need an account in your or your institution's name. |
| Synthetic tests pass and real animals fail | Section 12 separates the two and reports real data from milestone 1. |

## 16. What I need from you

**To approve the design**, nothing below is required. But three items limit what I can honestly report, so they are listed with the point at which they start to matter.

| # | What | When it starts to matter | If I do not have it |
|---|---|---|---|
| 1 | **Manual scores for your sample videos** (plus-maze arm times and entries; Y-maze arm sequences; tail-suspension immobility), or EthoVision/ANY-maze output for the same animals | Milestone 1 (plus maze), milestone 3 (the other two) | I report agreement with blind labels of sampled frames only, and say that agreement with your lab's scoring is untested. |
| 2 | **Real dimensions** of your plus maze, Y-maze and tail-suspension box | Milestone 1 | Distances and speeds for your videos are reported in pixels. |
| 3 | **A hosted repository** (GitHub or similar; it can be private) | Milestone 1 | I can build and test on Windows only. macOS and Linux remain untested. |
| 4 | **Licence**: BSD-3-Clause as argued in section 4, or GPL-3, which would also allow reusing code from ezTrack and idtracker.ai. And, if BSD: do you accept my recommendation to make our own FFmpeg build before public release? | Before any public release | I proceed with BSD-3-Clause and the standard FFmpeg build, and nothing is published. |
| 5 | **Scope**: I am assuming mice and rats, recorded video only. | Now | I proceed on that assumption. |
| 6 | **People**, later: someone to hand-score a few videos if item 1 is unavailable, and someone who has never seen the application for the first-run test | Milestones 3 and 7 | Those two proofs are done by an independent software reviewer, which is weaker. |
| 7 | **Name** ("Vole" is a placeholder) and whether one of your sample videos may ship as the first-run example | Milestone 7 | I use a public video and keep the placeholder. |

## 17. What the independent review changed

A reviewer with no knowledge of my work checked the first draft against your brief and repeated several measurements on your videos. Its verdict was "approve with changes". The changes made:

- **Accuracy bars** that could be met trivially (by marking everything doubtful) now have caps; bars with no data behind them now say what data they need; real data moved into milestone 1; bars added for distance, nose, immobility and training time.
- **The track now stores the body outline**, and the default zone rule changed from "80% of the body" to body centre with an entry depth, so the same rule works for every tracking method.
- **Pose mode gained its own animal finder**, so it no longer depends on the fast tracker succeeding. Two feasibility tests were added to milestone 0.
- **Milestones reordered**: nose-dependent assays now come with pose mode; tail suspension moved earlier with your other two assays.
- **Claims corrected**: statements about other tools that went beyond what I had read were removed or narrowed; the decode speed is now given per core; dropped-frame counts now cover all nine videos.
- **Requests to you made explicit** (section 16), including that testing on macOS and Linux needs a hosted repository.
- Assay definitions tightened (plus-maze centre time and entry shares, Y-maze duration and same-arm returns, tail-suspension swinging, rat forced swim).

Not changed, with reasons: the reviewer suggested the licence nuance undermines BSD. I kept BSD and turned the FFmpeg question into a decision for you with a recommendation, because the remedy is a build step, not a different licence.
