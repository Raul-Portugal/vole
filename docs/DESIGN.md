# Design: an open, free rodent behavior analysis platform

Status: **proposal, awaiting approval.** Nothing has been built yet.
Working name: **Vole** (a placeholder; see "Decisions I need from you").
Date: 2026-11-12.

How to read the evidence in this document. A number marked **measured** was produced on this project's reference laptop (Intel i5-13450HX, 16 GB RAM, Windows 11) from the sample videos in `20261012/`. **Published** means taken from the cited project's own documentation or paper. **Unverified** means I believe it but have not checked it. The research records behind each claim are in `docs/research/`.

---

## 1. What we are building, in one paragraph

A desktop application that takes a folder of rodent videos and produces assay results a reviewer will accept. It finds the animal quickly on an ordinary laptop, lets the user see and correct what it found, computes the standard measures for the standard assays using documented and adjustable definitions, and exports open files together with a complete record of how each number was produced. A second mode adds multi-body-part pose estimation for the assays that need it. It is free, open source, and installs with one download.

## 2. What the existing tools taught me

I read the source code of the main open tools rather than their descriptions. The pattern is consistent: each solves one part well, and the gaps between them are where users suffer.

| Tool | What it does well | Where it falls short for our users |
|---|---|---|
| **ezTrack** (GPL-3) | Simple background-difference tracking; region masks; cable removal by a morphological filter. | Position is the centre of mass of the brightest fraction of the difference image, so it **always reports a position, even when the animal is absent or hidden**. One animal, no heading. Runs as notebooks; most of its issue tracker is installation trouble. |
| **AnimalTA** (MIT) | The best correction screen of the classical tools: swap identities, interpolate, jump to lost frames, re-track a section. Real-unit size filters. | No appearance model, so identity after contact is repaired by hand. |
| **idtracker.ai** (GPL-3) | Identity for many animals by training a network on the video itself. | Needs a GPU in practice (its own install test takes 10–50 min on CPU), needs animals to separate cleanly, built for fish and flies. |
| **TRex** (AGPL-3) | Very fast; outline-based head and tail. | Requires a conversion step; hundreds of parameters; no mice in its validation. |
| **OptiMouse** (no licence file) | The strongest non-neural nose and tail finder: peel the outline to remove the tail, then take the farthest point as the nose, then repair flips. | MATLAB; unmaintained. |
| **DeepLabCut 3** (LGPL-3) | Mature labelling-training-refinement loop; large user base. | Full-frame ResNet-50 on CPU runs at about 3–7 frames per second (published). Installation, GPU drivers and labelling-window crashes dominate its issue tracker. No assay measures. |
| **SLEAP** (BSD-3-Clause-Clear) | Fast labelling; good multi-animal tooling. | Same installation pain; its own documentation says some videos are "not reliably seekable". No assay measures. |
| **SimBA** | Assay and classifier layer on top of pose. | Requires pose from another tool first; academic-use-only licence. |
| **EthoVision, ANY-maze** | Complete workflow, trusted conventions. | Paid. |

Four conclusions drive the design:

1. **No open tool reports how sure it is, frame by frame.** Users cannot find the bad frames without watching the whole video. We will score every frame and send the user straight to the doubtful ones.
2. **The tracker must be able to say "I cannot see the animal".** A gap that is visible and fixable is safe. A confident wrong position is not.
3. **Speed is not the hard part.** A deliberately naive tracker ran at 335 frames per second on your 1280×720 videos (**measured**), eleven times faster than real time. We can spend that margin on robustness.
4. **Installation is the most common complaint about every open tool.** A tool that needs conda, a GPU driver, or a notebook has already lost most biologists.

## 3. What your own videos showed

I examined the nine sample videos (three each of elevated plus maze, Y-maze, tail suspension).

- **Dropped frames are real.** `YMaze_MIR369` is missing 464 frames, 15.5 s of 497 s (**measured**). Software that computes time as frame number ÷ 30 would misreport every duration and speed by 3%. All timing in this application comes from the timestamp stored with each frame.
- **Dark animal on dark floor.** In the plus maze the black mouse spends most of its time in dark closed arms. The naive tracker still found it in 99.3% of frames (**measured**; I inspected only 12 overlays by eye, so this is a feasibility signal, not an accuracy figure).
- **Things that are not the animal.** The experimenter's foot is in frame at the start of the plus-maze videos; lamps produce glare on both sides of the Y-maze; a cable crosses the image.
- **Several animals in one frame, physically separated.** Each tail-suspension video holds four mice in four compartments. This is the common, easy kind of "multi-animal" and deserves first-class support.
- **Decoding is cheap.** Indexing every frame timestamp of an 8-minute video takes 0.4 s; decoding to greyscale runs at about 900 frames per second; jumping to an arbitrary frame takes 27 ms (**measured**).

## 4. The stack, and why

| Layer | Choice | Why this and not the alternatives |
|---|---|---|
| Language | Python 3.12 | The people who will extend and audit this are scientists who read Python. The heavy work runs inside compiled libraries, and the measured speed leaves a wide margin. |
| Interface | Qt 6 through PySide6 (LGPL), with our own video canvas | Native on all three systems; no browser engine to start; one language for the whole program. DeepLabCut and SLEAP use the same toolkit, so contributors exist. We will **not** use Qt's built-in video player, which is documented as not frame-exact, and not build on napari, which is heavy and is the source of many DeepLabCut labelling complaints. |
| Video | PyAV (FFmpeg) with a per-video timestamp index | Frame-exact seeking and true timestamps. OpenCV's video reader has a long-standing open bug on inexact seeking (errors up to 33 frames reported on variable-frame-rate files). |
| Image processing | OpenCV (Apache-2.0) and NumPy/SciPy (BSD) | Standard, fast, permissive. |
| Neural inference | ONNX Runtime (MIT) | About 20 MB, no GPU driver needed, runs on every laptop, and uses a GPU when one is present. |
| Neural training | PyTorch (BSD), **downloaded on demand** | Training needs it; most users never train. Keeping it out of the base download keeps installation small and startup fast. |
| Project store | SQLite for the project and job list; one HDF5 file per video for frame-by-frame data | SQLite survives crashes and interrupted runs. The per-video file follows the layout of the `movement` package (BSD), so it opens directly in Python and R tools that already exist. |
| Packaging | One installer per system (PyInstaller or Briefcase, decided by a trial in milestone 1), plus `pip`/`uv` for people who prefer it | No conda, no terminal, no driver step. |

**Licence: BSD-3-Clause** for our source code. It matches the tools we most want to interoperate with (`movement`, `sleap-io`, napari, the NWB pose extension) and lets anyone, including core facilities and companies, build on it.

What this choice rules out, stated plainly:

- We cannot copy code from ezTrack, idtracker.ai, BehaviorDEPOT or Pathfinder (GPL-3), TRex or DeepLabCut-live (AGPL-3). We reimplement ideas, which is allowed, and credit them.
- We cannot use the Ultralytics YOLO models (AGPL-3 or paid).
- We cannot bundle the DeepLabCut "SuperAnimal" mouse weights: their model card restricts them to academic, non-commercial use and forbids redistribution. Users may download them themselves.
- **One nuance on FFmpeg.** The standard PyAV download reports its FFmpeg as LGPL but includes the x264 and x265 encoders, which are GPL code (**measured** from the binary). Our source stays BSD, and BSD code may be shipped alongside GPL code, so an installer that bundles that build is distributed under GPL-compatible terms. This costs users nothing. We will not use those two encoders ourselves: review videos will be written with the operating system's own H.264 encoder where there is one, and VP9 otherwise.

## 5. Architecture

The program is a library with an interface on top, not an interface with code behind the buttons. Everything the application can do is also callable from a script or the command line, which is what makes batch runs, automated testing and reproducibility possible.

```
 ┌──────────────────────────── Interface (Qt) ─────────────────────────────┐
 │  Guided flow · video canvas · review · results · assay builder         │
 └───────────────▲──────────────────────────────────────▲─────────────────┘
                 │ reads results, sends requests         │ progress
 ┌───────────────┴───────────────┐        ┌─────────────┴────────────────┐
 │ Project store                 │◄──────►│ Worker processes (batch)     │
 │ SQLite: videos, arenas, runs, │        │ one video each, restartable  │
 │ jobs · per-video track files  │        └─────────────┬────────────────┘
 └───────────────▲───────────────┘                      │
                 │                                      ▼
 ┌───────────────┴──────────────────────────────────────────────────────┐
 │ Core library (no interface code)                                    │
 │ video → tracking (classical · pose · manual) → tracks + confidence  │
 │      → zones and events → assay measures → export                   │
 │ calibration · quality checks · agreement statistics · provenance    │
 └──────────────────────────────────────────────────────────────────────┘
```

**Separate processes for heavy work.** Tracking and training run in worker processes. The interface never waits on them, and a crash on a corrupt video cannot take the application down. Each job's state lives in the project database, so closing the lid or losing power costs at most the video in progress.

**One data model for every tracking method.** Whatever produced it, a track is the same thing: for each frame, a timestamp; for each animal, a set of named points with a confidence each; plus body outline measures (area, long-axis direction, length, width). The fast classical tracker fills in "body centre", "nose" and "tail base"; a pose model fills in more points; manual tracking fills in whatever the user clicked. Every assay measure reads this one structure, so it never needs to know which method ran.

**Room for deep phenotyping later.** Alongside the points, each video carries any number of *behaviour layers*: lists of time intervals with a label, an animal, and a source. Manual scoring is one layer. Automatically detected immobility is another. A future supervised classifier or an unsupervised syllable model (B-SOiD, VAME, Keypoint-MoSeq style) simply writes another layer, and the comparison, plotting and export tools already work on it. Tracks export to the formats those tools read today.

**Coordinates are stored raw.** Pixel positions are never overwritten. Calibration, smoothing and corrections are stored as separate, reversible steps, so any result can be recomputed and any correction undone.

## 6. Tracking

### 6.1 General detection: fast, no GPU, the default

Analysis is done on recorded video, so the tracker may look at the whole recording before deciding anything. That is a large advantage over live tracking and the design uses it.

1. **Learn the empty arena.** Sample about 100 frames spread across the video and take, for each pixel, a robust typical value and its normal variation. For a dark animal on a lighter floor a high percentile is used instead of the median, so an animal that sits still for most of the recording does not get absorbed into the background (a failure ezTrack's own documentation warns about). The user may also supply an empty-arena image.
2. **Score each pixel by how unusual it is**, relative to that pixel's own normal variation and after correcting each frame for overall brightness changes. This is what handles uneven lighting: a patch of glare flickers a lot and is automatically trusted less; a dark closed arm is quiet, so even a small darkening counts.
3. **Find the animal as a shape, not a brightness blob.** Connected regions are kept only if their size in real units is plausible for the species. The search starts near where the animal was expected and widens to the whole arena if nothing is found. If nothing plausible exists, the frame is recorded as "not found".
4. **Strip what is not body.** Thin structures (tail, implant cable, reflections along a wall edge) are separated from the body by a width filter sized from the animal. The body centre is computed without the tail, which keeps it stable.
5. **Heading, nose and tail base** from the outline: locate the tail base where the tail was stripped, take the nose as the farthest point along the body from it, then resolve front-versus-back over the *whole* track at once using movement direction and continuity, so one bad frame cannot flip the animal.
6. **Score every frame.** Each frame gets a confidence from: size compared with this animal's usual size, how many competing candidates there were, how far it jumped, and whether shapes merged. Frames are labelled *good*, *doubtful*, *not found* or *corrected by user*.
7. **Detect when the trial starts.** The analysis window begins when the animal is present and nothing large and foreign (a hand, a foot) is in the arena, or at a time the user sets. The window length is fixed by the assay (for example 5 minutes).

Gaps are never silently filled. Short gaps may be interpolated up to a limit the user can see and change, and interpolated frames stay marked as such in every export.

### 6.2 More than one animal

- **Animals in separate compartments** (four tail-suspension mice, several open fields under one camera): each compartment is tracked independently, identity comes from the compartment, and a swap is impossible. This is built first.
- **Animals sharing an arena:** predict each animal's next position, assign shapes to animals by best overall match, detect when shapes merge, split merged shapes where possible, and end the track fragment at any contact that cannot be resolved. Fragments are then joined across the whole video using motion, size, and any visible difference between animals.

**I will not promise "identity that never swaps", because nobody can keep that promise for same-coloured mice on a laptop CPU.** idtracker.ai and TRex report 95–99.98% on their own videos with a GPU, and neither validated on mice. What I will promise is stronger in practice: **every contact where a swap could have happened is listed for review, with a one-click swap**, and the application reports how many such contacts there were. The evaluation will count unflagged swaps, and the target is zero. Pose mode later adds appearance-based identity for those with a GPU.

### 6.3 Pose mode: several body parts per animal

The slow part of DeepLabCut and SLEAP on a CPU is running a large network over the whole frame. We avoid it:

- The fast tracker finds the animal; the network sees only a small crop around it (256×256).
- The network is a small modern keypoint model of the RTMPose family (Apache-2.0), run through ONNX Runtime. The published figure is about 4.5 ms per crop on a desktop CPU; our target is at least 30 frames per second on the reference laptop, to be measured.
- We write this model ourselves in plain PyTorch (a few hundred lines) rather than depend on the MMPose toolbox, whose last release was January 2024.
- **Labelling:** choose a skeleton preset or define one; the application proposes varied frames to label, then after a first model proposes the frames it is least sure of; predictions are pre-filled so the user corrects rather than clicks from scratch.
- **Training** runs in the background with progress shown, and finishes by reporting error on frames it never saw, in pixels and millimetres. Works on CPU (slower) and on NVIDIA or Apple GPUs.
- **A general mouse model** trained by us on openly licensed data, so common top-view setups work with little or no labelling. How good this can be is a research question; milestone 5 measures it.

**Importing from DeepLabCut and SLEAP.** I checked what is actually feasible:

| What | Supported? |
|---|---|
| DeepLabCut and SLEAP **labelled frames** | Yes. Both formats are documented and I have their exact layouts. Users keep their labelling investment and retrain in our model. |
| DeepLabCut and SLEAP **tracking results** (their output files) | Yes, and this is the biggest win: a lab with a working pose pipeline can use our assay measures, review tools and exports immediately. |
| **Trained models** from SLEAP's new PyTorch engine and from Lightning Pose | Yes, through their ONNX export. |
| **Trained models** from DeepLabCut 3 (PyTorch) | Through a small converter that requires DeepLabCut to be installed. DeepLabCut has no ONNX export of its own. |
| **Trained models** from DeepLabCut 2 or SLEAP 1 (TensorFlow) | **No.** There is no dependable way to run them without TensorFlow, and I would rather say so than ship something fragile. Their labels still import. |

### 6.4 Manual tracking and scoring

- **Manual tracking:** click the animal on every Nth frame; the application interpolates between clicks.
- **Manual behaviour scoring:** hold or toggle keys while the video plays at any speed, as in BORIS.
- **Side-by-side comparison** of manual and automatic results on the same timeline, with: position error (median, 95th percentile); for scored behaviours, per-video totals compared by correlation, intraclass correlation and Bland–Altman limits, and moment-by-moment agreement by Cohen's kappa and by event precision and recall. This is how a user validates the automation on their own setup, and it produces the table a reviewer asks for.

### 6.5 Behaviours that are not positions

Immobility in tail suspension and forced swim, and freezing in fear conditioning, are measured from how much the image changes inside the animal's compartment, with a threshold and a minimum duration. These are a third kind of signal next to position and pose, and write into the same behaviour layers.

## 7. Arenas and assays

**Arena templates.** Each standard apparatus is a shape with handles (a plus with four arms and a centre; a Y with three arms and a centre; a circle with quadrants and a platform; a rectangle with a centre zone) that the user drags to fit a frame of their video. Entering one real dimension, such as arm length, calibrates pixels to centimetres in the same step. A four-corner fit corrects for a camera that is not directly overhead. Zones are drawn on the floor, not on wall tops.

**Assay definitions are data, not code.** An assay is a readable file that names the zones it needs, the rule for being "in" a zone, and the measures to compute. The built-in assays are written in this same format, so a user who builds a new assay in the editor (draw zones, pick measures from a list, combine them with a simple formula such as `(novel − familiar) / (novel + familiar)`) gets exactly what the built-in ones get. Assay files can be shared between labs.

**Zone entry rules are the main place the field disagrees**, so they are explicit and adjustable per assay:

- **which part of the animal counts:** body centre (EthoVision's default); nose; a chosen percentage of the body area inside the zone (ANY-maze's approach, where 80–85% stands in for "all four paws"); or any/all tracked points;
- **how far past the boundary** the animal must go before it counts as having left (an exit distance), and **how long** a visit must last to count. Without these, an animal sitting on a line generates dozens of false entries. SimBA's zone analysis has neither, and ANY-maze's own documentation warns about the same problem with centre-point crossings.

**Distance travelled has the same trap.** Summing raw frame-to-frame steps counts tracking jitter as movement, so a sitting animal "walks". ezTrack sums raw steps; EthoVision offers smoothing and a minimum-distance filter whose two modes give different totals. We will apply a stated smoothing and minimum step, show both in the recipe, and report the raw sum beside it.

**Why this care is warranted.** Sturman et al. (2020) ran the same animals through three systems and found significantly different distances, different rearing counts between every pair of systems, and a drug effect on head dips that one commercial system missed and human scorers found. Differing definitions and thresholds, not differing animals, produced those differences.

**Every measure is documented in the application**: its definition, its formula, the citation it follows, and the settings that affect it. The application can write a methods paragraph for a run stating all of them. Where two conventions are both common, **both are exported under unambiguous names** rather than one being chosen silently.

Proposed defaults for the assays where conventions differ most (all adjustable; full detail and citations in `docs/research/assay-conventions.md`):

| Assay | Default | The alternatives the field uses |
|---|---|---|
| Elevated plus maze | 5 min. Arm entry when 80% of the body (tail excluded) is in the arm, the "four paws" rule of Walf & Frye 2007. Open-arm time reported both as a share of arm time and as a share of the whole test. | Body centre; centre as its own zone or not. |
| Y-maze, spontaneous alternation | Alternation % = alternations ÷ (arm entries − 2) × 100, counted over overlapping triplets. Same entry rule as above. Same-arm returns counted and reported separately. Videos with very few entries are flagged. | A denominator without the −2 (Prieur & Jadavji 2019 as written); 5 or 8 min; whether a same-arm return is an entry. |
| Open field | Centre = the central 50% of floor area; distance, centre time, entries, latency, wall-zone share. | Central 25%; a fixed band from the wall in cm. |
| Novel object | Exploration = nose within 2 cm of the object and pointed at it, not climbing on it. Discrimination index (novel − familiar) ÷ (novel + familiar) and recognition index both reported. Animals under 20 s total exploration flagged (Lueptow 2017). | 3 cm; fixed time versus fixed exploration. |
| Tail suspension, forced swim | Immobility from change in the animal's outline over a fixed time interval, so the threshold does not depend on frame rate (a documented trap in EthoVision). Tail suspension: all 6 min. Mouse forced swim: last 4 of 6 min. | Thresholds; minimum bout; scoring window. These must be validated against manual scoring on each setup, which section 6.4 makes easy. |
| Morris water maze | Latency, path length, speed, mean distance to platform (Gallagher's proximity measure, which Maei et al. 2009 found the most sensitive), target-quadrant share, platform crossings, wall-zone share. | Wall-zone width; crossing radius; probe length. |
| Three-chamber | Chamber time and entries, **and** nose time in a 3–5 cm zone around each cup. Preference indices offered. | Chamber time alone. |

Also planned: elevated zero maze, Y-maze novel-arm, T-maze, Barnes maze, object location, light/dark box, fear-conditioning freezing, conditioned place preference, hole-board. Search-strategy classification for the water and Barnes mazes is a later addition.

*Marble burying is not a tracking assay.* The standard measure is a count of marbles at least two-thirds buried at the end of the test. I propose a simple image-based counting aid late in the plan, not a tracker.

## 8. Batch runs and visual confirmation

- **Batch:** add a folder; the arena from one video is proposed for the rest, and the application checks each video's background against it and warns if the camera or maze moved. Jobs run in parallel on spare cores, can be paused, and resume after a restart.
- **Results gallery:** one card per video showing the path over the arena, a heat map, and a quality score, sorted worst first. A wrong video is visible at a glance.
- **Review screen:** the video with the overlay, a timeline coloured by confidence, and a "next doubtful frame" key. Fixes: drag a point, swap two animals from here on, mark a span as not visible, or re-track a span with different settings. Measures update immediately.
- **Overlay videos** for records and presentations.

## 9. Scientific trust

- **Every result carries its full recipe:** all settings, the software version and exact code revision, a fingerprint of the video file, the arena and calibration, and a fingerprint of any model used. The same recipe on the same video gives the same numbers; this is tested automatically.
- **Results go stale visibly.** If a setting changes, results computed with the old setting are marked out of date rather than silently mixed with new ones.
- **Exports:** tidy CSV for Excel, Prism and R (one row per animal per measure, and one row per frame for raw tracks); a recipe file beside every export; the per-video track file readable by `movement` and xarray; NWB and DeepLabCut-format export for other pipelines.

## 10. Interface

The first screen asks one question: *what do you want to analyse?* From there a single guided path, always visible on the left:

**Videos → Assay → Arena → Check tracking → Run → Review → Results**

- Each step shows one thing to do and a live preview of its effect on the user's own video.
- Tracking starts from automatic settings. Most users will see one control ("the animal is darker / lighter than the floor") and a preview; the rest sits behind "Advanced".
- Words are the user's, not ours: "Find the animal", not "segmentation threshold".
- Errors say what happened and what to do next.
- Nothing blocks: long operations show progress and can be cancelled. Everything can be undone.
- Visual style: quiet neutral colours with one accent, generous spacing, light and dark themes.

I will check every screen myself from screenshots at each milestone and fix what looks wrong before reporting.

## 11. Efficiency targets

| Measure | Target on the reference laptop | Basis |
|---|---|---|
| Start to first window | under 2 s | Neural libraries are loaded only when used |
| General detection, one animal, 720p | at least 5× real time on one core | Naive version: 11× (**measured**) |
| Memory, one-hour 1080p video | under 500 MB | Frames are streamed, never held |
| Opening a one-hour video | under 5 s | Timestamp index: 0.4 s per 8 min (**measured**) |
| Jump to any frame | under 100 ms, exact frame every time | 27 ms (**measured**); my test script hit the exact frame 28 times in 30, which the real video layer must make 30 in 30 |
| Base download | under 300 MB | To be measured in milestone 1 |

## 12. How accuracy will be measured

An evaluation harness is built in the first milestone and run on every change. Its results are stored with history, so accuracy cannot quietly get worse.

**Sources of ground truth**

1. **Synthetic videos with exact answers.** An articulated mouse shape moved along known paths over *real* empty-arena backgrounds (including those recovered from your videos). Difficulty is controlled: contrast down to dark-on-dark, lighting drift, glare, shadows, a cable, reflections, occlusion, dropped frames, and several animals that cross. Because the path is known, the correct assay measures are known too.
2. **Public real data with human labels**, all CC-BY 4.0: the DeepLabCut open-field set (1,066 labelled frames, 7 mice); Sturman et al. 2020 (24 plus-maze, 20 open-field and 29 forced-swim videos with human scoring); CalMS21 (over a million frames of mouse pairs with body points and behaviour labels).
3. **Your videos.** They have no ground truth yet. See "Decisions I need from you".

**What is measured, and the bar for each**

| Question | Measure | Acceptance bar |
|---|---|---|
| Is the position right? | Distance from true body centre: median and 95th percentile, in mm and as % of body length | Median ≤ 2 mm and 95th percentile ≤ 10% of body length on standard synthetic conditions; reported separately for each hard condition |
| Does it know when it cannot see the animal? | Frames with a reported position when no animal is present | Zero |
| Is the animal found? | Share of frames where a visible animal is found | ≥ 99.5% standard; reported per hard condition |
| Is heading right? | Angular error; rate of front-back flips | Median ≤ 15°; flips ≤ 0.5% of frames |
| Do identities hold? | Swaps per animal-hour; share of swaps that were flagged for review | Zero unflagged swaps |
| Are the assay numbers right? | Error in time-in-zone and entry counts against truth | Synthetic: time within 1%, entries exact. Real: intraclass correlation ≥ 0.90 against human scoring |
| Are doubtful frames really the bad ones? | Share of large errors that fall in frames marked doubtful | ≥ 90% |
| Is pose right? | Point error on held-out frames, compared with published results on the same data | Within 1.5× of DeepLabCut's error on the open-field set, at ≥ 30 frames per second on CPU |
| Is it fast and light? | Frames per second, peak memory, start time | Section 11 |

For scale, published agreement between automated and human scoring: two human raters r ≈ 0.96 on forced-swim floating (Sturman 2020); automated immobility r² = 0.87–0.90 (DBscorer); automated freezing r = 0.97 (VideoFreeze).

Where a bar is not met, the report will say so with the number.

**Independent review.** At the end of every milestone a separate reviewer with no knowledge of my work checks it against your brief and this document: reruns the evaluation, recomputes a sample of assay measures by hand from the raw tracks, and uses the interface as a new user would.

## 13. Milestones

Each milestone ends with: evaluation numbers, an independent review, a git commit, and a short report to you with the outcome first.

| # | Milestone | What you can do at the end | Proof |
|---|---|---|---|
| 0 | **Foundations** | Nothing visible yet. Exact-timestamp video reading, the project store, the synthetic video generator, the evaluation harness, automated tests on Windows, macOS and Linux. | Frame-exact seeking 100% on all sample videos including those with dropped frames; harness runs and reports. |
| 1 | **Elevated plus maze, end to end** | Open a video, fit the plus-maze template, check tracking, run, see path and heat map, export CSV. First installer. | Position and zone-measure bars on synthetic plus-maze videos; results on your three plus-maze videos shown to you with overlays; speed and memory figures. |
| 2 | **Trust and review** | Confidence timeline, jump to doubtful frames, corrections, manual tracking and scoring, manual-versus-automatic comparison, full recipe on every result, generated methods text. | "Doubtful frames are the bad ones" bar; reproducibility test; agreement statistics checked against hand calculation. |
| 3 | **Batch** | Run a folder; pause, resume, survive a restart; results gallery sorted worst first; group summary export. Y-maze added as the second assay to prove the assay engine is general. | Kill-and-resume test; no interface stalls longer than 100 ms during a batch; Y-maze alternation checked against a hand count on your videos. |
| 4 | **Assay breadth and the no-code assay builder** | The remaining assays, including tail suspension with four animals per video; build a new assay without code. | Each measure tested against a worked example from its cited definition; Sturman plus-maze, open-field and forced-swim results compared with human scoring. |
| 5 | **Pose mode** | Label, train, run; import DeepLabCut and SLEAP labels and results; general mouse model. | Pose bar on the DeepLabCut open-field set; import round-trip tests on real DeepLabCut and SLEAP projects; CPU speed. |
| 6 | **Animals sharing an arena** | Two to four animals with identity, contact review, social-assay measures. | Zero unflagged swaps on synthetic crossings; swap rate on CalMS21 pairs reported. |
| 7 | **Release** | Signed installers for three systems, in-app help, sample data, a first-run walk-through tested on someone who has never seen it. | Clean-machine install test on each system; a new user reaches a plus-maze result without help. |
| Later | Deep phenotyping | Supervised classifiers and unsupervised behaviour discovery, written into the behaviour layers that already exist. | Not in this phase. |

Installers are built from milestone 1 onward so that packaging problems surface early, not at the end.

## 14. Where I am departing from the brief

You asked me to say where I disagree.

1. **"Identity that does not swap."** Replaced with "no swap goes unflagged", for the reasons in 6.2.
2. **"Import existing DeepLabCut/SLEAP models."** Labels and results yes; newer models yes; TensorFlow-era models no (6.3).
3. **"Real time."** I read this as *processing speed* on recorded video. Recording from a live camera is a different product with different failure modes, and I have left it out of this phase.
4. **Marble burying** is treated as end-of-test image counting, not tracking (section 7).
5. **Pose is not the default.** Most standard assays need only body centre and heading, which the fast tracker provides in a fraction of the time and with no training. Pose mode is for assays that need it (object exploration, social sniffing, rearing, grooming).

## 15. Risks

| Risk | What I will do about it |
|---|---|
| Classical tracking fails on a setup I have not seen (very low contrast, heavy bedding, water reflections) | Synthetic hard conditions from the first milestone; pose mode as the fallback; the confidence score makes failure visible instead of silent. |
| A general mouse pose model trained only on openly licensed data is not good enough | Measured in milestone 5. The fallback, labelling 50–200 frames, is the normal workflow in DeepLabCut and SLEAP today. |
| Installer size or signing costs | Size is measured from milestone 1. Free signing exists for open-source projects on Windows; Apple waives its fee for educational institutions in some countries. |
| Metric definitions that differ from what a lab expects | Every definition is shown, cited and adjustable; defaults follow the most cited convention. |

## 16. Decisions I need from you

None of these blocks approving the design. The first two improve the very first milestones.

1. **Ground truth for your sample videos.** Do you have manual scores, or EthoVision/ANY-maze output, for these animals (plus-maze arm times and entries, Y-maze arm sequences, tail-suspension immobility)? They would let me report accuracy on real data from your own setup.
2. **Real dimensions** of your plus maze, Y-maze and tail-suspension box (arm length and width are enough).
3. **Species and scope.** I am assuming mice and rats, recorded video only (no live camera). Correct?
4. **Licence.** BSD-3-Clause, as argued in section 4. Say so if you would prefer a copyleft licence (GPL-3), which would also allow reusing code from ezTrack and idtracker.ai.
5. **Name.** "Vole" is a placeholder.
6. **Publishing.** Work stays in a local git repository until you tell me where it should be published.
7. **Demo data.** May one of your sample videos ship with the application as the first-run example, or should I use a public one?
