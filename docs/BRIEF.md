# Project brief: an open, free rodent behavior analysis platform

*The owner's brief, recorded verbatim on 2026-11-12. Milestone reviews check the work against this document and `DESIGN.md`.*

## Why this exists

I'm a researcher who wants to give the behavioral neuroscience community a tool that is accurate, fast on ordinary laptops, pleasant to use, and completely free. Today, labs juggle several tools: one for simple centroid tracking, another for pose estimation (DeepLabCut, SLEAP), another for assay scoring (ezTrack, SimBA, ToxTrac), and often paid software (EthoVision, ANY-maze) for everything else. Many students and small labs can't afford the paid tools or can't set up the free ones. The people who will use this are biologists, not software engineers. They need results they can trust, publish, and defend to a reviewer.

## Your role

You are the owner, architect, and long-term maintainer of this codebase, and its design is up to you. This is your project. I have listed the needs I know about below, but I'm not prescribing the stack, the architecture, the UI framework, or the tracking methods. Choose what gives the best software, and tell me why in a short design document. If you think one of my ideas is wrong, say so and do the better thing.

## What the software must do well

**Tracking that is correct.** This is the foundation. Everything else is worthless if the coordinates are wrong.
- A general detection mode (animal position, body outline, orientation, maybe head/tail) that runs in real time or faster on a typical laptop CPU with no GPU.
- A multi-body-part pose mode (in the spirit of DeepLabCut or SLEAP): label frames, train or fine-tune, and run inference. GPU is welcome here, but it should still work on a laptop, even if slower. If you can import existing DeepLabCut/SLEAP models or labels, that's a big win.
- Robustness to the real world: uneven lighting, reflections, bedding, cables from implants, dark-on-dark animals, occlusion, and more than one animal (social assays need identity that does not swap).
- Manual tracking and manual behavior scoring, with a side-by-side comparison against automatic results and agreement metrics, so users can validate the automation on their own setup.

**Assays.** Support a broad set of standard assays out of the box, including elevated plus maze, open field, Y-maze (spontaneous alternation), T-maze, Barnes maze, Morris water maze, novel object recognition, three-chamber social interaction, light/dark box, tail suspension test, forced swim test, marble burying, and others you think a behavioral lab would expect. Design the system so a user can define a new arena or assay (zones, rules, metrics) without writing code. Metric definitions must match the published conventions, be documented in the app, and be configurable where the field disagrees (for example, what counts as an "entry" into an arm).

**Batch processing and visual confirmation.** Users will run hundreds of videos. Batch runs must be resumable and must not hang the UI. After each run, the user needs fast visual proof that tracking was right: overlay videos, trajectory plots, heatmaps, and a way to jump straight to low-confidence or suspicious frames and fix them.

**Scientific trust.** Calibration from pixels to real units. Every result saved with the exact parameters, software version, and model that produced it. Exports in open formats (CSV, plus something richer for raw tracks) that work with R, Python, Prism, and Excel. Results must be reproducible.

**Design and usability.** The interface should feel calm, modern, and obvious to a biologist who has never seen it. A first-time user should get from "I have a video" to "I have a validated EPM result" without reading a manual. Good defaults, clear errors, no jargon where plain words work.

**Efficiency.** Fast startup, modest memory use, efficient video decoding, and long videos (an hour or more at high resolution) that do not exhaust a laptop.

**Later, not now: deep phenotyping.** Unsupervised behavior discovery and syllable analysis (in the spirit of B-SOiD, VAME, Keypoint-MoSeq) and supervised behavior classifiers. Design the data model so this fits later, but do not build it in the first phase.

**Free and open.** Choose an open-source license and only depend on libraries whose licenses are compatible with it. Easy install on Windows, macOS, and Linux matters as much as features.

## How I'd like you to work

**Research first.** Before you design, study how the existing open tools work (DeepLabCut, SLEAP, ezTrack, SimBA, ToxTrac, idtracker.ai, and anything else relevant). Reading their source code is more useful than reading their marketing. Learn what users complain about. Then write `docs/DESIGN.md`: the architecture, the stack and why, the tracking approach for each mode, how you will measure accuracy, and a milestone plan. Keep it readable by a scientist.

**Build in vertical slices.** Get one assay working end to end early (video in, tracking, zone metrics, visual check, export) before you go wide. Then expand.

**Define and measure accuracy.** Set up an evaluation harness early and keep it running as you build: positional error against ground truth, identity swaps in multi-animal video, agreement between manual and automatic scoring, and speed in frames per second on CPU. Make synthetic test videos with known ground truth where real data is missing. Sample videos are in `20261012\ymaze` (inside the project folder; path shortened for publication). If you need real annotated data, look for public datasets with permissive licenses.

**Verify with fresh eyes.** At each milestone, have a separate subagent with fresh context review the work against this brief and against `docs/DESIGN.md`: check that tracking numbers are right, that metrics match their documented definitions, and that the UI does what it claims. Look at the UI yourself through screenshots and fix what looks wrong.

**Keep a project memory.** Keep a short `CLAUDE.md` with build, test, and run commands and the key conventions. Keep `docs/notes/` for lessons learned: one lesson per file with a one-line summary at the top, including corrections and confirmed approaches and why they mattered. Update notes instead of duplicating them, and delete notes that turn out to be wrong.

**Finish the work.** Please avoid stopping while you still owe work I asked for. Carry on with work that does not depend on my answer. Errors, timeouts, failing installs, and empty results are ordinary obstacles: diagnose them and work through them with the access you have. Pause for me only when the work genuinely requires me: a destructive or irreversible action, a real change of scope, or input that only I can provide (such as real lab videos or a decision about who the software is for). If you hit one of these, ask and end the turn rather than ending on a promise. Commit to git at sensible points so every step is reversible.

**Report honestly.** Before you report progress, check each claim against a tool result from this session. Only report work you can point to evidence for. If something is not yet verified, say so. If tests fail, say so and show the output.

**Communicate clearly.** Before you start, say in a line what you're about to do, and give brief updates as you work. Your milestone reports are for a scientist who has not seen your tool calls or files. Put the outcome first: what works now, how accurate and fast it is (with numbers), and what you need from me, if anything. Use plain words and full sentences. Do not use labels you made up during the work.

## First step

Do the research and write `docs/DESIGN.md`, including the milestone plan, and show it to me before you build. After I approve it, work through the milestones autonomously.
