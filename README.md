# Vole

**Free, open software that measures rodent behaviour from video, on an ordinary laptop, without programming.**

[![Licence: BSD-3-Clause](https://img.shields.io/badge/licence-BSD--3--Clause-blue.svg)](LICENSE)
[![Platform: Windows](https://img.shields.io/badge/platform-Windows%2010%2F11-informational.svg)](#install)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-informational.svg)](pyproject.toml)
[![Status: pre-release](https://img.shields.io/badge/status-pre--release%200.1.3-orange.svg)](docs/RELEASE-NOTES.md)

Vole takes a biologist from "I have videos" to "I have checked, publishable numbers" in one application: it finds
the animal, measures the standard tests (plus maze, open field, Y-maze, forced swim and many more), shows where the
tracking might be wrong, lets you check it against your own eye, and saves with every result exactly how it was
produced. Body-part (pose) tracking, several mice in one arena, and behaviour classification are built in.

> **Status.** Version 0.1.3 is a *pre-release*. It has been measured against published, person-scored data
> (see [How well it works](#how-well-it-works)), but it is new software: check its results on your own set-up
> before relying on them (the Validate step is there for that). "Vole" is a working name.

| Fit the arena | Review the whole video |
|---|---|
| ![The Arena step: a compartment dragged onto a forced-swim video](docs/images/arena.png) | ![The Review step: when the mouse was found and when it was still, over the whole video](docs/images/review.png) |

<sub>Screens from Vole on a forced-swim video published by Sturman et al. (2020), CC BY 4.0.</sub>

## What it does

- **Standard tests, ready to use:** elevated plus maze, elevated zero maze, open field, light/dark box, Y-maze
  (spontaneous alternation, under four named conventions), T-maze, Morris water maze, Barnes maze, place
  preference, novel object and object location, three-chamber, hole-board, tail suspension, forced swim,
  freezing, and social interaction of two to four mice. **New tests** can be built from zones and rules without
  code.
- **A guided flow in eight steps:** Videos → Test → Arena (drag a template onto the apparatus) → Check (a few frames
  to confirm the animal is found) → Run (many videos at once; pause, resume, survives a crash or a restart) →
  Review (whole-video timelines, doubtful moments first, fixes by hand) → Validate (score a sample yourself and
  compare: agreement statistics) → Results.
- **Results you can defend:** CSV for Excel, Prism and R; path pictures and heat maps; labelled videos; a methods
  paragraph written from the run record; and a **run record** with every setting, the software version and code
  revision, the video's fingerprint and the arena, from which any result can be reproduced exactly. Every measure
  carries a plain-language definition and its citation, and where the field disagrees (what counts as an arm
  entry), both conventions are exported under unambiguous names.
- **Finding the animal:** by its difference from the empty apparatus (fast: several times real time on one laptop
  core), and, where that fails, such as a white mouse on white bedding, by a small learned model. Chosen per video,
  automatically. Time always comes from each frame's own timestamp; the tracker says "not found" rather than
  inventing a position.
- **Body parts (pose):** a general 11-point top-view mouse model that works without labelling on many set-ups;
  label and train your own; adapt the model to your videos without labels; import DeepLabCut and SLEAP labels and
  results.
- **Several mice together:** names kept through contacts, the contacts the software is unsure of listed for you to
  check, what each mouse looks like learned from the video itself (in the spirit of idtracker.ai), social measures
  with and without names.
- **Behaviours:** rules (rearing, head dips, grooming, stretch-attend), classifiers you train on your own scored
  videos, patterns found without labels (movement syllables in the spirit of keypoint-MoSeq; motifs of a pair),
  posture and gait, group comparisons.

## How well it works

Measured on openly published videos scored by people or by established tools. Full report, with every dataset,
protocol, number and the command that reproduces it: **[docs/VALIDATION.md](docs/VALIDATION.md)**.

| What | Compared with | Result |
|---|---|---|
| Body centre, plus maze and open field (44 ten-minute videos, Sturman et al. 2020) | DeepLabCut tracking published with the videos | median distance 0.4–0.5 cm; zone times r = 0.99–1.00 |
| Forced swim immobility (10 videos, Sturman et al. 2020) | four people's scoring | 93.8% of seconds agree with the people's majority (people with each other: 89.2%) |
| Freezing (BehaviorDEPOT demo videos, Gabriel et al. 2022) | a person's scoring | 85–88% of seconds agree |
| General pose model on labs it never saw (five labs) | SuperAnimal-TopViewMouse (DeepLabCut), people's labels | three labs: level or better on nose and tail base, ears behind on one. Two others (DeepLabCut's open field, TriMouse): behind over all points, 9.2 against 4.9 px and 22.9 against 9.0 |
| Training pose from 10–50 labelled frames | DeepLabCut on two labs, SLEAP on one of them, same frames, people's labels | lower error than both; about level with DeepLabCut's best from 100 frames on |
| Three look-alike mice, 7 minutes (UDMT data) | a person's names on 94 frames, one every 4.5 s | no name change left unlisted; 6 of 117 contacts listed for checking |
| Pair behaviours (CalMS21, with the dataset's pose) | an expert's frame labels | F1: investigation 0.85, mount 0.92, attack 0.77 (published baseline 0.84, 0.90, 0.75) |
| White mice on white bedding (one 6-second DAMM clip, three mice) | a person's outlines | found on 84% of frames (0% before the learned finder), names right 95%; promising, not proven |

What has **not** been shown yet, and other known limits, are listed in the report and in the
[release notes](docs/RELEASE-NOTES.md#known-limits). In short: Y-maze alternation has not been compared with a
person's scoring; rats, 3-D and live recording are not supported; only Windows has been built and tested.

## Install

**Windows 10 or 11 (64-bit):** download `Vole-0.1.3-setup.exe` from the
[Releases page](https://github.com/Raul-Portugal/vole/releases) and run it. It installs for the current user, with
no administrator rights, into `%LOCALAPPDATA%\Programs\Vole` (about 0.9 GB). The setup program is not yet signed,
so Windows SmartScreen warns before running it: choose *More info*, then *Run anyway*. To remove it, use Windows'
*Installed apps*.

**macOS and Linux:** no installer yet. Vole is written to run there from source (below), but it has not been
tested on those systems.

## Run from source (for developers)

Needs [uv](https://docs.astral.sh/uv/) and Python 3.11 or later.

```
git clone https://github.com/Raul-Portugal/vole.git
cd vole
uv sync
uv run vole
```

The trained models are not stored in git. Download `vole-models-0.1.3.zip` from the
[release](https://github.com/Raul-Portugal/vole/releases) and unpack it into `src/vole/pose/models/` (next to the
`.json` model cards already there). Without them Vole still runs: it finds animals by brightness, and pose and the
learned finder are unavailable. Each model can also be rebuilt from public data with the scripts in `eval/tools/`
(see its card).

```
uv run pytest -m "not samples"        # tests (about 12 minutes)
uv run ruff check src tests eval/tools
uv run vole-eval run --suite single   # accuracy harness on synthetic videos with known truth
uv sync --extra train                 # PyTorch, for training pose models and learned identity
```

## Repository layout

| Path | What is there |
|---|---|
| `src/vole/` | the library (no interface code) and `src/vole/app/`, the desktop application (PySide6) |
| `tests/` | automated tests |
| `eval/tools/`, `eval/results/` | the evaluation: scripts that run Vole against public datasets (downloaded separately, not in git) and their recorded results |
| `docs/DESIGN.md` | architecture, choices and why |
| `docs/VALIDATION.md` | the validation report |
| `docs/STATUS.md` | detailed progress log, measured results and known gaps |
| `docs/notes/` | one lesson per file, learned while building the tracker and measures |
| `docs/research/` | surveys of prior tools, assay conventions, licences and datasets |
| `packaging/` | the Windows build and setup program |

## Citing

If Vole helps your work, please cite it (see [CITATION.cff](CITATION.cff); GitHub's *Cite this repository* button
gives the formatted reference), name the version and attach the run records, and cite the published conventions
for the measures you report (each measure's citation is shown in the application and exported with the results).

## Acknowledgements

Vole stands on other people's published work.

**Data used to measure it** (none of it is redistributed here; full references in
[docs/VALIDATION.md](docs/VALIDATION.md#data-credits)): Sturman et al. 2020 (open field, plus maze, forced swim;
people's scoring and DeepLabCut tracking), Mathis et al. 2018 (DeepLabCut open-field labels), Labouesse et al.
2022, the Chan lab at Northwestern University, Lauer et al. 2022, the Bohacek lab's published recordings and
DeepLabCut outputs, Ye et al. 2024 (SuperAnimal TopViewMouse-5K), Segalin et al. 2021 (MARS), Sun et al. 2021
(CalMS21), Kaul et al. 2024 (DAMM), Li et al. 2024 (UDMT videos and annotations), Gabriel et al. 2022 (BehaviorDEPOT
demo data), the `movement` project's test data (including Project Aeon at the Sainsbury Wellcome Centre), SLEAP's
example data, and OpenBehavior's light/dark box recordings.

**Ideas reimplemented from papers** (no code copied; see [docs/notes/licence-boundaries.md](docs/notes/licence-boundaries.md)):
learned identity after idtracker.ai (Romero-Ferrero et al.); movement syllables after keypoint-MoSeq (Weinreb et
al. 2024); the pose network after RTMDet/RTMPose's CSPNeXt (Lyu et al. 2022; Jiang et al. 2023); pooling many
labs' labels after SuperAnimal (Ye et al. 2024). DeepLabCut, SLEAP, keypoint-MoSeq, ezTrack, SimBA,
BehaviorDEPOT and the commercial tools were studied as prior art; their authors defined much of what a tool like
this should do.

**Software it is built on:** Python, Qt for Python (PySide6), OpenCV, FFmpeg via PyAV, NumPy, SciPy, scikit-learn,
h5py, ONNX Runtime and PyTorch. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

**How it was built.** Vole was designed and written by Claude, an AI model by Anthropic, working as the project's
engineer, under the direction of Raul Oliveira, who set the goals and the requirements and made the decisions.
The design, the evidence behind it and the full development log are in `docs/`.

## Licence

Vole's source code is released under the [BSD 3-Clause License](LICENSE).

- The trained models have their own terms. The general pose model was trained partly on non-commercial data and is
  for **academic, non-commercial use only** ([its terms](packaging/licenses/general_mouse_topview-MODEL-LICENSE.txt)); the finder and the splitter of touching mice were trained on CC BY 4.0 data.
  See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- The Windows installer bundles an FFmpeg build containing GPL components, so the installer as a whole is
  distributed on GPL-compatible terms; the source code stays BSD-3-Clause.

## Contributing and support

Bug reports, questions and suggestions are welcome as [issues](https://github.com/Raul-Portugal/vole/issues).
Please include the run record (`*_run.json`) of the analysis in question; it holds everything needed to reproduce
it, and no video. See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.
