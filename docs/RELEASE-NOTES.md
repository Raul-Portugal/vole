# Vole 0.1.1 (Windows), 2026-12-03

Fixes from running two mice together (social interaction) through the whole program, and the graphics card in the
installed program. Install as before: run `Vole-0.1.1-setup.exe`; it replaces 0.1.0 and keeps results and settings.

- **Pose models now use the graphics card in the installed program** (0.1.0 said "GPU" but ran on the processor).
  Any DirectX 12 card (NVIDIA, AMD, Intel) through Windows' own DirectML, and only after the card gives the same
  points as the processor (measured: within 0.004 px). On a laptop RTX 4060: 833 crops a second against 14 on the
  processor (measured while another analysis was running, not an idle-machine timing).
  Learning (names of look-alike mice, training or adapting a model) still uses the processor in the installed program,
  and the Run step now says so.
- **Two dark mice in a white open field:** a mouse at a white wall casts a faint change on the wall, and the program
  used to drop the whole frame (both mice lost on 7% of one video). Now each mouse is found on 99.8-100% of the test
  on three such videos. The test start waits until every animal has been seen (it began while the second mouse was
  still being put in). Contacts left to check per video: 8, 10, 15 (were 16, 14, 16).
- **Learning what each mouse looks like** no longer stops a batch when another program is using the graphics card's
  memory (it needs four times less, and falls back to the processor below 1.5 GB free).
- **Screens:** the Check step outlines every mouse and no longer calls two touching mice "a hand"; Review's "Outline
  and centre" switch works on social videos; the pose point key gives each of the 11 points its own colour.
- **Methods paragraph:** names the pose model and its points when one was used, and says when a video was shorter
  than the test.
- Same measures on the graphics card and the processor: all 90 exported measures identical on the three videos.

# Vole 0.1.0 — first release candidate (Windows), 2026-12-01

Vole measures rodent behaviour from recorded video, on an ordinary laptop, without programming. This is the first
version meant to be installed and used by people other than its authors. It is a **release candidate**: measured
against published, person-scored data, but new; check its results on your own set-up (the Validate step) before
relying on them.

## Install

Run `Vole-0.1.0-setup.exe`. It installs for the current Windows user (no administrator rights) into
`%LOCALAPPDATA%\Programs\Vole`, adds a Start-menu entry and, if wanted, a desktop shortcut. Installing again replaces
the program and keeps results and settings. To remove it: Windows' "Installed apps", or `Vole.exe --uninstall`.
The setup program is not signed, so Windows warns before running it ("More info", then "Run anyway").

## What it does

- **Tests, ready to use:** elevated plus maze, Y-maze (spontaneous alternation), open field, zero maze, light/dark
  box, T-maze, water maze, Barnes maze, place preference, tail suspension and forced swim (immobility), freezing,
  novel object and object location, three-chamber, hole-board, and social interaction of two to four mice. Other
  tests can be built from zones and rules without code.
- **Guided steps:** videos, test, arena (drag the template onto the apparatus), check (a few frames, to confirm the
  animal is found), run (many videos at once; pause, resume, survives a restart), review (doubtful moments, fixes by
  hand), validate (score a sample by hand and compare), results and export (CSV, path pictures, heat maps, a
  methods paragraph for the paper, and a run record that reproduces every number).
- **Finding the animal:** by its difference from the empty apparatus, and, where that fails (a white mouse on white
  bedding), by a small learned model of what a mouse looks like. The choice is made per video, automatically.
- **Body parts (pose):** a general mouse model with 11 points (nose, ears, neck, sides, hips, tail base ...) that
  works without labelling on many top-view set-ups; labelling and training your own; adapting the model to your
  videos; importing DeepLabCut and SLEAP labels and results.
- **Several mice together:** names kept through contacts, contacts the software is unsure of listed for checking,
  what each mouse looks like learned from the video itself, social measures with and without names.
- **Behaviours:** rules (rearing, head dips, grooming, stretch-attend), classifiers you train on your own videos,
  patterns found without labels (movement syllables, motifs of a pair), posture and gait, group comparisons.

## How well it works (measured; details in `docs/VALIDATION.md`)

- Plus maze, open field: body centre a median 0.4-0.5 cm from DeepLabCut's on 44 published videos (Sturman et al.),
  zone times correlating at r 0.99-1.00 (open-arm entries 1.4 fewer on average, a convention of where the centre sits);
  forced swim against four people; freezing against a person (85-88% of seconds agree); immobility in tail
  suspension 85-90% of moments against blind labels.
- Pose: on labs it never saw, Vole's general model is level with or better than SuperAnimal-TopViewMouse on nose
  and tail base (the ears are behind on one of three labs); with 10-50 labelled frames, ahead of DeepLabCut and
  SLEAP, about level from 100 on. Full report: `docs/VALIDATION.md`.
- Several mice: no name change left unlisted on any real or drawn video tested; on a real 7-minute video of three
  look-alike mice, 6 of 117 contacts listed with the installed program (0 with a graphics card).
- White mice on white bedding: found on 84% of frames (before this version: not at all), on the one such clip
  with a person's outlines (6 seconds, three mice) and with a model that had not seen that set-up; the shipped model
  has. Treat it as promising, not proven: check the Check step's pictures on your own videos.

## Known limits

- Y-maze alternation depends on the entry rule and has not been checked against a person's scoring.
- A rat, 3-D, or live camera recording are not supported.
- Mount in social tests is detected less well from Vole's own tracking than from a lab's specialised pose (F1 0.43
  against 0.87 on CalMS21).
- An animal that stays in one spot for nearly the whole video can be lost.
- On the processor, learning what several mice look like takes about 15 minutes per 7-minute video.
- When a video is found "by how it looks" (the learned model), analysis is about three times slower.
- A white mouse on light (not white) bedding, as in CalMS21's resident-intruder videos, and mice under infrared light
  are not helped by the learned model: the software keeps the usual way there.
- Only Windows has been built and tested; the program was not tried on a clean machine.

## Downloads

- `Vole-0.1.0-setup.exe`: the Windows setup program (carries the models below and the licence texts of everything
  it bundles, in the installed program's `licenses` folder).
- `vole-models-0.1.0.zip`: the trained models, for running from source (unpack into `src/vole/pose/models/`).
- `SHA256SUMS.txt`: checksums of both.

## Licences

Vole's source code is BSD-3-Clause. The general pose model was trained partly on non-commercial data and is for
**academic, non-commercial use only** (`packaging/licenses/general_mouse_topview-MODEL-LICENSE.txt`); the finder and
the splitter of touching mice were trained on CC BY 4.0 data. The installer bundles an FFmpeg build containing GPL
encoders that Vole never calls, so the installer as a whole is distributed on GPL-compatible terms. Details:
`THIRD_PARTY_NOTICES.md`.

## Not yet

- Builds for macOS and Linux (Vole is written to run there from source, untested).
- A signed setup program.
- A final name ("Vole" is a working name).
