# Vole 0.1.3 (Windows), 2026-12-23

A correction release, after an independent review of the whole project by AI reviewers ([docs/REVIEW-3.md](REVIEW-3.md)). Tracking is
the same; what changed is what happened to its numbers between the steps of the program. Install as before: run
`Vole-0.1.3-setup.exe`; it replaces 0.1.2 and keeps results and settings. The models are the same as in 0.1.1.

## If you used an earlier version, check these

Earlier versions could give a **wrong number without a warning** in these cases:

- **Two videos with the same file name** in different folders (`day1/mouse1.mp4`, `day2/mouse1.mp4`): the measures table
  kept only one of them, and corrections of one could land on the other. Open the work and export again.
- **Decimal sign.** With a decimal comma in Windows, a length typed `37.5` was read as 375 (with a decimal point, `37,5`).
  Every distance and speed follows from that length: look at the lengths on the Arena step.
- **Arena or animal length changed while videos were being analysed:** finished videos were measured with the new values
  though tracked with the old. Run those videos again.
- **A second saved work opened in the same window** took over the first one's scale line and behaviours. Check the scale.
- **Y-maze and T-maze, positions corrected by hand or imported** from DeepLabCut or SLEAP: they did not count as being in an
  arm. Open the work and export again.
- **Novel object, object location, three-chamber, hole-board:** exploration time was wrong in videos whose frame rate
  varies (5% too short on the one real video we have), and time with the nose not seen counted as "not exploring". It is now shown and exported as its own time.
- **One animal in several videos** counted as several animals in the group table and in the Behaviours comparison, which
  makes p-values too small. An animal now counts once: give it the same name in each of its videos.
- **Points imported for a phone video that is stored turned** landed in the wrong place.
- **A mouse never found** was given 0 s immobile; it is now empty.

Work could also be lost: when a video was away as the work was opened (its corrections were dropped), when a video was
added, on "Run again", and on the Arena step of a plus maze with vertical open arms.

## Also

- Said beside the results and in the methods paragraph: a camera filming the floor at a slant (distances use one scale for the
  whole floor and are off; not corrected) and pixels that are not square.
- The methods paragraph names the rule that was used, your own scoring against the software, and imported points; it gives the
  published agreement only when the published rule was used.
- `.ts` and `.mts` videos can be analysed (most were called damaged); one damaged stretch no longer stops the reading.
- Another video put in the place of an analysed one is noticed when the work is opened; a results folder that was moved opens.
- Validate counts entries as the exported measure does, and its suggested threshold is never worse, on the mice you
  scored, than the one in use.
- Corrected claims: how the tail-suspension error was held out, the pose model behind SuperAnimal on two more labs, and four
  others (docs/VALIDATION.md).

# Vole 0.1.2 (Windows), 2026-12-06

Tail suspension and forced swim measured again against people, and better; a first, early home-cage study window.
Install as before: run `Vole-0.1.2-setup.exe`; it replaces 0.1.1 and keeps results and settings. The models are the
same as in 0.1.1.

- **Tail suspension (version 5):** immobility is now the motion inside the mouse once its swing as a whole is taken
  out, so a passive swing counts as immobile, as people score it. Against one person on 16 mice of another laboratory
  (iMOSS), held out: within 8 s per mouse on average (largest 27 s; was 17.5 s, largest about 60 s), 97% of seconds
  agreeing. Threshold 0.30 body sizes per second.
- **Each mouse's window starts when it is let go:** where a hand or a shelf holds it at first, the start moves to the
  release (within 1 s of a load cell on 14 of 16 mice). On our own videos the starts moved 2.3-4.0 s later.
- **Forced swim (version 3):** the same measure with the mouse's drift taken out. Against four people on 10 videos,
  held out: floating time within 10 s of their mean (was 20 s), 94% of seconds with their majority (each person with
  the others: 89%). Threshold 0.225.
- **Validate suggests a threshold** from the mice you scored by hand, says how well it does on the mice it was not
  chosen on, and uses it on request.
- **Review** says how much of each mouse's window was close to the threshold, and what the result would be either
  side of it. A new column, time shortened, flags a mouse that may have climbed its tail.
- Videos under 12 frames per second get a warning; a jump in the video's clock is no longer read as stillness.
- Tracking a tail-suspension or forced-swim video takes about 1.5 times as long. Videos analysed before keep their
  old rule until analysed again (the results say so).
- **Home-cage study (new, early):** "Home-cage study…" on the first page follows two to four mice in their home cage
  over many hourly files on the room's clock: sleeping heaps reported as heaps, cage changes found, the marked mice
  named once and recognised in every later file (each file must pass a check before its names are used), activity,
  sleep, zones, time together and daily rhythm per mouse, a daily quality line, an actogram and a long table to
  export. **Checked only on drawn videos and two short real clips so far** (no real marked home cage has been
  available); on a drawn week of four marked mice, 96% of names right and none of the sure ones wrong. Treat its
  numbers as provisional. It tracks one file after another (a day of video takes several hours).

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
