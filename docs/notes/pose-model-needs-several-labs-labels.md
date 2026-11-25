Summary: a pose model trained on one lab's labels does not transfer (no better than the outline nose); two labs' labels beat the outline on a third lab's set-up; a third lab's labels helped on its own set-up but hurt head points on a plus maze's drop-offs: check every candidate on several unseen set-ups, a plus maze among them.

- Product code (`vole.pose`), 2000 steps on the laptop CPU (21.5 min, with other work running), mice m4 and
  m8 held out as in milestone 0: mean error 3.39 px (median 2.17, 90th percentile 7.18; 1.87% of the
  nose-to-tail length). DeepLabCut published 3.09 px on a random frame split; the bar is 1.5x = 4.6 px.
  Measured; `eval/results/pose/dlc_openfield_2000steps_card.json`. The spike had 3.32 px.
- Same model on 5 of Sturman et al.'s open-field videos (other lab, camera, arena), every 5th frame,
  against the DeepLabCut points Sturman's lab trained there (likelihood > 0.9; a model, not a person):
  - nose: median 0.42-0.67 cm, 90th percentile 2.1-3.1 cm; Vole's outline nose 0.50-0.60 and 1.7-2.0 cm.
  - ears: median 0.52-0.75 cm, 90th percentile 1.0-1.5 cm (the outline gives no ears).
  - tail base: median 0.40-0.65 cm (better than the outline's 0.62-0.85) but 90th percentile 3.1-6.4 cm:
    in some frames the model puts the tail base at the head end.
  - the model was sure enough to report a nose on 97% of the frames where the tracker found the mouse.
  `eval/results/pose/transfer_sturman_oft_5videos.json`; `eval/tools/pose_transfer_sturman.py`.
- Meaning: the general-model question (DESIGN section 12) is answered for one source: 878 frames of one
  lab's set-up do not transfer well enough to beat the outline. A general model needs labels from many
  set-ups under an open licence; until then the workflow is DeepLabCut's and SLEAP's: label 50-200 frames
  of your own videos. Do not ship this model as a general one.
- Looked at (OFT_5, OFT_11): the tail base is more than 3 cm off in 14-17% of frames, but only about a tenth
  of those are head-tail swaps; the rest are misplacements on an unfamiliar set-up (its tail-base score is
  lower there: median 0.51 against 0.67-0.69). Where model and tracker disagree on the heading (8%), the
  model is wrong in about two thirds and the tracker in about two fifths. So a pass that refuses swaps would
  not help much; labels from the user's own set-up would.
- Not tried yet: training with Sturman's frames (their labels are not in the downloaded files), labels from
  many set-ups (Zenodo 6448595 and 8186065, CC BY 4.0, are candidates), more steps.

- **Two labs (session 13, later):** the same network trained on the DeepLabCut open-field labels plus
  Labouesse et al. 2022 (Zenodo 6448595, CC BY 4.0; 1,882 frames from 53 videos, several recording
  conditions), skeleton nose, ears, body centre, tail base; 2,000 steps on the CPU; held out mice m4, m8 and 9
  Labouesse videos. Held-out error: DeepLabCut set 3.86 px (was 3.39 trained on it alone; bar 4.6), Labouesse
  set 3.33 px (4.5% of length: small mice in the picture). On the same 5 Sturman videos: **nose median
  0.35-0.56 cm, 90th percentile 0.67-1.07 cm** (outline nose 1.7-2.0; one-lab model 2.1-3.1); tail base 90th
  percentile 0.68-1.24 cm (one-lab model 3.1-6.4); ears 0.72-1.09 cm. Measured against DeepLabCut points, not
  people. `eval/results/pose/general_2lab_2000steps_card.json`, `transfer_sturman_oft_5videos_general_2lab.json`.
- So a shipped general top-view mouse model is worth building: add more openly licensed labelled set-ups
  (Zenodo 8186065 has DeepLabCut output, not hand labels), check the transfer on a held-out lab each time.

- **Three labs (session 15):** added the Chan lab's open-field labels (Zenodo 4556331, CC BY 4.0; 1,627 frames,
  46 recordings, tethered mice with head cables, 1080x1080). Hold out whole recordings: several folders are
  clips of one trial (`trial_319` and `trial_319_22-23`) or the same trial spelt twice; a first split by folder
  leaked two recordings into training. 2,000 steps, every 6th recording of each lab held out.
  Measured (references: people where said, otherwise another program):
  - Held-out Chan recordings, **against the person's labels**: nose median 2.2% of the animal's length, 90th
    percentile 12% (two-lab model: 2.5% and 26%); sure of 98% of points (95%). `chan_heldout_general_*.json`.
  - Held-out DeepLabCut and Labouesse mice: 4.1 px and 3.4 px (two-lab: 3.9 and 3.3).
  - Labs neither model saw: Sturman open field, nose within 0.03 cm of the two-lab model on all 5 videos;
    BehaviorDEPOT novel object, nose median 3.0% against 2.7%, same 90th percentile; BehaviorDEPOT T-maze with an
    implant, nose 90th percentile 10.5% against 13.1%, ears better (`transfer_bdepot.json`).
  - `movement` plus maze (SLEAP reference): nose the same (median 2.2%, outline 5.4%); but the point between the
    ears off by more than a tenth of the length in 11% of frames against 3.5% (`transfer_movement_epm.json`).
    Looked at: the frames where the head reaches over the dark edge of an open arm; the new model puts the ears
    at the shoulders. Not left-right swaps (0.5%). On the owner's three plus-maze videos it was sure of the nose
    in 71-81% of found frames against 82-86%.
  - So a third lab without drop-offs made the plus maze's head dips worse. Not shipped at 2,000 steps.
- All three labs label left and right ears from the animal's point of view (99% of frames agree), so mixing
  them is not a convention clash. The labs' body centres differ (the shipped model's is 13% of the length from
  the Chan lab's); Vole measures never use the model's body centre (it is stored as `pose_body_centre`).
- Tools: `eval/tools/pose_on_labels.py` (any model against a DeepLabCut project's hand labels),
  `pose_transfer_bdepot.py`, `pose_transfer_movement.py`.
- Not usable for a shipped model: SuperAnimal-TopViewMouse-5K (non-commercial), MARS (CC BY-NC).
- **Against SuperAnimal, a lab left out (session 24):** trained on Labouesse and Chan only (4,000 steps), scored on
  all 1,065 DLC open-field labels: mean 14.1 px (nose 8.8, tail base 6.1, ears about 20; mouse about 260 px long)
  against SuperAnimal's published 4.88 px with that lab held out. The ears' error is mostly the labs' conventions.
  `eval/results/parity/`; plan `docs/PARITY.md`.
- **Labs disagree on where "the ears" are** (session 15, measured on their labels, as a share of the
  nose-to-tail-base length): ears behind the nose 0.08 (DeepLabCut open field), 0.25 (Labouesse), 0.33 (Chan,
  head caps), 0.19 (SLEAP on the `movement` plus maze); ear spacing 0.18, 0.33, 0.37, 0.20. The Chan lab's
  "ears" are near the shoulders, which is what the three-lab model learned. Nose and tail base are the
  landmarks every lab means the same way. 4,000 steps on all three labs' points improved the held-out errors
  (DeepLabCut set 3.46 px, Labouesse 3.28, Chan 8.35) but left the plus-maze head dips as bad (between the
  ears off by a tenth of the length in 15% of frames). Take from a new lab only the points whose meaning
  matches (`pose_general.py --chan-points`, default nose and tail base).
