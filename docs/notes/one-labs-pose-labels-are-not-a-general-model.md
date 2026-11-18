Summary: Vole's pose model trained on the DeepLabCut open-field labels reaches DeepLabCut's accuracy on held-out mice of that set-up, but on another lab's set-up its nose is no better than the outline nose and its tail base flips; on a new set-up, label its own frames.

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
- Not tried yet: a whole-video pass that refuses head-tail swaps (the fast tracker has one for its own
  nose), training with Sturman's frames (their labels are not in the downloaded files), more steps.
