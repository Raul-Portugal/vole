Comparing Vole, DeepLabCut and SLEAP on the owner's two-mouse videos with 24 labelled frames: every tool had a default that quietly breaks with so few frames or so few points, and one misfiled label broke SLEAP; check each tool's output for these before scoring it.

**What happened (session 32, 2026-12-03).** The comparison (`eval/tools/si_compare/`, results
`eval/results/si_compare/`) trained Vole, DeepLabCut 3.0.2 (multi-animal, PyTorch) and SLEAP (sleap-nn 0.3.5) on
the same 24 owner-validated frames and scored them on 20 held-out ones, beside Vole's general model and DeepLabCut's
SuperAnimal-TopViewMouse. Before the numbers meant anything, each of these had to be found and fixed:

* **One label on the wrong mouse.** In the label editor a click goes to the mouse chosen, so an ear of mouse 1 was
  filed under mouse 2, 586 px from its other points. Vole and DeepLabCut trained through it; SLEAP sized its
  instance crops from the largest labelled animal (976 px instead of 240), spilled out of the 8 GB card and made no
  epoch in an hour. `check_labels.py` (shape, side of the ears, a point nearer the other mouse, distance from every
  approach) and `label_sheets.py` (every labelled mouse at 2x, bare beside labelled) found it and five more slips
  (one visible ear not labelled, four pairs of ears given the wrong way round: all three approaches agreed against
  the label there). Check labels this way before training anything on them.
* **SuperAnimal writes -1 for an animal it did not find** (position and likelihood). Read as a position, it made
  "both mice found" 100% instead of 55-76% and counted the two -1 animals as one mouse. `convert.py` now drops
  points with a negative likelihood.
* **DeepLabCut keeps a "best" snapshot chosen on its test frames** (`runner.key_metric: test.mAP` in
  `pytorch_config.yaml`). Here the test frames are the held-out frames, so the score would pick its own model.
  The key cannot be empty (pydantic refuses `null`); a name it never computes (`not_computed`) turns it off and the
  last snapshot (epoch 200) is used.
* **DeepLabCut's custom train/test split** is filed under its own training share (0.55), not the project's
  `TrainingFraction` (0.95); `train_network` then finds no shuffle. Set `TrainingFraction` to the split's share.
* **DeepLabCut's default ellipse tracker linked nothing**: with four points per mouse (nose, ears, tail base, nearly
  in a line) the fitted ellipse is a sliver that a few pixels of movement no longer overlaps at IoU 0.6, so every
  frame began a new tracklet (9,029 on 9,136 frames) and stitching failed ("Tracklets are empty"). Its box tracker
  works (`default_track_method: box`).
* **SLEAP's early stopping on 10% of 24 frames is two frames.** The centred-instance model was kept at epoch 2 of
  12 and put nose and tail base on one spot, both ears on another (median nose error 46 px). Trained a fixed 60
  epochs with the last model kept, it learns the ends. SLEAP also runs at least 200 steps per epoch whatever the
  number of frames (about 70 s per epoch for the centroid model here); caching the pictures in memory did not
  change that.
* **On Windows, stopping a background Git-bash shell leaves the program it started running**, and the shell itself
  can live on and start the next step of its queue: a DeepLabCut training started on its own and shared the card
  with SLEAP. After stopping a queue, list the processes (`Get-CimInstance Win32_Process` by command line) and stop
  the children too.

**How to apply.** When comparing tools, read each tool's raw output for placeholders and degenerate shapes (all
points on one spot, one-frame tracks) before scoring; never let a tool choose a model on the frames that score it;
say in the report where a tool's default was changed and why.

**Behaviour tools (session 37, 2026-12-14; `eval/tools/bh_compare/`, `docs/BH-COMPARE.md`).** The same lesson on the
behaviour step, where the trap is usually the **likelihood cut-off** applied to someone else's points:
- Our own adapter first dropped Sturman's DeepLabCut points under 0.9 likelihood (copied from a position check).
  During head dips the nose is under 0.9 in 42% of frames (10% otherwise), so Vole's head-dip rule fell from 0.60
  to 0.36 kappa. Vole's importer default is 0.6 (`table_to_tracks`, DeepLabCut's own cut-off): use what the tool
  does for a user, never a stricter cut chosen elsewhere.
- DeepOF's default likelihood tolerance (0.75) on CalMS21's MARS confidences (median about 0.72) blanks the
  resident's nose in 77% of frames: investigation F1 0.12 against 0.66 with every likelihood set to 1 (DeepOF's
  own convention for files without calibrated likelihoods). Report both and say which leads.
- DeepOF 0.9.0 downloads a pickled immobility model in `supervised_annotation()`, and its arena step opens a
  window or a segmentation-model download even when an arena file is given; it needs `PYTHONUTF8=1` on Windows,
  and its environment installs a processor-only PyTorch (one default unsupervised fit about two days on the
  processor).
- SimBA 5.6.1's pins (xgboost 0.90, pyarrow 6, shap 0.42, setuptools with `pkg_resources`) install on Windows
  only on Python 3.10 with pip and prebuilt wheels; uv refuses xgboost 0.90's wheel.
