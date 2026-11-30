Adapting the general pose model to the user's own videos without labels helps the head and tail points about as much as ten hand-labelled frames, and nothing else.

How it works (`vole.pose.adapt`, Run step "Adapt the model to these videos"): the model guesses each point twice on
400 frames spread over the analysed videos (plain crop, and crop turned half a circle and mirrored); a point is kept
where its peak is at least 0.5 and the two guesses agree within 0.05 animal lengths, a frame where nose and tail
base are kept; 3,000 more training steps from the model's own weights (about 3 minutes on a laptop RTX 4060).

Measured:
- Labs the starting model (B) never saw, on held-out recordings (`eval/tools/parity/adapt.py`): mean of nose, ears,
  tail base Labouesse 3.41 to 3.29 px, Parenting 8.33 to 7.18 px; ten labelled frames give 3.31 and 7.06.
  `mice_hc` 9.46 to 8.83 px. The all-point median does not move: a lab's own idea of mid-back or sides is not in
  the model's guesses, so it cannot be learned from them.
- One real video, the shipped model C (BehaviorDEPOT demo 6 against the authors' DeepLabCut, not a person;
  `eval/results/bd_object/summary_adapted.json`): large errors roughly halved (ears over 1 cm 3.8 to 2.1%, nose near
  the object 2.8 to 1.6%), small ones slightly larger (nose median 0.217 to 0.227 cm), exploration kappa 0.922 to
  0.923. A modest gain, not a harmful one.

Things that went wrong or nearly did:
- The shipped model was ONNX only; training further needs its PyTorch weights. `ship_general.py` now writes the
  weights cut to the same 11 points beside the `.onnx` (checked against it: largest difference 1.4e-7). Never
  re-export the ONNX just to get the weights: a new file has a new fingerprint and old results stop being reused.
- The packaged build has no PyTorch, so it cannot adapt (like training); the button says why.
- The time estimate must start at the first training step: guessing the points comes first, and counting it
  made step 21 say "45 minutes left" for a job that took 3.
