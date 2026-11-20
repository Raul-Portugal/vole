Summary: Our source is BSD-3-Clause (pending user approval); this lists what we may not copy or bundle.

**Do not copy code from:** ezTrack, idtracker.ai, BehaviorDEPOT, DLCAnalyzer, Pathfinder, DBscorer (GPL-3); TRex, DeepLabCut-live (AGPL-3); sleap-nn (LICENSE file is GPL-3 although pyproject says BSD-3 — treat as GPL); SimBA and DeepEthogram (academic-only, not open source); OptiMouse (no licence). Reimplement ideas from papers and credit them.

**Do not use:** Ultralytics YOLO (AGPL-3 or paid).

**Do not bundle or train shipped weights on:** DeepLabCut SuperAnimal weights and TopViewMouse-5K (academic non-commercial, non-transferable); DINOv3; SAM 3; keypoint-MoSeq (academic-only). MABe22 licence is unspecified: internal evaluation only.

**FFmpeg.** The stock PyAV 19.0.2 wheel reports LGPL-3 but contains libx264 and libx265 (GPL), checked from the binary's configure string on 2026-11-12. Never call those encoders. Write review videos with the OS encoder (`h264_mf`, VideoToolbox) or VP9. An installer that bundles the stock wheel is distributed on GPL-compatible terms; our source stays BSD.

**Safe to depend on:** PySide6 (LGPL, dynamically linked), OpenCV (Apache-2.0), NumPy/SciPy (BSD), ONNX Runtime (MIT), PyTorch (BSD), h5py, `movement` (BSD-3), sleap-io (BSD-3), MMPose/rtmlib code (Apache-2.0), AnimalTA (MIT), Bonsai (MIT). Importing DeepLabCut as an unmodified library is fine (LGPL).

Re-check this note whenever a dependency is added. If the user chooses GPL-3 instead, the "do not copy" GPL-3 list no longer applies.

**Data we use (all CC BY 4.0, credit the authors):** Sturman et al. 2020 videos and labels; DeepLabCut open-field labels (Mathis et al. 2018, Zenodo 4008504); Labouesse et al. 2022 labels (Zenodo 6448595); Chan lab open-field labels (Zenodo 4556331, tethered mice, scorer "Isaac", Northwestern; github.com/saviochan/Deeplabcut-OpenFieldArena); `movement` test data (GIN neuroinformatics/movement-test-data: the SLEAP plus-maze file and video; for several animals, three mice in Project Aeon's arena with person-proofread SLEAP centroids, shared by Chang Huan Lo, Sainsbury Wellcome Centre, and two mice in an octagon with SLEAP tracking, Rastogi, Duan et al., `eval/data/movement_multi/`); OpenBehavior light/dark box. UDMT videos and manual annotations (Zenodo 14580256 and 20355567, CC BY 4.0; three black mice, `eval/data/udmt/`). idtracker.ai's 2025 method is reimplemented from its CC BY paper; its code (GPL-3) was not read. **GPL-3.0 data, evaluation only (not shipped, not used for training):** BehaviorDEPOT demo videos and annotations (Gabriel et al. 2022), `eval/data/behaviordepot/`. A model trained on CC BY data may be shipped with attribution in its model card. **Not usable for a shipped model:** SuperAnimal-TopViewMouse-5K (Zenodo 10618947; academic, non-commercial, non-transferable licence), even though it pools many labs' labels; MARS pose annotations (CaltechDATA D1.2011, CC BY-NC 4.0).
