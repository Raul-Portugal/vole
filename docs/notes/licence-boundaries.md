Summary: Our source is BSD-3; Vole is used internally and never commercialised (owner, 2026-11-25), so non-commercial data and weights may train Vole's models (their cards say so); restrictive *code* is still never copied.

**Owner's decision, 2026-11-25 (session 24):** Vole will be used internally first and will never be commercialised. Non-commercial or academic-only datasets, weights and tools may be used where reasonable (TopViewMouse-5K, SuperAnimal as a teacher, MARS and CRIM13 labels, keypoint-MoSeq run for comparison). No letters to authors: assume a source can be used unless it definitely cannot. A model trained on such data says so in its card ("trained partly on non-commercial data; non-commercial use only"). What still holds: no GPL, AGPL or non-commercial *code* copied into Vole's source (it stays BSD-3); such tools run as separate programs. The "do not bundle or train shipped weights on" list below is superseded for data and weights.

**Do not copy code from:** ezTrack, idtracker.ai, BehaviorDEPOT, DLCAnalyzer, Pathfinder, DBscorer (GPL-3); TRex, DeepLabCut-live (AGPL-3); sleap-nn (LICENSE file is GPL-3 although pyproject says BSD-3 — treat as GPL); SimBA and DeepEthogram (academic-only, not open source); OptiMouse (no licence). Behaviour tools (read 2026-11-20, `docs/research/deep-phenotyping-survey.md`): keypoint-MoSeq and LISBET (non-commercial), A-SOiD ("academic and research use only"), B-SOiD, VAME, JAABA, LabGym, BehaviorFlow, lmt-analysis (GPL-3), MARS (no licence file). JABS and DeepOF (MIT) and BehaveMAE (Apache-2.0) may be borrowed from with credit. Reimplement ideas from papers and credit them.

**Do not use:** Ultralytics YOLO (AGPL-3 or paid).

**Do not bundle or train shipped weights on:** DeepLabCut SuperAnimal weights and TopViewMouse-5K (academic non-commercial, non-transferable); DINOv3; SAM 3; keypoint-MoSeq (academic-only). MABe22 licence is unspecified: internal evaluation only.

**FFmpeg.** The stock PyAV 19.0.2 wheel reports LGPL-3 but contains libx264 and libx265 (GPL), checked from the binary's configure string on 2026-11-12. Never call those encoders. Write review videos with the OS encoder (`h264_mf`, VideoToolbox) or VP9. An installer that bundles the stock wheel is distributed on GPL-compatible terms; our source stays BSD.

**Safe to depend on:** scikit-learn (BSD-3; behaviour classifiers, since session 19), PySide6 (LGPL, dynamically linked), OpenCV (Apache-2.0), NumPy/SciPy (BSD), ONNX Runtime (MIT; its DirectML build too, but not the `DirectML.dll` it carries, which is Microsoft's proprietary redistributable: the installer uses Windows' own copy, session 30), PyTorch (BSD), h5py, `movement` (BSD-3), sleap-io (BSD-3), MMPose/rtmlib code (Apache-2.0), AnimalTA (MIT), Bonsai (MIT). Importing DeepLabCut as an unmodified library is fine (LGPL).

Re-check this note whenever a dependency is added. If the user chooses GPL-3 instead, the "do not copy" GPL-3 list no longer applies.

**Data we use (all CC BY 4.0, credit the authors):** Sturman et al. 2020 videos and labels; DeepLabCut open-field labels (Mathis et al. 2018, Zenodo 4008504); Labouesse et al. 2022 labels (Zenodo 6448595); Chan lab open-field labels (Zenodo 4556331, tethered mice, scorer "Isaac", Northwestern; github.com/saviochan/Deeplabcut-OpenFieldArena); `movement` test data (GIN neuroinformatics/movement-test-data: the SLEAP plus-maze file and video; for several animals, three mice in Project Aeon's arena with person-proofread SLEAP centroids, shared by Chang Huan Lo, Sainsbury Wellcome Centre, and two mice in an octagon with SLEAP tracking, Rastogi, Duan et al., `eval/data/movement_multi/`); OpenBehavior light/dark box. UDMT videos and manual annotations (Zenodo 14580256 and 20355567, CC BY 4.0; three and five black mice, `eval/data/udmt/`). Bohacek lab diazepam open field videos (Zenodo 11235915, CC BY 4.0, `eval/data/diazepam/`). CalMS21 task 1 pose and labels (Sun et al. 2021, CaltechDATA s0vdx-0k302, CC BY 4.0, `eval/data/calms21/`). DAMM tracking sets (Kaul et al. 2024, Hugging Face `gauravkaul/DAMM_mouse_detection`, CC BY 4.0; five short clips with identities, `eval/data/damm/`). idtracker.ai's 2025 method is reimplemented from its CC BY paper; its code (GPL-3) was not read. **GPL-3.0 data, evaluation only (not shipped, not used for training):** BehaviorDEPOT demo videos, annotations, DeepLabCut tracking and demo 3's analysis files (Gabriel et al. 2022; GitHub DeNardoLab/BehaviorDEPOT `demo` folder), `eval/data/behaviordepot/`. A model trained on CC BY data may be shipped with attribution in its model card. **Not usable for a shipped model:** SuperAnimal-TopViewMouse-5K (Zenodo 10618947; academic, non-commercial, non-transferable licence), even though it pools many labs' labels; MARS pose annotations (CaltechDATA D1.2011, CC BY-NC 4.0).


**Setup program:** `packaging/setup_vole.py` is our own code on the standard library; the PyInstaller bootloader's licence (GPL with an exception for bundled programs) allows that. No video is shipped.

**Public release (2026-12-01, session 29).** The repository holds no weights, data or third-party code, so the
source can be public under BSD-3. The Windows installer is different: (1) it carries FFmpeg with libx264/libx265
(GPL), so it ships the GPL/LGPL texts (`packaging/licenses/`, copied by `build_windows.py` with every bundled
package's licence files into `licenses/`) and `THIRD_PARTY_NOTICES.md`, and is distributed on GPL-compatible
terms; (2) the general pose model was trained partly on TopViewMouse-5K, whose licence says academic,
non-commercial and **non-transferable** (Parenting and TriMouse are CC BY 4.0 on Zenodo, checked 2026-12-01,
though their website says CC BY-NC). Distributing that
model to the public goes beyond the internal use the 2026-11-25 decision covered: the owner decides whether to
publish it, or to ship a model trained only on transferable data (CC BY, plus MARS under CC BY-NC). The finder
and splitter (DAMM, CC BY 4.0) can be published with attribution.
**Decided (owner, 2026-12-01):** publish the general model as is, academic non-commercial only. TopViewMouse-5K's
licence foresees "resulting software" and asks that its notice travel with it and that nothing made with it harm
an animal deliberately; "non-transferable" is read as the dataset licence itself (the data are never passed on).
The model's terms and that notice are in `packaging/licenses/general_mouse_topview-MODEL-LICENSE.txt` (installer's
`licenses` folder and the models download). If an author objects, withdraw it and ship one trained on CC BY data.
