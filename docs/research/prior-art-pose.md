# Pose tools: formats, models, licences (research record, 2026-11-12)

Read from source (DeepLabCut 3.0.2, DeepLabCut-live, sleap 1.6.6, sleap-nn, sleap-io, lightning-pose 2.4.4) unless marked [M]. Forum threads were seen as search snippets only.

## DeepLabCut on disk
- `config.yaml` keys: `Task, scorer, date, multianimalproject, identity, project_path, engine, video_sets (with crop), bodyparts, individuals, uniquebodyparts, multianimalbodyparts, start, stop, numframes2pick, skeleton, pcutoff, TrainingFraction, iteration, default_net_type, snapshotindex, batch_size`. `bodyparts` is the literal `"MULTI!"` in multi-animal projects. (`core/config/project_config.py`)
- Labels: `labeled-data/<video>/CollectedData_<scorer>.h5` and `.csv`; pandas HDF key `df_with_missing`; column MultiIndex `scorer/bodyparts/coords` (3 header rows) or `scorer/individuals/bodyparts/coords` (4 rows); row index is a path string **or** a 3-level tuple starting with `labeled-data`.
- PyTorch model: `dlc-models-pytorch/.../pytorch_config.yaml`; snapshots `snapshot-*.pt` = `torch.save` dict `{metadata, model: state_dict, optimizer?}`; detector `snapshot-detector-*.pt`.
- Video outputs: `.h5`, `_meta.pickle`, `_full.pickle`, `_assemblies.pickle`.
- **No ONNX or TorchScript export in the repo.**

## Decoding a DeepLabCut 3 model ourselves
- Default head: `heatmap` (B,K,H/s,W/s) and `locref` (B,2K,H/s,W/s). ResNet-50 = timm `resnet50_gn`, output stride 16, one stride-2 deconv → total stride 8.
- Decode: per-channel argmax; `x = col*stride + stride/2 + locref_x*7.2801` (same for y); score = heatmap value (`apply_sigmoid: false`, clipped 0–1). Input: ImageNet mean/std.
- RTMPose head: SimCC x/y vectors; argmax ÷ `simcc_split_ratio` (2.0); 256×256 crops.

## SLEAP on disk
- `.slp` is HDF5: `/metadata` attrs `format_id`, `json` (skeletons, nodes); `/videos_json`, `/tracks_json`, `/suggestions_json`.
- `/frames` (frame_id, video, frame_idx, instance_id_start/end); `/instances` (instance_id, instance_type, frame_id, skeleton, track, from_predicted, score, point_id_start/end, tracking_score); `/points` (x, y, visible, complete); `/pred_points` (+ score).
- Embedded frames (`.pkg.slp`): `/video0/video` (encoded PNG/JPEG bytes), `/video0/frame_numbers`.
- Models: legacy `best_model.h5` + `training_config.json`; sleap-nn `best.ckpt` + `training_config.yaml`.
- sleap-nn: `sleap-nn export --format onnx` → `model.onnx` + `export_metadata.json`; peaks decoded in-graph (uint8 in; `peaks` (B,nodes,2), `peak_vals` out); marked experimental. Loads legacy Keras weights, UNet only.
- sleap-io (BSD-3): reads SLP, NWB, DLC (**CSV only, not `.h5`**), COCO, Label Studio, JABS; heavy dependencies (pynwb, shapely, skia-python).
- Lightning Pose: `litpose export` → ONNX. Requires Linux/WSL2 + NVIDIA GPU.

## Speed (published)
| Model | Setting | CPU | GPU |
|---|---|---|---|
| DLC-live ResNet-50 bottom-up 658×302 | PyTorch / ONNX | 3 / 7 FPS | 271 / 36 FPS |
| same, resized ×0.25 | ONNX | 76 FPS | 195 FPS |
| RTMPose-s 256×192 | ONNX Runtime, i7-11700 | 4.48 ms | 1.39 ms (TensorRT) |
| RTMPose-m 256×192 | same | 11.06 ms | 2.29 ms |
| RTMPose-m AP-10K 256×256 | same | 14.16 ms | 2.40 ms |

Why CPU is slow in existing tools: full-frame inference through a large backbone, eager PyTorch (ONNX alone ≈ 2×), two-stage detectors, CPU-bound part-affinity grouping.

## Licences
| Item | Licence |
|---|---|
| DeepLabCut, napari-deeplabcut | LGPL-3.0 |
| DeepLabCut-live | **AGPL-3.0** |
| SLEAP | BSD-3-Clause-Clear |
| sleap-io | BSD-3-Clause |
| sleap-nn | **Conflicting**: `LICENSE` is GPL-3.0 text, `pyproject.toml` says BSD-3 → treat as GPL |
| Lightning Pose | MIT |
| MMPose, rtmlib | Apache-2.0 |
| SuperAnimal TopViewMouse / Quadruped weights | "Modified MIT", academic non-commercial, non-transferable → **cannot bundle** |
| `DeepLabCut/DeepLabCut-Backbones` (CSPNeXt) on Hugging Face | tagged apache-2.0 |
| timm ImageNet weights | code Apache-2.0; weight terms unclear |

## Workflow details worth copying
- Frame counts: DLC "100–200 frames gave good results"; SLEAP ~200 labels for 90% of peak accuracy.
- Frame selection: DLC k-means on frames downsampled to 30 px wide; SLEAP suggestions by image features, prediction score, velocity, point displacement.
- Augmentation: DLC rotation ±30°, scale 0.5–1.25, noise, motion blur; SLEAP rotation ±180°, scale 0.9–1.1.
- Refinement: DLC `extract_outlier_frames` — `jump` (20 px), `uncertain` (p < 0.01), `fitting`.
- Identity: DLC assembly → Kalman trackers → `TrackletStitcher` → optional re-ID transformer. SLEAP: candidate window (5 frames) with keypoint similarity + Hungarian, optional flow; 22.7 switches per 100k frames for mice (paper).

## Recurring complaints
GPU not used / CUDA mismatch (DLC #2623, #2644); Windows install confusion (#3219); Apple Silicon (#2590, #2874); labelling GUI freezes and crashes (#2453, #3524, #3462, #3165); dependency drift (#2624, #3162); **silent label loss on save** (napari-deeplabcut #253); moved projects break on absolute paths; CPU analysis "at least 4 hours for a 15 minute video"; out-of-memory on long videos; no assay measures; identity swaps (DLC #2466, SLEAP #2457); SLEAP install failures (#2244, #2240) and GUI freeze on large projects (#2907); SLEAP GUI frame differs from other readers (discussion #2034).
