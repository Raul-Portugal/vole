# Classical and identity trackers: how they work (research record, 2026-11-12)

Read from source code unless marked [M] (memory) or "not verified". Not read: ToxTrac source (closed/not found), Ctrax, JAABA, MouseMove; Luxem 2023 and the AnimalTA paper were blocked.

## Detection

| Tool | Background | Segmentation | Position |
|---|---|---|---|
| ezTrack `LocationTracking_Functions.py` | `Reference()`: per-pixel median of 100 evenly spaced frames; optional empty-arena video | `Locate()`: abs / light / dark difference; mask; pixels outside a window round the last position multiplied by `1 − window_weight`; everything below the `loc_thresh` **percentile** zeroed; optional `MORPH_OPEN` with `wire_krn` for cables | `ndimage.center_of_mass` of the surviving difference image. No blob. |
| AnimalTA `Class_Video.py`, `Function_prepare_images.py` | `make_back()`: median of 10 frames; user can repaint; optional MOG2 | optional stabilisation and brightness normalisation; abs or signed subtract, optionally divided by background; fixed or adaptive threshold; 3×3 erode/dilate; contours; area filter in real units | contour-moment centroid |
| idtracker.ai v6 `segmentation.py` | 50 frames, median/mean/max/min, or custom image | `inRange` or `absdiff > threshold`; ROI mask; area thresholds; no morphology | contour-moment centroid |
| TRex | 25 frames, mean by default | signed or absolute threshold on background difference; size filters; also ships YOLO/SAM3 detectors | — |
| Bonsai `BackgroundSubtraction.cs` | mean of first N frames, optional running average | Bright / Dark / Absolute, fixed threshold | — |
| OptiMouse | median | Otsu × user factor; largest component | — |

ezTrack failure modes visible in code: the percentile threshold keeps a fixed fraction of pixels, so an absent or hidden animal still yields a position; reflections drag the centre of mass; its docstring warns the reference breaks if the animal is inactive ≥ 50% of the clip.

## Heading, nose, tail without a neural network
- idtracker.ai, Bonsai: axis from second-order moments only; no front/back.
- AnimalTA: skeletonise, endpoints, longest path; ends kept consistent by Hungarian matching; front/back by continuity only.
- **OptiMouse (strongest found):** remove tail by repeatedly peeling the perimeter (`trim_object_periphery`); nose = farthest perimeter point from tail end/base (seven variants incl. geodesic); repair flips afterwards (`correct_fast_transitions.m`). No licence file: reimplement the idea only.
- TRex `Outline.cpp find_tail`: tail = sharpest curvature peak; head = peak farthest from it. Paper concedes round shapes are hard.
- No measured accuracy on mice for any of these.

## Identity
- **idtracker.ai**: detection → crossing detection (area model: blobs > 4 SD above median area, plus a CNN) → fragments (need blob overlap between consecutive frames) → contrastive learning on fragment pairs (v6), fallback to accumulation on global fragments. GPU "highly recommended" (4 GB VRAM, 12 GB RAM); install test 1–6 min GPU vs 10–50 min CPU. One `estimated_accuracy` per session. `exclusive_rois` + `track_wo_identities` gives per-region identity with no network.
- **TRex**: kinematic matching (tree / approximate / Hungarian); tracklet ends when assignment probability < `track_trusted_probability`; merged blobs split by raising threshold or watershed; visual identification needs one segment with all animals separate. 99.07–99.98% on four videos (one 95.12%); training 30–202 min on i9 + 1080 Ti; no mice.
- **ToxId** (paper PMC5676683): Kalman + Hungarian fragments, matched by intensity-histogram correlation and Hu moments; 97.4% of crossings; weak for look-alike animals.
- **AnimalTA**: Hungarian on distance with a gate, optional Kalman, k-means to split a merged contour; no appearance; per-arena tracking via `pointPolygonTest`.
- Assessment: for 2–4 same-coat mice on CPU, kinematics + explicit crossing detection + human review of flagged crossings is the achievable target.

## Speed and memory
- ezTrack: OpenCV, single-threaded, streaming; nearest-neighbour downsample; no published FPS.
- AnimalTA: decord reader thread → queue(500) → assignment thread; multiprocessing up to 15 workers.
- idtracker.ai: OpenCV, 500-frame episodes in a process pool; crops in HDF5; its code comments note OpenCV seeking is unreliable.
- TRex: converts to `.pv` first.

## Outputs and correction
- ezTrack: per-frame CSV with parameters, batch summary, overlay AVI, trace, heat map. No correction UI. No per-frame confidence.
- AnimalTA `Interface_Check.py`: swap trajectories, interpolate, jump to next NA, re-track a portion (richest correction UI found).
- idtracker.ai: validator GUI with errors explorer and interpolator.
- **None of the classical tools writes a per-frame quality score.**

## Licences
ezTrack GPL-3 · idtracker.ai GPL-3 · TRex AGPL-3 (commercial licence for companies) · AnimalTA MIT · Bonsai MIT · BehaviorDEPOT GPL-3 · DeepBhvTracking GPL-2 · Pathfinder GPL-3 · DeepEthogram Harvard academic non-commercial · ToxTrac Apache-2.0 per SourceForge (source not found) · OptiMouse none.

## Recurring complaints (issue trackers, titles only)
Installation/dependency breakage (ezTrack #75 #19 #79, TRex #216, AnimalTA #10, idtracker.ai #103); notebook steps failing (ezTrack #88 #28); videos that will not open (TRex #88 #208); parameters hard to find (TRex #56 #257); cables (ezTrack #91 #42); batch with per-video ROI (ezTrack #52 #16); running without GPU (idtracker.ai #98 #89); long videos (idtracker.ai #57 #104); output formats (idtracker.ai #96 #108, TRex #61); identity per region (idtracker.ai #77).
