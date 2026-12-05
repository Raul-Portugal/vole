Summary: Tracking three real mice runs at about 39 frames per second on the laptop processor, and half of that time is the outline step's distance grown one pixel ring at a time; that step, not decoding or the learned models, is what to speed up before any long or 24/7 recording.

Measured 2026-12-05 (session 34, for `docs/HOMECAGE.md`): `eval/tools/udmt_real.py --clip mice3 --identity off`
(UDMT three black mice, 652 x 636, 67 fps, 27,980 frames) took 11 min 55 s in one process with the machine otherwise
quiet; results identical in contacts (117), listed (51) and unlisted name changes (0) to the recorded run.

cProfile of the first 60 s (4,020 frames, 98 s, `track_video_multi`, brightness finder chosen):
- `shape.analyse_shape` 49 s, of which `distance_inside` 31 s: a geodesic distance computed by repeated
  `cv2.dilate` (2.1 million calls a minute), plus `_thin_pieces` 12 s and `_snout_tip` 9 s;
- `segment.scan_frame` 25 s (connected components, pieces);
- `split.split` (the learned splitter of touching mice, ONNX on the processor) 14 s, 624 calls;
- decoding 1.5 s; learning the background 2 s.

How to apply: a one-pass geodesic distance (or computing it on a smaller working picture) should roughly halve the
time; it moves outlines, so run the full regression set in CLAUDE.md before keeping it. For long recordings,
tracking every second or third frame cuts the cost further, but whether names survive larger gaps between frames
has not been measured.
