Summary: In a home cage the learned splitter of touching mice, not the outline step, is the largest cost (58% of tracking on a busy drawn hour); the outline's inside distance is now about twice as fast with identical results, which gives about 10% overall, so throughput comes from tracking several files at once (6.6 times with eight processes).

Measured 2026-12-05 (session 34): `eval/tools/udmt_real.py --clip mice3 --identity off` (UDMT three black mice,
652 x 636, 67 fps, 27,980 frames) took 11 min 55 s in one process. cProfile of its first 60 s (98 s): `analyse_shape`
49 s, of which `distance_inside` 31 s (repeated `cv2.dilate`, 2.1 million calls a minute), `_thin_pieces` 12 s,
`_snout_tip` 9 s; `segment.scan_frame` 25 s; `split.split` 14 s (624 calls); decoding 1.5 s.

Session 35 (2026-12-06):
- `shape.distance_inside` now grows its rings on the mask's bounding box with OpenCV calls only (`dilate`,
  `bitwise_and`, `countNonZero`, `accumulate`: each pixel's step is the number of steps it has been reached for), and
  `analyse_shape` asks for end B's distances only up to the end zone it uses (`max_steps`). The distances are
  exactly those of the old loop, including its stop at the first ring that adds nothing (a pixel joined only
  diagonally is not reached when that ring is a cross; a scipy graph search that did reach it was the one difference
  found). Checked: unit test against the old loop (`tests/test_shape.py`), and tracks bit-identical on DAMM's
  home-cage, infrared and CalMS21 clips and on a drawn busy home-cage hour. About 2 times faster per call
  (420 -> 210 us on body-sized masks); a scipy shortest-path version was slower (graph building, 530 us).
- Busy drawn hour (20 min, four mice, every 3rd frame, one process): 220 s -> 199 s (27.3 -> 30.1 tracked frames
  a second). Profile of its first third: the splitter's ONNX `run` 35 of 62 s (1,734 calls, about 20 ms each on one
  thread), `analyse_shape` 15.5 s, `scan_frame` 2.5 s, decoding 1.6 s. Mice that touch or sleep together most of
  the time make the splitter dominate; UDMT's mice, mostly apart, made the outline dominate.
- Several files at once (`HomeCageWorkspace.track_jobs`, `vole.machine.homecage_processes`: one per two processor
  threads, at most eight): the drawn naming week (14 files of 5 min, 21,000 tracked frames) took 139 s with eight
  processes (151 tracked frames a second) against about 919 s of tracking in one (23 a second). A cage-day at five
  tracked frames a second (432,000 frames) is then about 48 minutes on this laptop.

How to apply: for one process, the next gain is the splitter (on the graphics card when one process runs, or fewer
calls on a still heap); the splitter shapes reported positions and outlines, so any change to when it runs needs
the full regression set in CLAUDE.md. Several processes need nothing more than memory (about 0.4 GB each).
