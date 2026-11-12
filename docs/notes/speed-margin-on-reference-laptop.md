Summary: On the reference laptop, decoding and naive tracking of 720p video run 11–30× faster than real time, so robustness may cost speed.

Measured 2026-11-12 on an Intel i5-13450HX, 16 GB RAM, Windows 11, with throwaway scripts on the sample videos (1280×720, H.264, 30 fps):

- PyAV decode to greyscale: about 900 frames per second with default threading. The design reviewer measured about 425 on one thread and about 2,400 on all threads, so **always state the thread count with a decode figure**.
- OpenCV decode at full resolution: 424–655 frames per second (thread count not controlled).
- Naive tracker (median background, signed difference, largest shape, **half resolution**; the tracking loop is single-threaded but OpenCV's decoder may use several threads): about 335 frames per second. Per-core speed is not yet measured.
- Timestamp index of an 8-minute video by demuxing only: 0.4 s.
- Exact seek: 27 ms mean; 28 of 30 exact in the throwaway script (not yet explained).

The naive tracker lost the animal in 0.67% of plus-maze frames and 0.13% of Y-maze frames. Only 12 overlays were checked by eye, so this is a feasibility signal, not an accuracy figure.

**How to apply.** The bar for general detection is ≥ 5× real time on one core. Spend the remaining margin on per-pixel noise models, shape analysis and whole-track smoothing. Do not add hardware decoding or a compiled extension until a measurement says it is needed.
