A home cage's every-hour tracking is affordable only on every third frame or so and several videos at once; the frame step costs nothing measurable on drawn hours, and memory stays flat over a run of files.

Measured 2026-12-05 (H5, `docs/HOMECAGE.md`; `eval/results/homecage/h5_speed.json`):
- `CageOptions(every=N)` hands the tracker every N-th frame, as if the video had a lower frame rate (`multi._EveryNth`). The tracker itself is untouched: it treats a frame it skips as a frame where the mouse was lost, so a step inside its loop would have listed a contact on every frame. `Tracks.frame` holds each row's video frame (`frame_step` in attrs), and anything that reads pictures goes through it (`homecage.names.file_pictures`).
- On drawn hours at 15 fps, every 2nd and every 3rd frame (7.5 and 5 per second) found as many mice as every frame:
  - busy hour: 92.7%, 92.3%, 91.9% found, no unlisted name change;
  - asleep hour: 98.5%, 99.6%, 99.7% accounted for, with stray positions down from 2,445 to 2 or 3.
  - The H4 measures held: heap sleep 98%, nest 99%, pairs within 0.4%. Untested: fast chases on real video.
- Speed is about 27 frames tracked a second per process, whatever the step. Processes scale almost perfectly: 54 frames/s with 2, 103 with 4, 143 with 8 (16 logical processors, each process about 390 MB at its peak on a 20-minute file). A cage-day at 5 tracked frames a second (432,000 frames) takes about 4.4 h in one process, 70 min with four, and ten cages' day about 8.4 h with eight.
- Fourteen files in one process: 156 MB after the first, 166 MB after the last, peak 248 MB. Nothing grows with the number of files.

How to apply:
- Track the hours with the step and several processes (`vole.machine` picks how many); keep full rate for chosen windows.
- Done in session 35 (2026-12-06): the study screen tracks several files at once (`HomeCageWorkspace.track_jobs`, one process per two processor threads, at most eight): 14 drawn files 6.6 times faster with eight, a cage-day about 48 min. The outline step was made twice as fast with identical results, but in a home cage the learned splitter is the larger cost (`several-mice-tracking-speed.md`); one cage-day in under 3 h in a single process is still not reached.
- Tracking every n-th frame leaves more contacts for a person: the coat decides a contact only with ten tracked frames of each mouse alone on each side (`multi._signature`), which at 5 tracked frames a second is two seconds. CalMS21 (black and white mouse, infrared home cage, session 35): 53% of contacts listed against 41% on every frame; names after checking 90% against 93%. Asking for the same time instead (at least 3 frames) listed a quarter fewer but decided a few wrongly (names after checking down on 3 of 10 videos): not kept. Look-alike mice are named per file by the learned look (H3), where this rule never decides anyway.
