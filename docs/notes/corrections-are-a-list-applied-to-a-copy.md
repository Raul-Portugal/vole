Summary: A user's corrections are a list of small records applied in order to a copy of the tracker's output; the tracker's tracks are never edited, undo is "apply the list without its last entry", and the list travels in the run record.

**Decided 2026-11-13 (milestone 2).** `vole.corrections.apply_corrections(tracks, corrections)` returns new tracks. Three kinds: `set_point` (frame becomes CORRECTED), `not_visible` (a stretch becomes NOT_FOUND), `interpolate` (frames strictly between two frames that have a position become INTERPOLATED, on a straight line in time, so dropped frames are weighted correctly).

**Why a list and not an edit.**
- The design promises raw coordinates are never overwritten. With a list the promise is structural: there is no code path that writes into the tracker's arrays.
- Undo and redo are exact and free: remove or re-add the last record and apply again. No inverse operations to get wrong.
- The run record lists every correction, so `pipeline.reproduce` gives the corrected numbers from the record alone, and a reader can see what was changed by hand.

**Rules that are easy to get wrong.**
- Corrections name frames by their number in the video, not by row in the track.
- A corrected frame keeps nothing the tracker said about it (other points, outline, heading, size): the user has just said the shape was wrong. Points the user adds to an already corrected frame are kept. So the "share of the body in the zone" rule sees no outline on corrected frames and leaves the animal in the zone it was in.
- The check of the tracking (`vole.validation`) is always computed against the tracker's own output, never the corrected tracks; otherwise correcting a checked frame would make the tracker look better.
- On disk: `<video>_tracks.h5` is always the tracker's output; corrected tracks go to `<video>_tracks_corrected.h5` and the list to `<video>_corrections.json`. The per-frame table shows the corrected tracks and each frame's state says "corrected" or "interpolated".
- In the application `VideoResult.tracks` is the tracker's output and `VideoResult.shown_tracks` (= `analysis.tracks`) is what to draw and export.
