Summary: The tracker reports "not found" when no plausible animal exists; it never invents a position.

**Why.** ezTrack takes the centre of mass of the top percentile of the difference image, so it returns a position on every frame, including frames where the animal is absent or hidden (read in `LocationTracking_Functions.py`, 2026-11-12). No classical open tool writes a per-frame quality score. A confident wrong position is the one failure users cannot find.

**How to apply.** Segment a real shape with a size check in real units. Store a state per frame (good, doubtful, not found, corrected by user) and a confidence. Gaps stay as missing values; interpolation is a separate, visible, limited step and interpolated frames stay marked in exports. The evaluation counts positions reported when no animal is present; the bar is zero.
