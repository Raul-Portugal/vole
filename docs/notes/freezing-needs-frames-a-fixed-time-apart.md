Summary: freezing is measured on frames 0.2 s apart, not consecutive ones; on two scored real videos the old rule (consecutive frames, 0.5) found no freezing at all, the new one (0.9) agrees with the person on 85-88% of seconds with the threshold carried over from the other video.

**Data.** BehaviorDEPOT's demo videos (Gabriel et al. 2022, eLife 11:e74314; GPL-3.0, the repository's
and wiki's licence; videos from the demo-data folder the authors link from their README, annotations
from the repository's `demo` folder), in `eval/data/behaviordepot/` (not in git). Demo 1: conditioning
chamber with a grid floor, 50 fps, 1000 x 750, 2 min, one person's frame-by-frame freezing (20 bouts,
27.4 s). Demo 2: platform-mediated avoidance, mouse with a head implant and a white cable, 30 fps
webcam, 640 x 480, 2 min (27 bouts, 45.1 s). Only one person per video: no human baseline. Demo 7
(four raters) has scorings but no video. Run: `uv run python eval/tools/bd_freezing.py [--reuse]` →
`eval/results/bd_freezing/summary.json`.

**What was wrong.** The share of the outline changing between *consecutive* frames, divided by the
frame interval, has a floor set by the flicker at the outline's edge, which is about the same per frame,
so the per-second floor grows with the frame rate: at 50 fps a still mouse sat at 2.4 per second, the
same as the slowest tenth of moving. The provisional 0.5 was under the floor: 0 s of freezing found on
either video. The best consecutive-frame thresholds differed by video (2.7, 3.5) and transferred badly
(kappa 0.40 and 0.44).

**What works.** Comparing each frame with the one 0.2 s earlier (Video Freeze and Phobos also compare
frames a fixed time apart): real movement adds up over 0.2 s, edge flicker does not. AUC (freezing
lower than moving, signal averaged over 1 s) 0.94 and 0.94 against 0.88 and 0.82; 0.4 s was as good,
0.1 s a little worse; grey-level change instead of outline change was no better
(`eval/spikes/freezing_signal/`, `eval/results/bd_freezing/signal_spike.json`). Threshold chosen on the
other video: 0.95 on demo 1 (kappa 0.67 on frames, 88% of seconds, +10.0 s), 0.8 on demo 2 (0.65, 85%,
-9.4 s). Shipped 0.9 (between the two; chosen with both, so its +6.9 s / -3.6 s are too kind).
Short freezes are joined or missed: 16 and 12 stretches against the person's 20 and 27.

**Where it lives.** The compartment tracker stores the signal `changed_share_lagged` (already per
second) beside `changed_share` and `shape_change`; `ImmobilityRule(signal="changed_share_lagged")`
uses it as it is. Only freezing uses it (assay version 2). Tail suspension and forced swim keep their
consecutive-frame thresholds, chosen on their own videos. **Forced swim with the lag is worse**
(Sturman's 10 videos, four people, threshold chosen leaving each video out: 90.7% of seconds agree with
the people's majority against 92.6%, time error 25.4 s against 20.1 s; `fst_sturman.py --signal
changed_share_lagged`): water shimmer and strokes are not edge flicker. The same run re-tracked with the
changed tracker gave the recorded consecutive-frame result exactly (20.1 s, 92.6%). Tail suspension not
tried (its reference is AI blind labels).
