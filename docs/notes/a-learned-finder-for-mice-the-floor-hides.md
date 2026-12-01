A white mouse on white bedding is found by a small network that knows what a mouse looks like, chosen per video only when brightness clearly fails; on everything brightness already handles it stays out.

**The problem (session 28, 2026-12-01).** The fast tracker finds an animal by its difference from the empty arena.
DAMM's three white mice on white bedding (`eval/tools/damm_real.py --clip white3`): found in 0% of frames. The
regions it found there were bedding, not mice.

**What was built.** `vole.tracking.finder` (ONNX Runtime) and `finder_train` (PyTorch); `eval/tools/finder_damm.py`.
A U-Net (2.1 M weights, first layer halves the picture, five levels, widths 24-192) sees the tracker's working
picture (a mouse about 40 px long), cut to the floor plus one body length, scaled to its own median and spread, and
gives per pixel how likely it is a mouse's body (tail excluded, as DAMM's outlines have it). Trained 12,000 steps
(14 min on the laptop GPU; the data workers are the bottleneck) on DAMM's outlined pictures with random turns, sizes
0.7-1.45 of the expected length, light, blur, noise, compression and mice pasted from other pictures onto other
floors. In the tracker the map replaces the brightness difference for finding candidates
(`segment.scan_frame(..., learned=)`); the band watched for hands and the coat's sign for polarity "both" still use
brightness.

**Held-out results** (the Golden lab, CalMS21's cage and the white-on-white sets left out of training):
- pictures: white mice on white bedding 41% and 62% of mice found (two cameras), other held-out sets 89-100%;
- DAMM `white3` tracked: found 84% of the person's mouse-frames, centre p95 15% of a body length, names right 95%,
  no unlisted name change (brightness: 0%);
- DAMM infrared pair, forced: found 80% (brightness 75%), centre p95 23% (35%), names 90% (73%); CalMS21 clip,
  forced: found 74% (brightness 87%), so the learned finder is not better everywhere.

**Choosing per video ("auto", the default).** 30 frames spread over the video, both ways. Learned only if it finds
clearly more animals (15 points of the animals), or as many while (a) brightness's unusual pixels cover under half of
each learned body and (b) the learned finder holds under half of each brightness region to be a body. Both (a) and
(b): on the drawn glare video the learned finder took the glare spot for a curled white mouse; brightness saw the
mouse and rightly not the spot (a alone chose learned there, the centre p95 went from 2.4% to 19%). Use brightness's
loose pixels for (a), not its core: under glare a drawn mouse's core covered 30% of its body. Missed: the DAMM
infrared pair, where learned is better but brightness finds regions on more sampled frames; no statistic tried
separated it from CalMS21, where brightness is better.

**What did not help.**
- A second input channel with the difference from the empty arena (for DAMM pictures, the median of each set's
  pictures): worse on white-on-white pictures (7-27% found), probably because the network learned to lean on a
  difference that is faint exactly there.
- The plain U-Net with a full-resolution first layer: about as accurate, 2.3 times slower (34 ms against 14 ms per
  394 x 316 picture on the processor).

**Also fixed here (gap 21).** A rig where something "reaches in" on most of the frames sampled for the empty arena
(the diazepam open field: walls hugging the floor, the mouse's reflection in them) gets a narrow watched band, 0.2
body lengths, without a setting (`RIG_FOREIGN_SHARE`, `band_narrowed` in the record). The share must be judged
against the final empty arena: against the first estimate nothing looked foreign.

**Reproducing.** Both decisions are recorded as settings: `finder` ("brightness"/"learned", with the network's file
and checksum in `tracker.finder.model`) and `narrow_band` ("on"/"off"). Records from before have neither and mean
brightness and no narrowing; a "learned" record refuses to run with another network. The independent review caught
that narrowing was first not a setting, so an old record of a rig could have come back different.

**Evidence is thin on the headline case:** one white-on-white clip, 5.8 s judged by a person; the shipped model was
trained on that set-up's pictures (it finds 100% there), so only the check model's 84% is a fair number.
