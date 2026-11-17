Summary: On an arena with a light and a dark floor (plus maze), an animal standing across the border is outlined too tightly on the dark side, which shifts its body centre towards the light floor; judging each pixel against its own floor fixes synthetic videos but makes real ones worse, so it was withdrawn.

**What happens (found 2026-11-13).** The silhouette keeps pixels whose darkening is at least a
share of the region's *strongest* darkening (`core_fraction`, `loose_fraction` in `segment.py`).
A black mouse darkens a white floor by about 170 grey levels and a dark closed-arm floor by
about 24. When it stands across the two, the threshold comes from the white side and most of
the half over the dark floor falls below it. Seen in:
- synthetic dark-animal plus maze, five minutes: body centre 14.7 mm off and head and tail the
  wrong way round in 94% of frames while the animal rests across the centre and a closed arm;
- synthetic standard plus mazes, five minutes: centre error 2.6–2.9 mm (bar: 2 mm), against
  0.8 mm in the 12-second version, because walls beside the arm act the same way;
- the owner's real plus-maze videos, by eye (`eval/out/assay_dev/cmp_old_new.jpg`, not in git):
  on frames across the centre and a closed arm the outline is slightly too narrow in the dark arm.

**Tried and withdrawn the same day.** The reference for each pixel was made "the strong
difference, moved by how much darker this pixel's floor is than the floor under the strongest
pixels". Together with the background fixes kept that day:

| | Before | With the per-floor reference |
|---|---|---|
| Synthetic standard plus maze 5 min, centre error | 2.9 mm | 1.0 mm |
| Synthetic Y-maze, distance ratio | 1.020 | 1.007 |
| Synthetic dark-on-dark 12 s: centre error; frames doubtful | 4.2 mm; 49% | 1.9 mm; 19% |
| **Real open field, nose error, 90th percentile (% body length)** | **9.4** | **30.8** |
| **Real open field, head and tail wrong way round** | **1.9%** | **3.5%** |
| Real plus maze (owner), frames marked doubtful | 0.04–1.2% | 5.6–7.7% |
| Real plus maze (owner), centre time, three animals | 75, 47, 36 s | 52, 43, 34 s |

On the real plus-maze frames the new outline was visibly too *wide* in the dark arm: it took in
the dim surroundings of the animal. The reason is physical. A shadow removes a share of the
light, so on a dark floor a shadow darkens almost as much as the animal does (about 17 against
24 grey levels in the owner's closed arms). A threshold low enough to keep the animal there
keeps its shadow too. Excluding pixels where the floor is as dark as the animal was also tried
and was worse still (it cuts silhouettes along every wall).

**What this means for results today.** On the owner's videos the body centre of an animal
standing across the centre square and a closed arm is uncertain by up to about 1 cm (the two
outlines' centres differ by 8 px at the 95th percentile; 2–6% of frames change zone between the
two). Centre time and closed-arm time are the measures affected; the blind zone check cannot see
it, because those are exactly the frames the labeller called "on a line".

**How to apply.**
- Do not tune this on synthetic videos again. It needs real frames with the outline or body
  centre marked by a person, on a two-coloured arena. The two-minute validation check planned
  for milestone 2 produces exactly that; so would manual scores from the owner.
- Ideas not tried: use colour (a black mouse and a grey shadow differ in more than brightness;
  the tracker works on grey only); use the body's width on the light side to bound it on the
  dark side; fit the shape across the border instead of thresholding it.
- The synthetic generator should get a two-coloured floor *with* a shadow, or it will keep
  rewarding the wrong fix.
- State this uncertainty wherever plus-maze centre time is reported.

**Seen again (2026-11-17, place-preference box, drawn).** A three-compartment box with floors of 210,
160 and 95 grey and a mouse 90 grey levels darker than each floor: the outline stopped at the edge of
the darkest floor, worst compartment time 1.2% of 15 minutes off (bar 1%), centre error 12% of body
length at the 95th percentile. With the darkest floor at 120 every bar passed (0.33%). The harness keeps
the 120 version; the tracker was not changed, as above. Place-preference boxes with a black and a white
side are common, so this limit applies to them: say so when a lab's box has very different floors.

**And on a Barnes maze (2026-11-17, drawn).** Forty dark holes (45 grey) on a light table (200), a
mouse 90 grey levels darker than the floor under it: over a hole the outline is trimmed and the body
centre moves up to about 4 px (1 cm at 3.5 px/cm); one 3 s stretch was put in the wrong quadrant at the
table's edge. A second 1.7 s stretch came from the quadrants' meeting point at the table's centre, where
a 0.5 px error decides the quadrant under the harness's 2 cm entry rule (the Barnes assay itself counts
quadrants with no entry depth). The scenario `standard_barnes_maze_3min` keeps both as recorded failures
(worst quadrant 2.5% of the test, 2 of 27 entries); the tracker was not tuned on it.
