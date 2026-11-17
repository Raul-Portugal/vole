On the first real light/dark box video (four tiny boxes, 320 x 180) Vole puts the mouse in the right compartment at 97% of clearly placed moments; in one box it stayed on a fixed spot of the dark floor cloth for about 80 s while the mouse was elsewhere. Fixed in session 10 (the tracker gives up a still, faint spot for a much stronger region moving elsewhere): 147 of 149 moments (98.7%).

Session 9 (2026-11-17). Video: OpenBehavior's "Pennington_mouse_light dark box_exploration_01"
(Zachary Pennington and Denise Cai, CC BY 4.0), downloaded with the owner's yes to
`eval/data/openbehavior_ldb/`. Tool: `eval/tools/ldb_openbehavior.py run|sheets|score`; results in
`eval/results/ldb_openbehavior/`.

**The video.** 320 x 180 pixels, 25 fps, 12 min. Four boxes from above (two panels of two), black
mice, the lit compartment at the top of each box, the dark one at the bottom with an uncovered dark,
crumpled floor cloth in which the mouse is still visible. Each box is about 51 x 103 pixels and a
mouse's body about 16 pixels long: far smaller than any video the tracker was tuned on. Each box was
analysed on its own with its own outline (the tracker searches only inside it); the outlines were
measured by eye on an enlarged frame; the scale is assumed (50 cm floor); window 600 s from the
start Vole found.

**Reference.** Blind labels, by the AI model running the session, of 40 random moments per box from
crops without marks, made before the tracker was run: light, dark, or "line" when the body centre sat
on the border (11 of 160). Not a person.

**Measured.**
- Mouse found in 95-99% of each window; marked doubtful in 14-42% of frames (box A the most).
- Agreement on clearly placed moments: 144 of 149 (96.6%). Boxes C and D: 75 of 75. Box B: 34 of 35
  (one moment not found). Box A: 35 of 39, all four misses moments when the mouse was plainly in the
  light half and Vole said dark.
- Cause in box A: the track sat on one spot of the dark half (46, 101) for about 89 s of the video,
  2201 of those frames marked doubtful, while the mouse was elsewhere. The spot is an ordinary fold of
  the cloth by eye. Probably the resting-animal ghost (`resting-animal-and-the-learned-background.md`):
  where the mouse rested, the learned background is wrong, and the recovery step may not trigger at
  this size. Not investigated further (it needs the full set of tracker checks). Other boxes have a
  favourite spot too (23-45 s each), mostly marked good, so some of that may be real resting.
- Box A's light time is 21.8% of the window; from the labels the error is about 4 moments in 39, so
  roughly 10 percentage points too little (40 moments give a wide margin).
- Latency to the dark compartment came out at 125-137 s in all four boxes: in the first frame every
  mouse is already in the dark half, and the compartment an animal starts in is not an entry. This
  recording does not start when the mice are put in the light compartment, so that measure means
  nothing here.

**Cause and fix (session 10, 2026-11-17).** Not the resting-animal ghost. The cloth under the spot
changed its folds partway through the test (about 270 s), so from then on the learned background is
wrong there and the spot is a faint animal-sized region (core about 50 px, contrast about 22 grey
levels; the mouse in the light is about 100 px and 100 levels, in the dark about 130 px and 27). The
mouse had walked over the spot; the tracker follows the region nearest its last position, so when the
mouse walked away it stayed on the spot. Fix (`_Takeover` in `tracker.py`): if the followed region has
stayed within 0.1 body lengths for 1 s while another animal-sized region, at least twice as strong
(core area x contrast) and beyond one frame's reach, was in view the whole time and moved, the tracker
takes the other one. Two still regions: nothing changes (a resting mouse and a still spot cannot be
told apart that way). Box A: time on the spot 101 s -> 22 s (what remains is the mouse really resting
there, four stretches checked on candidate size), agreement 35 -> 38 of 39, light time 21.8% -> 34.3%;
boxes B-D identical. The one remaining box A miss is the 1 s the rule waits as the mouse leaves.
A background that follows a floor that changes (bedding moved, cloth dragged) would be the root fix;
not attempted.

**How to apply.** The light/dark box works on a real video with a visible dark compartment; a
fixed false spot in a dark, textured compartment is the failure to look for. The Review step's
doubtful marks show it (box A 42% doubtful). Fixing it belongs with gap 9 (resting animal), with the
full harness and real-frame checks; this video is a good test case for it.
