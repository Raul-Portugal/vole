On the first real light/dark box video (four tiny boxes, 320 x 180) Vole puts the mouse in the right compartment at 97% of clearly placed moments, but in one box it took a fixed spot of the dark floor cloth for the mouse for about 89 s, halving that box's light time.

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

**How to apply.** The light/dark box works on a real video with a visible dark compartment; a
fixed false spot in a dark, textured compartment is the failure to look for. The Review step's
doubtful marks show it (box A 42% doubtful). Fixing it belongs with gap 9 (resting animal), with the
full harness and real-frame checks; this video is a good test case for it.
