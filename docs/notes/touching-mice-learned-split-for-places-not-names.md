A small network trained on other labs' outlined mice splits touching mice far better than nearest-centre splitting, but letting it decide names made more contacts listed; it now shapes only what is reported (position, outline, pose crop) while names keep the classical split, and it stays off when a dark and a light mouse share the arena.

Session 27 (2026-12-01), `docs/TOUCHING.md` step 3. Code: `vole.tracking.split` (crop, grouping, ONNX Runtime),
`vole.tracking.split_train` (PyTorch, training add-on), `multi._learned_parts`, `_Detection.shown`. Model:
`src/vole/pose/models/mouse_splitter.onnx` (not in git, like the general pose model; card `.json` beside it) made by
`eval/tools/split_damm.py patches|train|check`. `VOLE_LEARNED_SPLIT=0` turns it off (comparisons).

**Method.** Panoptic-DeepLab's grouping (Cheng et al. 2020), from the paper: a 0.9 M-weight U-Net sees a 128 px
cut-out 2.4 animal lengths wide (the picture scaled to its own median and spread, and the tracker's shape) and gives,
at half resolution, animal or not, a map of body centres, and each pixel's step to its own centre in animal lengths.
The shape's pixels go to the centre their step lands nearest; it needs as many clear centres as the tracker counts
animals, else nothing. Trained on DAMM's detection sets (Kaul et al. 2024, CC BY 4.0; every mouse outlined): 7,317
patches, each mouse 64 px long; half the examples get another mouse pasted on to touch or overlap (copy-paste,
Ghiasi et al. 2021) so touching is common with exact outlines. Held out: the `golden_*` sets (the lab of DAMM's
tracking clips) and `mars_multi` (CalMS21's cage); rats left out. 8,000 steps, 36 min on the laptop GPU.

**Held-out pictures, 122 touching pairs:** each mouse's part overlaps its true outline at IoU 0.987 on average (none
below 0.5); nearest-centre splitting given the *true* centres 0.866. After 300 steps it was already 0.959.

**In the tracker the first wiring disappointed.** With the learned parts also feeding the frame-to-frame match, UDMT's
three black mice had 55 contacts listed instead of 51 and the drawn pairs 7 and 13 instead of 2 and 7; names right
before review fell in the drawn trio (83% to 71%); no unlisted name change. The learned split puts each centre where
the body really is, so two mice side by side have close centres and the match is unsure; nearest-centre splitting
seeded by the predictions looks surer than it is, and the contact rules were set on it. A first bug: a learned part
that was nearly nothing lost a mouse (found 98% instead of 99.4%); parts under 0.3 of one animal's core are refused.

**Kept: names from the classical split, places from the learned one.** Each classical part is shown as the learned part
it overlaps most (best overall match). UDMT: listed 51, names exactly as before, centre while touching a median 3.5%
of a length (p95 11.2%) against 4.6% (15.2%); drawn social suite: listed and names identical, p95 centre 8.0% against
9.8% of a length (pair). With learned identity and pooling on the GPU, UDMT: 0 of 117 listed, names right on all 94 of
the person's frames; the general pose model's nose inside another mouse's outline while touching 10.2% of moments
(was 14.5%; tail base 3.4%, was 5.1%; judged against each run's own outlines, which also changed).

**Not with a dark and a light mouse (polarity "both").** On a light floor the tracker's shape holds only the light
mouse's strongly contrasting core; given that shape the network mixed the two mice's pixels and the coat's margin at
contacts fell from about 25 spreads to 5-9 (DAMM home cage: 8 of 13 contacts listed instead of 0). Their contrast names
them anyway. The real problem there is finding the light mouse at all (CalMS21: a white intruder on light bedding,
found as a small core, lost by the walls; the white head cable sometimes taken for it), which a learned finder would
address, not the splitter.
