# Mice that touch: plan (approved by the owner, session 27, 2026-11-30)

Why: for social tests, touching is the main weakness left. Names are safe (no unlisted name change on any real or
drawn video) but costly: the installed program has no learned identity (PyTorch is not packaged), so on UDMT's three
mice 51 of 117 contacts (44%, about 400 per hour) are left to the user. Where each mouse is during a touch has never
been measured (positions were judged away from contacts), and the pose model puts the nose inside the other mouse in
11-14% of touching moments on UDMT. The social measures have never been compared with a person.

How other tools do it (checked 2026-11-30): names over the whole video rather than frame by frame (DeepLabCut's
tracklet stitching; DIPLOMAT 2025, decoding over the whole recording, >75% fewer swaps on MABe mice, quick editing);
learning each animal's look (idtracker.ai 2025, TRex; Vole has idtracker.ai's method); a learned model outlining each
animal even when they touch (DAMM's Mask R-CNN, Annolid with the SAM family); proofreading as part of the work (SLEAP,
DeepLabCut).

## Steps, in order

0. **Measure the damage.** Positions and outlines in touching frames against DAMM's person outlines (every frame);
   social measures (investigation time, nose contacts) from Vole's own tracking against CalMS21's expert on its test
   videos (only 10 of the 19 test videos downloaded, about 3.4 GB: the owner's disk has 30 GB free; fetched member by
   member from the 28 GB zip, `eval/tools/remote_zip.py`); review load of the installed program per hour of video.
1. **Learned identity in the installed program**: PyTorch for the processor in the packaged build (release work);
   expected UDMT 44% -> about 16% of contacts to check. Measure the size of the build.
2. **Answers that carry over**: a contact the user settles becomes a certain link; identity decides again with it, so
   one answer can settle others. Two clear pictures (before, after) per listed contact, one key per answer.
3. **A small learned model outlining each mouse** (P6 extended): trained on DAMM's outlined mice (CC BY) and on the pose
   corpus' pictures turned into outlines by SAM 2 (Apache-2.0, offline teacher only, never shipped); run only when the
   fast tracker sees a merged shape; replaces the split by expected position; gives the pose model a cut-out of each
   mouse with the other blanked (why P5 failed: the tracker's ellipses are wrongest when mice press together).
4. **Names over the whole video**: names chosen across all contacts at once from motion, size and look, once outlines
   through contacts exist.
5. **Honest social measures**: a nose moment counts only when the nose lies inside its own mouse's outline; otherwise
   it is marked uncertain and the share reported.

## Bars

- No unlisted name change on UDMT, DAMM, the drawn suites (hard, as before).
- Installed program, UDMT three mice: contacts listed from 44% to 15% or less; drawn climbing pair and groups: half
  or less.
- DAMM touching frames: body-centre error at most 1.5 times the error when apart.
- Nose inside the other mouse when touching, UDMT: halved (model C 14.5%).
- CalMS21 investigation time per video close to the expert's (bar set from step 0's numbers, before any tuning).

## Progress

**Step 0, positions while touching (measured, session 27).** `eval/tools/touching_positions.py` →
`eval/results/touching/positions_*.json`. DAMM clips (a person's outline on every frame; black and white pairs, so the
coat names them): a mouse whose outline is within 0.05 body lengths of the other's is found 91-96% of frames (apart:
87-99%); body centre a median 8.7-13.2% of a body length from the person's outline centroid (apart 8.2-11.0%; ratio
0.84-1.6, the home cage worst); Vole's outline overlaps the person's less (median IoU 0.41-0.44 touching, 0.51-0.67
apart; Vole's outline is often only the strongly contrasting core, touching or not, and on CalMS21 the head cable is
sometimes taken for the white mouse). Names while touching 95-100% right (coat). "Near" (0.05-0.5 lengths apart) is
the weakest class for being found (80-86%). UDMT three black mice (a person's box every 4.5 s): touching (box centres
under 0.8 lengths) found 98%, centre a median 4.6% of a length from the box centre (p95 15%) against 3.2% (p95 9%)
apart: 1.4 times. **So where a mouse is stays usable while touching; outlines and the pose points on them suffer more.**

**Step 0, social measures against an expert (measured, session 27).** `eval/tools/touching_calms21.py` →
`eval/results/touching/calms21.json`. CalMS21 task 1, 10 of the 19 test videos (48 min; a black resident with a white
head cable, a white intruder), each cage's floor found from its median frame (one floor for all was wrong: the cage
sits differently). Vole's own tracking (polarity "both") and the general pose model, against the expert's frame
labels; "MARS" is the dataset's own points (a network trained in this cage), the best case for points. Names after a
correct review of listed contacts are assumed (users review); as tracked, 71% of frames carry the right names (93%
after review).
- Classifiers, the same 5 folds by video for both sources: **investigation F1 0.732 from Vole against 0.877 from
  MARS**; seconds per video r 0.93 against 0.99, mean difference 26 s against 8 s. **Mount F1 0.429 against 0.871.**
- One fixed rule (resident's nose within 2 cm of the intruder's nose, tail base or body axis): F1 0.63 against 0.77.
- Vole's points against MARS': with the centres closer than 0.75 lengths, 27% of noses more than half a length off
  (apart: 11%); body centre 14% (apart 6%). Nose inside the other mouse's outline on 15% of touching moments.
- Contacts listed: 336 of 815 (41%), mostly not touching itself: the white intruder on light bedding is found as a
  small core and lost near the walls (found 90-95%), and the white head cable is sometimes taken for it.
(An earlier scoring run overlapped the re-tracking and read a mixture of old and new tracks: 0.747 / 0.456; the
figures above are from the clean run.)
**So touching does cost the social measures: about 0.15 F1 on investigation and half the mount.** The biggest single
loss is the light mouse on a light floor (finding, not naming).

**Steps 2 and 4 together: names over the whole video (session 27).** `vole.identity.fragments.pool_chains`,
`contact_links`; `multi.IDENTITY_POOL`. After the look passes its exam (taken, as before, fragment by fragment),
fragments joined by contacts the tracking was certain of form chains; each chain's pictures vote together, chains get
their groups surest first (never one a coexisting chain holds), and each fragment takes its chain's group, certainty
and margin. A chain whose fragments coexist, or where a fragment sure on its own votes otherwise, is not pooled.
UDMT three black mice: GPU, **0 of 117 contacts listed (was 8), names right on all 94 of the person's frames**;
processor alone with the splitter, **6 listed, 12 from the same training without pooling** (an earlier processor run
without the splitter: 3, but its training ran longer); every decision the person's frames can judge right (11 of 11);
no unlisted name change anywhere. Drawn slightly different mice: 0, 7, 11, 17 listed (was 0, 7, 13, 17), every verdict
right; identical drawn mice: the look stays out, unchanged. This is where answers would carry over too (a contact the
user settles is one more link); not wired into Review yet, since the look already decides almost every contact on the
real video.

**Step 3, the learned splitter (session 27).** `vole.tracking.split` (NumPy and ONNX Runtime) and `split_train`
(PyTorch); `eval/tools/split_damm.py`. A 0.9 M-weight U-Net sees the picture and the tracker's shape (cut-out 2.4
animal lengths wide, 128 px) and gives animal / body-centre map / step to the own centre (Panoptic-DeepLab's grouping);
the shape's pixels go to the centre their step points at. Trained 8,000 steps (36 min, laptop GPU) on DAMM's outlined
mice (7,317 patches from 26 sets; half the examples with a second mouse pasted on to touch or overlap), the sets of the
lab behind DAMM's tracking clips (`golden_*`) and `mars_multi` held out. **Held-out touching pairs (122): each mouse's
part overlaps its true outline at IoU 0.987 on average (none below 0.5) against 0.866 for the classical split given
the true centres.** In the tracker (`_learned_parts`; a part under 0.3 of one animal: not used):
- First try, the learned split also deciding names: positions better, but more contacts listed (UDMT 55 against 51;
  drawn pairs 7 and 13 against 2 and 7, names right before review in the trio 71% against 83%); no unlisted name
  change. The learned split puts each centre where the body is, so side by side the two are close and the
  frame-to-frame match is less sure; the classical split sits on the predicted positions.
- **Kept: names from the classical split, places from the learned one** (`_Detection.shown`): the frame-to-frame
  match, motion, contacts, the backward pass and the look keep the classical split; what is reported and drawn of each
  animal (position, outline, heading, and so the pose model's crop) is the learned part that overlaps its classical
  part most. UDMT tracker alone: contacts listed 51 (unchanged), names unchanged, **centre while touching a median 3.5%
  of a length (p95 11.2%) against 4.6% (15.2%)**; drawn social suite: listed and names exactly as without it, centre
  p95 8.0% against 9.8% of a length (pair), trio median 1.27 mm against 1.37.
- Off for a dark and a light animal together: the tracker's shape holds only the light mouse's core and the split
  mixed the two (DAMM home cage, first try: 8 of 13 contacts listed instead of 0); their contrast names them anyway.

**Step 1, PyTorch in the installed program (session 27).** `docs/notes/the-installed-program-carries-pytorch.md`:
setup program 360 MB (was 212), installed 901 MB; install check passed; identity in the installed program runs on the
processor (UDMT: 6 of 117 contacts listed with the splitter and pooling).

**Step 5, honest social measures (session 27).** `vole.measures.social`: a nose point inside another animal's outline
and not its own is left out of nose to nose, nose to tail base and nose to body, and the time is reported per animal as
"Nose on the other animal: left out" (`nose_doubtful_time`). Hand-worked test in `tests/measures/test_social.py`.

**Bars (as planned):** no unlisted name change: met everywhere. Installed program, UDMT: 44% -> 5% of contacts listed
(bar 15%): met. Drawn climbing pair and groups at most half: not met (56-58%: the look stays out on identical drawn
mice, as it must). DAMM touching centre within 1.5 times apart: met on three of four clips before any change (home cage
1.6). Nose on the neighbour halved on UDMT: not met (14.5% -> 10.2%). CalMS21 investigation close to the expert: F1
0.73 against 0.88 for the dataset's points; mount 0.43: not met; the main loss there is finding the white mouse.

**Not done:** answers carrying over on Review (step 2's interface): pooling already links certain contacts, and on UDMT
the look decides nearly every contact; a user's answer would be one more link (`contact_links` takes them as they are).
