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
