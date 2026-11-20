With several look-alike mice in one arena, frame-to-frame following keeps the names better than any rule applied afterwards: motion across a contact must never exchange names (wrong 5 times in 6), only confirm them; following the contact again backwards is the one second witness that helps; and on real video most unlisted name changes came not from contacts but from mice lost and found again (several at once, or one coming back where another was), which are now contacts too. The review burden for climbing mice and groups could not be brought under half without leaving wrong names unlisted.

Session 16 (2026-11-19), milestone 6. Code: `src/vole/tracking/classical/multi.py`; measures of names kept:
`src/vole/evaluation/identity.py`; contact-by-contact evidence: `eval/tools/social_contacts.py --group tune|test`;
real clips: `eval/tools/multi_real.py`.

**A tail joining two mice lost one of them.** The one-animal segmentation keeps only the largest strong
piece of each region; when a tail touches another mouse the two bodies are one region and one mouse
vanished (drawn pair, 57 s). With several animals `scan_frame(..., pieces=True)` gives one candidate per
strong piece of at least a quarter of a mouse.

**Drawn mice must not pile up.** Independently walking drawn mice walked straight over each other (bodies
fully stacked), which nobody could resolve and real mice rarely do. Social scenarios simulate the mice
together (`simulate_group`): a follower seeks another, centres never closer than 0.4 body lengths
(0.15 for the "climbing" pair). Each mouse keeps its own random draws, so every older drawn video is
unchanged to the last value (checked).

**Which evidence to believe at a contact** (drawn 'tune' videos, 144 contacts of look-alike mice, 13 ending
with the names exchanged):
- The online match inside a merged shape, seeded with the predicted positions, was usually right.
- Motion carried across the contact (entry and exit positions, direction of travel, heading) proposed 6
  exchanges, 5 of them wrong. It may only confirm the names kept (margin 0.6 body lengths, contacts up to 2 s).
- The *online margin*, how close the frame-to-frame match ever came to the other naming during the contact
  (body lengths), separated them: no contact with a margin of 0.85 or more ended wrongly; threshold 0.9.
- Appearance (median contrast and size of each name alone before and after) decides when the animals
  differ by 4 within-animal spreads (the marked pair: 0-2 contacts listed of 20-28). When it favours an
  exchange by 1 spread or more, nothing else may confirm the names: this caught the octagon's grey-lit and
  black mouse, which motion had wrongly confirmed.
Held-out 'test' videos: 152 contacts, 18 ending exchanged, all 18 listed, 38% of contacts listed.

**The review burden is the weak point.** Pairs that only touch: 10-28% listed. A pair that climbs over each
other, three mice, four mice: 56-63% listed, over the design's bar of half. Positions are fine throughout
(median 1.1-1.5 mm from the truth, found 99.98-100%).

**Real clips.** Three mice in Project Aeon's large arena (12 s, a person proofread the names): found 99.9%,
4.1 mm median from the person's centroids, the one exchange (all three huddled from 5 to 9 s) listed. Two
mice in a dim octagon against SLEAP (not proofread, 3 min): found 98.4%; centres a median 15 mm from SLEAP's
(the outline sits on the dark underside of a grey-lit mouse); 14 name changes against SLEAP, all at
listed contacts, 12 of 17 contacts listed. A name change is counted once a name stays on the other animal
for 0.5 s: shorter runs are flicker of the matching, not names moving.

**Lowering the review burden (session 16, later).** Among listed contacts, nothing the tracker measured
(margin, motion, duration, look, number of animals) separated the right from the wrong: every rule found on
the tuning videos that left no wrong contact unlisted freed at most 4 of 59. What was added:
- *Backward pass* (`_backward`): each contact followed again from the forward positions just after it to
  just before it. Disagreement: forward wrong 6 of 8 (tune) and 6 of 8 (test): the backward names are taken,
  the contact stays listed. Agreement is not proof (7 of 51 listed tune contacts agreed and were wrong), but
  every contact left off the list on both sets had it, so it is now required, and with it the margin
  threshold came down to 0.85 (none wrong on tune; 0.8 left one).
- *Reporting bug*: after an exchange, later contacts were reported by internal labels; the backward pass made
  exchanges common and it showed as an unlisted name change. Contacts are now reported under final names.
- Tried, off (`BODY_SPLIT`): cutting a joined shape along the previous frame's bodies (three mice much better,
  pairs and four mice worse: a bad cut carries forward), or along each animal's shape when last alone (worse).
Result on the test videos: wrong names after contacts 18 -> 15, listed 57 -> 54; per video 9% and 24% (pairs),
0% (marked), 56% (climbing), 56% (three), 58% (four). Names right before checking: three mice 74% -> 83%.
Octagon 10 of 17 listed (12), name changes against SLEAP 12 (14). The remaining burden is the look-alike
case itself: identical drawn silhouettes that overlap give a person nothing to tell them apart by either.

**Real video, session 17: names lost away from contacts.** UDMT's three black mice (7 min, a person's names
every 4.5 s, `eval/tools/udmt_real.py`): the session-16 tracker left 16 name changes unlisted (50 in all).
- Whole frames thrown away as a hand when the three bunched at the floor's edge (the size limit was also set
  from a wrongly typed mouse length in my tool: 55 px instead of the 84 the Check step estimates): every mouse
  lost for up to a second, names given out again by position. Now any stretch with two or more animals lost at
  once is a contact ("lost", `_mark_lost`).
- One mouse lost alone for 0.3 s, far from the others, came back on the mouse another name was following, which
  leapt to the third: an animal found again within 1.5 body lengths of where another just was, or a one-frame
  leap of over half a body length beside another, is now a contact ("hidden", `_mark_reappear`).
- The brightness-and-size rule decided when its choice won by 2 spreads; on these mice it won by 0-4.9 and
  exchanged names wrongly. It now needs 10 spreads (drawn mice told apart by coat: 77-93, none wrong).
After the three: unlisted name changes 16 -> 8 -> 1 -> 0; contacts listed rose to 91 of 130 (70%). Learned
identity, confirming kept names between two mice, brings that to 66 (51%) with none unlisted
(`learned-identity-needs-an-exam.md`).
A person's frames inside a contact are not used to judge (the boxes overlap; the nearest box is a guess).

**Faint patches are not animals (session 17, UDMT's five mice).** A shadow on the wall just beyond the floor,
8-10 grey levels darker than the empty arena (mice: 139-187), was animal-sized; when two real mice touched and
made one region, the tracker took the shadow as the fifth mouse for 12 s and listed nothing, so their names
changed unlisted. Regions fainter than a fifth of the strongest animal-sized region in the frame are now dropped
(`FAINT_REGION_SHARE`, `_not_faint`). Effect, tracker alone: five mice 138 -> 101 of 188 -> 177 contacts listed,
unlisted 1 -> 0, found 97.3-98.3% -> 99.2%; three mice 91 -> 51 of 130 -> 117 listed, found 98.3-98.8% ->
99.3-99.5% (the same shadows had made false contacts there). Drawn suite, Aeon and octagon unchanged. The rule was
found on the five-mouse video, so that video is no longer untouched for the tracker.

**Not done.** Splitting by shape (two mice lying side by side are split by nearest predicted centre only);
a whole-video pass that joins fragments by appearance (DESIGN 6.2: learned identity does this, but on real
mice may only confirm); the Check step's preview shows one animal.
