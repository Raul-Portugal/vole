With several look-alike mice in one arena, frame-to-frame following keeps the names better than any rule applied afterwards: motion across a contact must never exchange names (wrong 5 times in 6), only confirm them; a contact is listed unless the following never came near the other naming (0.9 body lengths), motion confirms it, or the animals look clearly different, and the look may veto a confirmation.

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

**Not done.** Splitting by shape (two mice lying side by side are split by nearest predicted centre only);
a whole-video pass that joins fragments by appearance (DESIGN 6.2); the Check step's preview shows one animal.
