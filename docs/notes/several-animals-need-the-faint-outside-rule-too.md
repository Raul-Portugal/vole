The several-animal tracker threw away whole frames whenever change crossed the band outside the floor; a dark mouse at a white wall throws a faint change onto the wall, so both mice were lost on 7% of the owner's first social video. It now reads positions under the same faint-outside rule as one animal.

Session 30 (2026-12-03), the owner's three social-interaction videos (two black mice in a white open field, 5 min
each, `eval/tools/si_owner.py`; videos not in git).

**What happened.** Both mice "not found" together, in stretches of 1-3 s, mostly with a mouse at or rearing against
a wall: `_foreign` saw a change outside the floor joined to the mouse, 5-7 times an animal's area but about 1/25 as
strong (the wall darkening beside the mouse). One animal's tracker (`tracker._pick`) already keeps the positions
when only change much fainter than the animal crosses the band (`ignore_faint_outside`, from BehaviorDEPOT's plus
maze); `multi.track_video_multi` refused the frame on the first test. Now it asks the second question too; the frame
stays marked "foreign object" either way. A real hand (the mouse put in at 2.5 s) is as strong as a mouse and is
still refused.

**Also on these videos.**
- The test start was 0.0 s on the first video: the first mouse put in carried both names (the animals had never been
  seen apart), so "every animal found" held while the hand put in the second. The start now waits for the first frame
  on which every animal was seen apart (`first_apart`): 3.7 s.
- The Check step's preview looked for one animal, so two mice touching were "a hand or other large object; animal not
  found" with no outline. With several animals it now judges size against a group, as the run does, and outlines
  every animal-sized region (`FramePreview.others`).

**Measured (graphics card, before → after):** video 1 mice found 92.9/93.0% → 99.8/100% of the analysis window,
contacts to check 16 → 8; videos 2 and 3: 14 → 10 and 16 → 15. Real videos with a person's names: UDMT three mice
found 99.3-99.5% → 99.9-100%, still 0 of 117 contacts listed and no unlisted name change, exam 73/74 → 76/76;
DAMM five clips unchanged except CalMS21 (found 87.3 → 87.5%, contacts 15 → 12, 3 listed either way); drawn social
suite unchanged (no unlisted name change; the same three bars missed). Results `eval/results/udmt/mice_3_auto_s30.json`,
`eval/results/damm/*_off_auto_s30.json`.

**Names on these videos.** Learned identity missed its exam on all three in the first run (14/15, 15/17, 11/12; 95%
needed), so every unsure contact was listed. The two decided contacts where the learned look disagreed were checked
frame by frame (`eval/tools/contact_strip.py`): the tracking was right both times, so the exam rightly refused the
look and no name was changed silently.
