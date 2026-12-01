Learned identity (idtracker.ai's contrastive method) separates animals that differ, but on identical animals it still makes confident groups that mean nothing, because training never links one stretch to the next across a contact; it may only decide contacts after an exam it was not trained on. On UDMT's three black mice, once faint shadows stopped making false contacts, it passed both exams: 8 of 117 contacts listed, every judged verdict right; on five mice it learned nothing usable and stayed out. After the exam, deciding over chains of stretches joined by certain contacts (session 27) brought UDMT to 0 of 117 listed on the GPU.

Session 17 (2026-11-19/20). Code: `src/vole/identity/` (crops, fragments, learn), wired into
`src/vole/tracking/classical/multi.py` (`_gather`, `_learn_identity`, `_decide`). Evidence:
`eval/tools/identity_check.py` (drawn), `eval/tools/udmt_real.py` (real, against a person).

**Method** (Torrents, Costa & de Polavieja 2025, bioRxiv 10.1101/2025.05.30.657023, CC BY 4.0; read from the
paper, idtracker.ai's code is GPL and was not looked at): pictures of each animal alone (15 a second, 40 x 40,
turned nose right by the whole-track head decision, everything outside its own outline blanked, grey levels
relative to the floor around it); fragments = a track's pictures between its contacts; a small network
(three convolutions, 8 numbers out) trained with the contrastive loss (same fragment within distance 1,
fragments seen at the same moment beyond 10), hard pairs drawn more often; k-means into n groups started from
a moment when all animals were apart; each fragment takes the group most of its pictures vote for (P2 of the
2019 paper), surest first, never one a coexisting fragment holds. A contact is decided by the groups of the
fragments entering and leaving it when all are at least 0.99 sure.

**The trap.** With two animals every contact involves both, so the "seen at the same moment" pairs form
separate pairs of fragments with nothing tying one pair to the next. The network can push each moment's two
animals apart in a direction that changes from moment to moment; the pictures still fall into two clean groups
(silhouette 0.55-0.62 on identical drawn mice) and the verdicts are coin tosses called certain. Without a
check, identical drawn pairs had 8 and 13 contacts decided wrongly and not listed.

**The exam.** Contacts the frame-to-frame match was certain of (online margin >= 0.85 and the backward pass
agrees; none of those was wrong on the drawn videos) are never used in training. The look must agree with them:
- *near*: on the fragments either side of each, at least 8 and 95% agreeing. Neighbours share place, posture and
  light, so a look that learned those passes too; passing it alone gives mode **confirm**;
- *far* (`chain_exam`): fragments joined by chains of certain contacts and starting at least 20 s after the
  chain's first, 95% agreeing and under 1% likely by chance (p = 1/n per comparison). Passing both gives mode
  **full**.
In **confirm** the look may only leave a contact off the list when it says the names were kept, the backward pass
does not disagree, and the contact is between two animals: a wrong name then needs the tracking and the look to be
wrong together. In a heap of three or more the stretches either side are the most alike (on UDMT the one confirmed
contact that kept wrong names was a three-mouse heap of 1.9 s with online margin 0). In **full** it may also
exchange names. Either way a contact is decided only when every fragment entering and leaving it is 0.99 sure
*and* its own group's choice by a distance margin of 4 (`IDENTITY_MARGIN`: the median over its pictures of the
distance to the second-nearest group centre minus the distance to its own, in typical picture-to-centre
distances; fragments the assignment forced onto a group have a negative margin and were the usual wrong ones).
Identical drawn mice: never pass the near exam, look not used, nothing decided wrongly.

**Drawn mice that differ** (`synth.identity_scenarios`: lengths within +-0.4 cm, two faint marks of +-12 grey
levels each; a stand-in for real differences, not evidence about real mice). Pairs pass both exams: every verdict
right, 0 contacts listed. With confirm mode (test set, deep network on the GPU): climbing pair 7 of 30 listed
(16 before), trio 13 of 43 (17), four 17 of 33 (26); no name change unlisted; social tune's marked pair 2 of 28.
The same videos without marks: look not used (silhouette 0.34-0.63, near exam failed), listed as before.

**Real: UDMT three black mice** (Zenodo 14580256 video, 20355567 annotations, CC BY 4.0; 7 min, 67 fps, a person's
box and identity every 300 frames). 288-301 fragments in 7 minutes (130 contacts): no chain of certain contacts
spans 20 s, so the far exam has nothing to compare and the look can never reach full mode here. What it learned,
judged on the person's frames: light network 95.1%, deep network 97.8-98.4% of frames on the right group;
fragments with a margin of 4 or more 98.9%. Confirm mode, deep network, pairs only: **66 of 130 contacts listed
(was 91), 54 decided by the look (the 7 the person's frames can judge all right), no name change unlisted.**
Forced onto the processor (`VOLE_DEVICE=cpu`, light network, 3200 batches in its 900 s limit): 69 of 130 listed,
52 decided by the look, none unlisted (`eval/results/udmt/mice_3_auto_cpu.json`).
Before the exam existed it decided 78 contacts and made names worse (54.5% right against 58.7%).
**After the faint-region rule** (`several-animals-names-and-contacts.md`: shadows on the wall had made false
contacts and cut stretches short): 117 contacts; the far exam now has chains to compare and the look passes
both exams (mode full, deep network, 377 s): **8 of 117 contacts listed (7%), 97 decided by the look (all 11 the
person's frames can judge right), no name change unlisted, the look puts 100% of the person's frames on the right
group.** Processor only on this tracker (session 18; light network, stopped at its 15-minute limit): both
exams passed, 19 of 117 listed (16%), 80 decided by the look (10 of 10 judged right), none unlisted.
**Five mice** (UDMT mice_5, same rig, 8 min; held out from the identity rules): silhouette 0.30-0.35, the look
puts only 48-54% of the person's frames on the right group, not used; listed as without it (101 of 177, none
unlisted). Five look-alike mice are beyond what it learns here.
**Caveat:** the margin of 4 and the pairs-only rule were set looking at this same video; no second real video
of 2-4 look-alike mice with a person's names was found within scope (UDMT's rat-and-mice video mixes sizes, its
others have 5+ mice). Treat 51% as measured on the tuning video.

**Speed.** On the RTX 4060 laptop GPU 30-130 s per 2-3 minute video when the animals differ, up to 4 min when
they do not (the training runs to its limit). On the processor the first network took 1.6 s per batch (400-4000
batches), so it was replaced by a lighter one (16-32-64 channels, 0.13 M weights, about 0.4-0.6 s per batch).
The `train` extra now installs PyTorch built for CUDA 12.6 on Windows and Linux (`pyproject.toml`); it runs on
the processor where there is no NVIDIA GPU. `VOLE_DEVICE=cpu` forces the processor (to time a laptop).
The deep network (used whenever there is a GPU) took 474 s on UDMT (3800 batches) with the GPU to itself; three
runs sharing the GPU made training stop at its 900 s limit after 300 batches, the groups were unclear (silhouette
0.43) and the look was not used: slow fails safe, but costs the reduction.

**Deciding over chains after the exam (session 27, `pool_chains`).** Once the look has passed its exam (taken fragment
by fragment, as before: the certain contacts are its material), fragments joined by those certain contacts form
chains; each chain's pictures vote together (P2 over the pooled votes), chains take groups surest first, never one a
coexisting chain holds, and every fragment takes its chain's group, certainty and distance margin. Short fragments
between contacts, which alone fall below 0.99 sure or margin 4, borrow the evidence of the long ones they are joined
to. A chain is left unpooled when two of its fragments coexist or a fragment sure on its own votes otherwise.
UDMT three mice: GPU 0 of 117 contacts listed (was 8), names right on all 94 of the person's frames; processor alone
6 listed against 12 from the same training without pooling (recorded as `pooled.listed_without_pooling`); every
judged decision right; drawn slightly different mice 0, 7, 11, 17 (was 0, 7, 13, 17); identical drawn mice: the look
stays out. Contacts a user settles on Review would be links too (answers carrying over); not wired, since the look now
decides nearly every contact on the real video.
