Learned identity (idtracker.ai's contrastive method) separates animals that differ, but on identical animals it still makes confident groups that mean nothing, because training never links one stretch to the next across a contact; it may only decide contacts after an exam it was not trained on, and on the first real video of look-alike black mice it has not passed one.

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
- on the fragments either side of each (recorded, not deciding: neighbours share place, posture and light, so
  a look that learned those passes too; on the real video it gave 40-41 of 41-45);
- deciding: fragments joined by chains of certain contacts and starting at least 20 s after the chain's first
  (`chain_exam`): at least 8 such comparisons and 95% agreeing.
Identical drawn mice: 5/12, 8/12, 17/27 agreeing with neighbours, look not used, nothing decided wrongly.

**Drawn mice that differ** (`synth.identity_scenarios`: lengths within +-0.4 cm, two faint marks of +-12 grey
levels each; a stand-in for real differences, not evidence about real mice): tune set, first network, every
verdict right (21/21, 26/26, 38/38, 32/32), contacts listed 0, 0, 0 and 4 of 21-38 (the same videos without
marks list 9-58%). See STATUS for the test set and the lighter network.

**Real: UDMT three black mice** (Zenodo 14580256 video, 20355567 annotations, CC BY 4.0; 7 min, 67 fps, a person's
box and identity every 300 frames). The look never passed: 288-301 fragments in 7 minutes (130 contacts) and no
chain of certain contacts long enough for one comparison 20 s apart; 64 x 64 pictures did not change that.
Before the exam existed it decided 78 contacts and made names worse (54.5% right against 58.7% without it).
What the look needs on real mice is longer stretches apart (fewer contacts, or contacts resolved first), or a
check that does not rest on certain contacts; not tried.

**Speed.** On the RTX 4060 laptop GPU 30-130 s per 2-3 minute video when the animals differ, up to 4 min when
they do not (the training runs to its limit). On the processor the first network took 1.6 s per batch (400-4000
batches), so it was replaced by a lighter one (16-32-64 channels, 0.13 M weights, about 0.4-0.6 s per batch).
The `train` extra now installs PyTorch built for CUDA 12.6 on Windows and Linux (`pyproject.toml`); it runs on
the processor where there is no NVIDIA GPU. `VOLE_DEVICE=cpu` forces the processor (to time a laptop).
