Summary: merging syllables into coarser "actions" after fitting loses both agreement with people and drug effects; fitting fewer syllables (what a sparsity prior would do) sharpens boundaries past keypoint-MoSeq's but halves agreement with people's named behaviours. The 20-state default stays; no HDP prior was built.

Session 26 (2026-11-30), asked by the owner: would keypoint-MoSeq's hierarchical Dirichlet process (HDP) prior, or
VAME's and B-SOiD's trees, merge over-fragmented syllables into cleaner actions? Bars M1 and M2 in docs/PARITY.md
section 12. Tools: `eval/tools/parity/syllable_tree.py` (trees), `syllables_sturman.py --states 10`,
`syllables_diazepam.py vole --states 10`, `syllable_boundaries.py`; results `eval/results/parity/syllable_tree_*.json`,
`vole_syllables_sturman_k10.json`, `syllables_diazepam.json` (`_k10`).

The premise was partly out of date: the "31 syllables" was the 50-state fit. The application's 20-state default
already puts its use in 16-19 syllables (keypoint-MoSeq: 13-16 above 0.5%).

**Trees cut into actions (M2), on the fitted 20-state syllables.** Two trees, built without labels: by which
syllables follow each other (VAME's communities) and by the syllables' mean posture and movement (keypoint-MoSeq's
dendrogram). On Sturman's open field, agreement with the raters falls at every cut (NMI 0.057 with all 16 syllables;
0.002-0.05 cut to 2-15 actions); it never rises towards the window patterns' 0.137. On diazepam the drug effect
weakens or vanishes when merged (p 0.0125 at 19 to 0.02-1.0 at 2-12 actions by transitions) and false alarms rise to
3-5 of 40 (about 2 expected). Yohimbine's effect survives merging down to 3-4 actions but gains nothing. Merging after
fitting throws away distinctions the data support (BIC merging in session 24 already found none to merge).

**Fewer syllables fitted (M1's question).** keypoint-MoSeq's own HDP is nearly flat (its gamma of 1,000 over 100
states); what concentrates its use is the fitting itself. A sparsity prior would act by fitting fewer states, so 10
states were fitted directly:

| On Sturman / diazepam | 20 states (default) | 10 states | keypoint-MoSeq |
|---|---|---|---|
| Syllables in use | 16 / 19 | 7 / 10 | 41-62 (13-16 above 0.5%) |
| Agreement with the raters (AMI) | **0.047** | 0.024 | 0.020-0.033 |
| Boundary peak (D-bar 3) | 0.24 | **0.29** | 0.26 |
| Fits agree (ARI) | 0.42-0.5 | 0.68-0.79 | 0.20-0.43 |
| Diazepam saline vs 3 mg/kg, overall p | 0.0085 | 0.007 | 0.0005-0.018 |
| False alarms of 40 | 0 | 1 | 0-1 |

Meaning: fewer states give cleaner, more repeatable boundaries and keep the drug effect, but each syllable then mixes
behaviours people tell apart, so agreement with people halves. It is a trade, set by the number of states, not a
gain a prior would bring for free. The 20-state default stays (it meets D-bars 1, 2 and 4 and nearly 3). Not built: an
HDP prior, a tree view, a coarser-syllables option. If a user wants coarser movement units, the window patterns
(seconds-long, NMI 0.137 against the raters) already are that.
