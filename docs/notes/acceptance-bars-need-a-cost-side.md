Summary: Any accuracy bar about flagging must cap how much gets flagged, and any bar must name the data that can measure it.

**What happened.** The first draft of the design set "zero unflagged identity swaps" and "≥ 90% of large errors fall in doubtful frames". The independent reviewer pointed out both are met by flagging everything. It also found a bar ("intraclass correlation ≥ 0.90 against human scoring") for which no public data existed, and a pose bar tested on the same dataset used for training (2026-11-12).

**How to apply.**
- Pair every "catches X% of problems" bar with a cap on the share flagged (currently ≤ 5% of frames on standard conditions) or a reported review burden.
- Before writing a bar, name the dataset that measures it. If none exists, say what is needed and from whom.
- Test a "general" model on a setup excluded from its training.
- Synthetic data written by the tracker's author shows intent and regressions, not real-world accuracy. Keep the two reported separately.
