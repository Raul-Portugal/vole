Head and tail against DeepLabCut on every frame of Sturman et al.'s 20 open-field and 24 plus-maze videos
(`eval/tools/head_tail_sturman.py`; `docs/notes/head-and-tail-need-the-ends-to-stay-put.md`).

- `before_stored_tracks.json`: the tracks stored in session 19 (`eval/out/sturman_*_b1`), decision weights 4 / 2.
- `after_session21.json`: re-tracked on 2026-11-24 with the decision of session 21 (ends linked, weights 32 / 1,
  jumps cut): open field from `sturman_oft_ht2`, plus maze from `sturman_epm_ht` (tracked before the jump cut, which
  changed nothing on these videos offline).
