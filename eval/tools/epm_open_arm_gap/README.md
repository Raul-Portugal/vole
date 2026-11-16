Gap 18 (Vole fewer open-arm entries and less open-arm time than DeepLabCut on Sturman's 24 plus-maze
videos). Run from the repository root after `eval/tools/sturman_dlc.py --test epm` has left track files in
`eval/out/sturman_epm/`: `uv run python -W ignore eval/tools/epm_open_arm_gap/N_*.py`.
Findings: `docs/notes/open-arm-gap-is-where-the-centre-sits.md`; output in
`eval/results/sturman_dlc/open_arm_gap.txt`.
