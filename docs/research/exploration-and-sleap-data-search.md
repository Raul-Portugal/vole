# Search for scored exploration videos and a real SLEAP file (2026-11-18, session 13)

Done by a research subagent (web pages opened, nothing downloaded). Licences are as stated on each record page.

**Novel object, object location, hole-board with a person's scoring: nothing openly licensed found.**
- Zenodo 11453185 (CC BY 4.0): three-chamber test, a person's chamber and sniffing times beside ANY-maze,
  DeepLabCut and SimBA tables, **no videos** (334 kB). Cannot test Vole; could only compare tables.
- Zenodo 17268089 (CC BY 4.0): home-cage NOR code and CAD, no videos or scoring.
- Figshare 22820450 "serial novel object recognition videos": page refused automated access; a snippet said
  CC BY 4.0, videos without scoring. Unverified.
- EXPLORE (Sci Rep 2023, PMC10014875): scored by hand, no data deposit found.

**Real SLEAP files**
- `movement` sample data on UCL GIN (gin.swc.ucl.ac.uk/neuroinformatics/movement-sample-data): SLEAP
  `.analysis.h5` and `.predictions.slp` of a single mouse on an elevated plus maze (30 fps), three mice, and
  a two-mouse social test. No licence field in its metadata; repository licence not yet confirmed. Best lead.
- SLEAP's own example datasets (mice_of, mice_hc on storage.googleapis.com/sleap-data): no licence stated.
- Zenodo 17251990 (CC BY 4.0): pigs, a real `.slp` (906 MB) — wrong species, large.

**Freezing with a person's scoring: leads only** (Cambridge repository 1810/341676; Phobos, PMC6753174;
Harvard Dataverse doi:10.7910/DVN/Z4YJRJ, rat). Licences and contents not checked.

**Y-maze, zero maze, water maze, Barnes, T-maze with a person's scoring: nothing found.**

Other open sets without behaviour scoring: Zenodo 6448595 (CC BY 4.0, open field, DeepLabCut labels by hand,
2.7 GB); Zenodo 8186065 (CC BY 4.0, 411 open-field videos with DeepLabCut CSVs, 12.9 GB) — a possible source of
labelled frames from many set-ups for a general pose model; Zenodo 14782614 (MIT, home-cage annotations).

**Downloaded (session 13):** Zenodo 6448595, Labouesse M.A., Gershbaum S., Greenwald J., Kellendonk C. (2022),
"DeepLabCut network trained to track mouse body parts during open field locomotion (top-down view)", CC BY 4.0
(checked on the record through Zenodo's API). 2.7 GB zip in `eval/data/labouesse_dlc/` (not in git); only the
labelled frames and their `CollectedData_*.csv` were extracted (54 videos, 1,882 frames; nose, ears, body
centre, sides, tail base, tail end, arena corners; several recording conditions). The archive also holds
DeepLabCut network files and two pickles, which were not opened. Used to train a pose model on two labs'
labels (`eval/tools/pose_general.py`). Credit the authors when the model or results are shared.
