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

## Session 14 (2026-11-18): freezing found, the rest still not

Searched Zenodo's API (freezing, novel object, object exploration, Y-maze, three-chamber, water maze, Barnes,
place preference, behaviour benchmarks) and the data statements of the Phobos and BehaviorDEPOT papers.
- **Found and used: BehaviorDEPOT demo data** (Gabriel et al. 2022, eLife 11:e74314; github.com/DeNardoLab/BehaviorDEPOT,
  GPL-3.0 per its LICENSE and wiki "License" page). Six videos on a Google Drive folder linked from the
  repository's README (2.1 GB; demo1 fear conditioning 50 fps, demo2 platform avoidance with a head cable,
  demo3 plus maze 60 fps 8 min, demo4 open field 1 min, demo5 T-maze 7 min, demo6 novel object 10 min at 1080p),
  with DeepLabCut tracking CSVs; **a person's frame-by-frame freezing scoring for demo1 and demo2**
  (`hB_*_manual_annotations.mat`); demo7 holds four raters' scorings without a video. No person's scoring for
  the plus maze, open field, T-maze or novel object clips (only BehaviorDEPOT's own output). Used for freezing
  (`docs/notes/freezing-needs-frames-a-fixed-time-apart.md`).
- Phobos (Amorim et al. 2019): data "available on request" only.
- Zenodo 6575096 (CC0, 11.6 GB, Akiti et al., novel object exploration): DeepLabCut and MoSeq files, no
  person's scoring of exploration found in the listing.
- Zenodo 14782614 (MIT, DeepEthoProfile): home-cage clips annotated by hand per frame (8 home-cage
  behaviours), not a test Vole measures.
- Zenodo 6608693 (CC0): novel object visit counts as tables, no videos.
Still nothing for Y-maze, zero maze, water maze, Barnes, place preference or exploration with a person's
scoring and a video.

## Session 15 (2026-11-18): more labelled top-view mice for the general model

- **Downloaded: Zenodo 4556331** (CC BY 4.0, checked through Zenodo's API), "Trained DeepLabCut model for tracking
  mouse in open field arena with topdown view", the Chan lab (Northwestern; github.com/saviochan/Deeplabcut-OpenFieldArena).
  `labeled-data.zip` (331 MB, md5 matches the record) in `eval/data/chan_dlc/`; only the `CollectedData_Isaac.csv`
  files and pictures extracted (50 folders from 46 recordings, 1,627 frames, 1080x1080; nose, ears, centre, sides,
  tail base, tail end). Mice tethered for optogenetics. Several folders are clips of one trial: hold them out
  together (`eval/tools/pose_general.py`, `chan_recording`). The `.h5` files and the network were not opened.
- **Not usable:** SuperAnimal-TopViewMouse-5K (Zenodo 10618947): pools many labs (Sturman, SimBA, TriMouse, Kiehn
  lab, MausHaus...) but its licence is academic, non-commercial and non-transferable.
- Zenodo 8188683 and 11235915 (CC BY 4.0, Roche open field, ETH): videos with DeepLabCut output, no hand labels.
- MARS pose annotations (CaltechDATA 10.22002/D1.2011; 15,000 top and front frames of two mice, five annotators,
  5,000 with head-attached cables): **CC BY-NC 4.0**, so not for a shipped model; not downloaded. Could serve
  as an evaluation-only test of people's labels on a new set-up if needed.
