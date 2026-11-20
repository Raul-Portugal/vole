# Identity for several look-alike animals: methods and data (survey, session 17, 2026-11-19)

Done by a research subagent reading the papers and records; checked where used.

## Methods
- **idtracker.ai, 2025 contrastive version** (Torrents, Costa & de Polavieja, bioRxiv 10.1101/2025.05.30.657023,
  CC BY 4.0; code GPL-3, not read). Fragments between crossings; positive pairs from one fragment, negative pairs
  from fragments that coexist; ResNet18 to 8 numbers, contrastive loss with margins 1 and 10; 400+400 pairs per
  batch, loss-aware drawing of fragment pairs; stop on k-means silhouette >= 0.91; per-picture probability from
  distance^-7; fragments assigned surest first, never an identity held by a coexisting fragment. Reported on mice
  (2-4, 10 min, GPU): median 99.4-100% of images right outside crossings; 3-4 min per video on an RTX 4090; a GPU
  "highly recommended", CPU time not given. Warning when fragment connectivity is below 0.5.
- **TRex** (Walter & Couzin 2021, eLife; AGPL): a CNN trained on "global segments" (all animals tracked at once),
  80x80 crops, posture-normalised; two 4-mouse videos 99.6% and 99.8%; notes that mice on top of each other cannot
  be separated by image processing.
- Vole's version: `src/vole/identity/` and `docs/notes/learned-identity-needs-an-exam.md` (smaller network, an exam
  before any decision).

## Data with identities (2-4 mice)
1. **UDMT** (Zenodo 14580256 videos, 20355567 annotations; CC BY 4.0, verified): mice_3 (7 min, used), mice_5 (two
   videos), mice_7, mice_10, white mice; a box and identity every 300 frames. Used: `eval/tools/udmt_real.py`.
2. idtracker.ai's benchmark (mice_2_1..4, mice_4_1..2, full human-validated trajectories): Google Drive, no licence
   stated; ask the authors before use.
3. Zenodo 4261722 "Dataset of multiobject tracker for mice" (CC BY 4.0, 14.7 GB): checked (session 17): four
   cameras per group and the authors' own tracking output, no person's names. Not usable as a check.
5. **DAMM tracking sets** (Kaul et al. 2024, Sci Rep; Hugging Face `gauravkaul/DAMM_mouse_detection`,
   `tracking_datasets.zip`, 246 MB, CC BY 4.0, verified): five clips with a person's outline and identity on every
   frame: home cage (2 mice, 49 s), operant chamber (black and white, 14.5 s), CalMS21 resident-intruder (black and
   white, 65 s), infrared cage (2 mice, 308 x 174, 37 s), three white mice (5.8 s annotated). Downloaded to
   `eval/data/damm/`; too short and mostly not look-alike to test learned identity; a possible check of the
   tracker on other labs (arena and coat colour per clip still to set).
6. Not open (session 17 search): IIT PAVIS mice dataset (2-4 mice, identity segmentation; password on request,
   research use only); Multi-Mice PartsTrack (IEEE DataPort, CC BY 4.0 but no files uploaded); 3DDD social mouse
   tracker (Zenodo 5790820, depth cameras); MouseSIS (event camera, licence not found); idtracker.ai 2026 data
   (Google Drive; the eLife data statement names no licence).
7. **UDMT mice_5** (same record as 1, `mice_5_652x636_66Hz_8min4s.mp4`, 197 MB; annotations `5-bbnc-mice-gt-7min`,
   107 frames): same rig as mice_3, five look-alike black mice, 8 min; nothing was set on it: the held-out check
   (beyond the four animals Vole follows; the evaluation tool raises the limit for it).
4. Not usable for counting swaps: SLEAP mice_of / mice_hc (no identity data), DeepLabCut tri-mouse (no identity
   ground truth), CalMS21 / MABe22 (non-commercial or unstated licences, 1-minute clips), PAIR-R24M (unverified),
   Aeon raw data (terabytes, no licence), JAX home cage 2025 (no data licence).
