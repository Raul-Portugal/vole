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
3. Zenodo 4261722 "Dataset of multiobject tracker for mice" (CC BY 4.0, 14.7 GB): contents unverified.
4. Not usable for counting swaps: SLEAP mice_of / mice_hc (no identity data), DeepLabCut tri-mouse (no identity
   ground truth), CalMS21 / MABe22 (non-commercial or unstated licences, 1-minute clips), PAIR-R24M (unverified),
   Aeon raw data (terabytes, no licence), JAX home cage 2025 (no data licence).
