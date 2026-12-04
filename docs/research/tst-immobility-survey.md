# Tail suspension: how immobility is scored elsewhere, and what public data exists

Session 33 (2026-12-04). Web search by two research agents, then the key data claims checked by
listing files (GitHub API, Zenodo API, zip directories read by range requests). [V] read in a source,
[C] checked this session by listing or opening the file, [I] inferred, [NF] not found.

## Scoring convention

- Immobility: hanging passively and motionless (Steru et al. 1985; Can et al. 2012, JoVE 59:e3769,
  https://pmc.ncbi.nlm.nih.gov/articles/PMC3353516/). 6 minutes; some labs score the last 4. [V]
- Tail climbing prevented with a small tube over the tail (Can 2012; DBscorer; iMOSS), or climbers
  left out. [V]
- No published inter-rater kappa or ICC for tail suspension found, and no formal definition of
  passive swinging beyond "passive swinging or trunk rotation" counting as immobile (iMOSS intro). [NF]

## Tools

- **Strain gauge** (Steru 1987 ITEMATIC; Med Associates; BIOSEB): force below a threshold; one study
  gain 4, threshold 3, 200 ms minimum
  (https://www.researchgate.net/publication/20262300). A vertical gauge senses a steady sideways
  swing little. [V; the swing point I]
- **EthoVision mobility state**: % of body pixels changed between samples; immobile / mobile / highly
  mobile thresholds (examples 2% and 10%); "the higher the sample rate, the lower the thresholds must
  be"; averaging interval default 1 sample
  (https://noldus.com/shared/resources/book/noldus-product-documentation/chapter/ethovision-xt/page/ethovision-xt-19-mobility-state). [V]
- **DBscorer** (Nandi et al. 2021 eNeuro, https://pmc.ncbi.nlm.nih.gov/articles/PMC8570685,
  https://github.com/swanandlab/DBscorer GPL-3.0): change in binarised silhouette area, % of the
  previous area, averaged per second; videos converted to 15 fps; threshold by ROC on 60% of videos
  (TST 0.78%, FST 2.59%), 3 s around state changes left out of calibration. TST, 20 videos against
  manual: % immobility bias +5.4 points, limits -7.4 to +18.2, r² 0.87; latency r² 0.83; longest bout
  r² 0.52. [V]
- **ConductVision** (commercial): power spectrum to separate struggle from sway, "swing episodes",
  immobility under 5% pixel change; no validation published. [V vendor page]
- **DSAAN** (Meng et al. 2024, J Neurosci Methods, doi 10.1016/j.jneumeth.2024.110212):
  threshold-free network, accuracy 92.5% TST, 88.7% FST. Data not found. [V abstract]
- **Labuschagne et al. 2020** (https://pmc.ncbi.nlm.nih.gov/articles/PMC7608249/): forced swim only;
  DeepLabCut points, acceleration features, small network, leave-one-video-out: r 0.97 against
  rater 1, EthoVision 0.95. [V]
- **iMOSS** (Frontiers Behav Neurosci 2026, https://pmc.ncbi.nlm.nih.gov/articles/PMC13194518/):
  load cell per mouse at 80 Hz, thresholds 0.4-1.2 g, random-forest best 0.792 g, MAE 3.37 s, slope
  0.996, R² 0.997 against manual totals; compared better than DBscorer and EthoVision on MAE. [V]
- Not found: ANY-maze, Clever Sys TailSuspScan, Panlab SMART documentation; SimBA, B-SOiD or JAABA
  on tail suspension; any peer-reviewed video method separating passive swing from struggle. [NF]

## Public data

- **iMOSS release V1.0.0** (https://github.com/addy9908/iMOSS/releases, MIT): [C]
  `ZY_TST1..4_*.avi` (330-370 MB each, 4 mice per video, M01-M16), `ZY_TST2_*_M05..M08.xlsx`
  (sheet "Immobility": frame numbers where immobility switches 0/1; sheet "Summary": per frame,
  time, immobility, cumulative; M05 180.8 s), `ZY_TST2_*_rois.csv` (compartment boxes),
  `Raw_Behavior_data.zip` (12 MB: per-mouse load cell at 80 Hz and camera frame timestamps for all
  four sessions). The repository's `immobility_threshold_data.xlsx` holds "Manual_Time" for all 16
  mice (0 to 193 s). Paper: 16 male C57BL/6J, 8 saline / 8 imipramine 15 mg/kg (M05-M06 saline,
  M07-M08 imipramine; other mice's groups not stated in the text), side view at eye level, 30 fps,
  tail tube, whole 6 minutes scored; observers A, B, C all scored M05-M08 (only one set of files seen).
- **Zenodo 2701965** (CC BY 4.0): TST.zip 3.0 GB, 18 MPEG files `normal`, `model`, `honkiol` x6;
  no scoring, no description. [C]
- **TST Score Helper** (Triplett et al., eNeuro 2026, ENEURO.0318-25.2026, CC BY 4.0;
  https://github.com/BuckleyLabEmory/TSTScoreHelper): repository has code only [C]. Extended Data 7-10 are
  two people's scoring of the two example trials (Movies 1 and 2), one CSV each: rows of `Mobility_state`
  (1 mobile, 0 immobile) ending at `Mark_frames`, 25 fps, 360 s [C, in `eval/data/tstscorehelper/`]. Between
  the two people: Movie 1 immobile 171.0 / 182.4 s, 91.9% of seconds agree, kappa 0.84; Movie 2 29.3 / 34.6 s,
  93.9%, kappa 0.63 [C]. The movies are streamed (Brightcove) with no download link on the article page [C];
  not fetched. The paper's rule: "Immobility includes hanging without moving, paddling with only two feet,
  and pendulum swinging from momentum" [V]. Two scorers on 109 trials: R² 0.80 on total immobility, bias
  4.4 s, limits of agreement -30.4 to +39.2 s [V]: the only published person-against-person figure found.
- **DBscorer** repository: one unscored `TST Sample Video.mp4` (18 MB). [C]
- Zenodo 24453223: immobility time series beside calcium imaging, no video. [V agent]
- Sturman et al. 2020: open field, plus maze, forced swim; no tail suspension. [I, from earlier sessions]
