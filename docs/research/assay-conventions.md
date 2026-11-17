# Assay metric conventions (research record, 2026-11-12)

Purpose: the specification source for assay measures (milestone 4) and zone rules.
Tags: **[S]** read from the cited source during research; **[M]** from memory, unverified — verify before implementing.
Source keys are listed at the end.

## Per-assay reference

### Elevated plus maze / zero maze
- Measures: open-arm time, closed-arm time, open and closed entries, total entries; 5 min test [S: WF].
- %open time = open / (open + closed) × 100; %open entries = open entries / (open + closed entries) × 100. Walf & Frye give this only as a "ratio to total arm entries/time", no explicit formula [S: WF].
- Disagreements: denominator (open + closed vs whole session incl. centre) [M]; entry criterion (all four paws [S: WF], centre point, 80% of body [S: AM-EPM]); whether centre is its own zone; head dips; stretch-attend.
- Zero maze has no centre, so % open uses total time [M].
- EthoVision: centre point, exit threshold 0 cm [S: EV-zone]. ANY-maze: user-chosen; 80% of body is its "four paws" example, not a stated default [S: AM-EPM].
- Citations: Walf & Frye 2007 Nat Protoc doi:10.1038/nprot.2007.44; Pellow et al. 1985 J Neurosci Methods [M]; Shepherd et al. 1994 Psychopharmacology (zero maze) [M].
- Needs: centre point at minimum; outline for four-paw proxy; nose/head for dips.

### Open field
- Measures: total distance, centre time (s, %), centre entries, latency to centre, thigmotaxis = time (or distance) in wall zone / total, rearing [M].
- Disagreement: centre size — central 50% of area (TSE; 1012.5 cm² in Sturman [S: St]), 25%, or a fixed wall band [M]. DLCAnalyzer: arena polygon scaled 0.5 for centre, outside 0.8 for periphery, 0.4 for corners (linear vs area factor not confirmed) [S: DLCA]. Supported vs unsupported rears differ greatly between systems [S: St].
- Citations: Seibenhener & Wooten 2015 JoVE doi:10.3791/52434 [M]; Sturman 2020 [S: St].
- Needs: centre point; rearing needs side view, beams, or a pose classifier.

### Y-maze spontaneous alternation
- Alternation % = alternations / (total arm entries − 2) × 100; an alternation = three consecutive entries into three different arms, over overlapping triplets [S: AM-Y]. SimBA generalises the denominator to entries − (arms − 1) [S: SimBA-alt].
- Disagreements:
  - Prieur & Jadavji 2019 write alternations / "number of arms entered" × 100, without −2 [S: PJ].
  - Entry criterion: hind paws fully in arm [S: PJ]; whole body minus tail; 85% of body [S: AM-Y]; 80% of pose polygon [S: SimBA-alt]; four paws [M].
  - Same-arm re-entries: SimBA counts them as entries and reports "same arm return" separately from "alternate arm return" [S: SimBA-alt]; some labs do not count AA as an entry [M].
  - Minimum entries for inclusion: none stated in sources read; 8–12 is [M].
  - 5 vs 8 min (8 min in [S: PJ]).
- ANY-maze sequences fall back to centre point unless a zone is selected [S: AM-Y]; SimBA `animal_area` default 80, allowed 51–100 [S: SimBA-alt].
- Citations: Prieur & Jadavji 2019 Bio-protocol doi:10.21769/BioProtoc.3162; Miedel et al. 2017 JoVE doi:10.3791/55523 (formula not seen).
- Forced / novel-arm variant [M, all unverified]: % time in novel arm = novel / (novel + other) or novel / all three; % novel entries; first-choice arm.

### T-maze [M; checked 2026-11-17 against d'Isa et al. 2021, see below]
- [S: d'Isa 2021, Sci Rep 11:21177, PMC8551159] Arms 35 x 7 cm, guillotine doors; one sample run (T0) and six choice runs; a choice when all four paws and the whole tail are in a goal arm; confinement 30 s; limits 60 s (sample) and 180 s (choice); an alternation is choosing the arm not chosen on the previous trial; chance 50%, wild-type ~70-75%; a run over the limit invalidates the session. Implemented in `vole.measures.t_maze_alternation` and `vole.measures.trials` (session 11).
- Spontaneous: % alternation = alternating trials / total trials × 100 over paired sample–choice runs; whole animal incl. tail tip in arm. Rewarded: % correct. Deacon & Rawlins 2006 Nat Protoc doi:10.1038/nprot.2006.2. Trial-based; video only detects the arm chosen.

### Barnes maze [M unless tagged]
- [S: Pitts 2018, Bio-protocol e2744, PMC5891830, read in full] 122 cm table, 40 holes 5 cm; acquisition 3 min, probe 1 min; primary latency = to locate the tunnel, total latency = to enter it; primary/total errors = wrong holes checked before locating/entering; path length before locating; primary hole distance 0-20; strategy spatial (primary errors and hole distance both <= 3), serial, random. The tracker used a circle drawn around the target hole. Implemented (path measures only) in `vole.measures.barnes_maze` (session 11).
- Primary latency and primary errors (to first contact with target hole), total latency and errors (to entry), path length, hole deviation, strategy (direct / serial / random).
- BUNS strategy classifier: Illouz et al. 2016 Bioinformatics doi:10.1093/bioinformatics/btw376 (category list not verified).
- Needs nose point for hole pokes; centre for path.

### Morris water maze
- Acquisition: escape latency, path length, swim speed = path / latency, cumulative distance to platform. Trial cap 60 s mice, 120 s rats [S: VW].
- Probe: % time or distance in target quadrant, platform crossings, mean distance to former platform, annulus time, latency to first crossing; 30 s recommended, 60 s optional [S: VW].
- Gallagher: position at 10 Hz, 1-s mean distances to platform summed = cumulative search error; probe proximity = mean distance (cm) to platform centre [S: Maei]. Start-location correction: not verified.
- Maei 2009: quadrant = 25% of pool centred on platform; zones of 20/15/10 cm radius; crossing uses 5 cm radius; proximity most sensitive [S: Maei].
- Disagreements: thigmotaxis band width (Pathfinder default 15 cm plus half-width inner band [S: PF]); crossing radius; probe length; strategy scheme.
- Pathfinder cascade as coded (first match wins) [S: PF]: direct (IPE ≤ 125 and mean heading error ≤ 40°) → focal → directed (≥ 70% of samples in a 40° corridor, IPE ≤ 1500) → indirect (IPE < 300, heading < 70°) → semi-focal (off by default) → chaining (25 cm annulus) → scanning (5–20% coverage) → thigmotaxis (≥ 65% of samples in full band and ≥ 35% in inner band) → random (≥ 10% coverage) → unclassified.
- IPE = (Σ actual distance-to-goal − Σ distance-to-goal along a straight path at mean speed) × sample interval, floored at 0 [S: PF]. Paper lists random before thigmotaxis; code has the reverse [S: PF, PFp]. Pathfinder is GPL-3: reimplement from the paper, do not copy.
- Citations: Vorhees & Williams 2006 Nat Protoc doi:10.1038/nprot.2006.116; Maei et al. 2009 doi:10.3389/neuro.07.004.2009; Gallagher et al. 1993 doi:10.1037/0735-7044.107.4.618; Cooke et al. 2020 doi:10.12688/f1000research.20352.2.
- Needs: centre point only.

### Novel object recognition / object location
- a = familiar, b = novel exploration time. d1 = b − a; discrimination index d2 = (b − a) / (a + b), range −1..+1; recognition index d3 = b / (a + b) × 100 [S: Lue]. Object location: same with moved vs unmoved [M].
- Exploration = nose directed at object within ~2–3 cm, sniffing; sitting on the object not counted [S: Lue]. Minimum 20 s total exploration, score until reached, exclude if not reached by 10 min [S: Lue].
- Disagreements: 2 vs 3 cm; DI vs RI; fixed time vs fixed exploration.
- BehaviorDEPOT rule [S: BD]: nose within 2 cm of object perimeter AND head→nose line intersects object AND nose not more than 2 cm inside object AND neither between-ears nor tail-base inside object (climbing); 0.25 s minimum bout.
- Citations: Lueptow 2017 JoVE doi:10.3791/55718; Leger et al. 2013 Nat Protoc doi:10.1038/nprot.2013.155.
- Needs: nose + head (or ears) + tail-base. Centre point alone is inadequate.

### Three-chamber social
- Time and entries per chamber; contact/sniff time at each cup; 5 min habituation, 10 min sociability, 10 min social novelty [S: KB]. Primary papers compare raw times within group, not an index.
- Indices (vendor pages only; primary source not verified): sociability = (stranger − empty) / (stranger + empty); social novelty = (novel − familiar) / (novel + familiar).
- Contact zone 3–5 cm around the cup; chamber entry = head plus four paws [S: KB].
- Citations: Kaidanovich-Beilin et al. 2011 JoVE doi:10.3791/2473; Moy et al. 2004 Genes Brain Behav [M].
- Needs: centre for chambers; nose for sniff zone.

### Light/dark box [M unless tagged]
- Time in light, latency to first dark entry, transitions. Entry criterion and whether the dark side is tracked vary. ezTrack ROI time vs manual R² = 0.97 [S: ezP]. Bourin & Hascoët 2003 Eur J Pharmacol. Dark side is often a hidden zone.

### Tail suspension / forced swim
- Measures: immobility time, latency to first immobility, longest bout [S: DB].
- TST: 6 min, all scored; small forepaw-only movements and pendulum swing not counted as mobility [S: CanT].
- Mouse FST: 6 min, last 4 scored; immobility = 240 s − mobility time (Can 2012 JoVE 3638).
- Rat FST: swimming / climbing / immobility by 5-s time sampling (Detke 1995; Slattery & Cryan 2012 Nat Protoc) [M].
- Automated detection:
  - EthoVision Mobility = % change in body area between samples; Immobile and Highly-mobile thresholds (doc examples 2% and 10%); **thresholds must be lowered as sample rate rises** [S: EV-mob]. Numeric defaults not verified.
  - DBscorer: per-second mean % area change of the binarised animal; thresholds 2.5861% (FST), 0.7808% (TST); 3 s removed around transitions; no minimum bout; whole 5 min [S: DB]. GPL-3.
  - DLCAnalyzer: mean absolute acceleration of body points, smoothed, below cutoff [S: DLCA].
- Citations: Can et al. 2012 JoVE doi:10.3791/3769 (TST), doi:10.3791/3638 (FST); Nandi et al. 2021 eNeuro doi:10.1523/ENEURO.0305-21.2021.
- Needs: outline / area change; centre point insufficient.

### Fear-conditioning freezing
- VideoFreeze: motion index < 18 for ≥ 30 frames (1 s at 30 fps) [S: Ana].
- ezTrack: Gaussian blur σ = 1; count pixels whose grey change exceeds 2 × the 99.99th percentile from an empty-chamber clip; freezing = count below user threshold for ≥ minimum duration (0.5 s in paper); whole qualifying bout marked [S: ez, ezP].
- BehaviorDEPOT (pose): velocity < 0.52 cm/s and head angular velocity < 12°/s, 32-frame window, minimum 0.9 s [S: BD].
- Citations: Anagnostaras et al. 2010 doi:10.3389/fnbeh.2010.00158; Pennington et al. 2019 Sci Rep doi:10.1038/s41598-019-56408-9.

### Others [M unless tagged]
- Marble burying: count of marbles ≥ 2/3 buried after 30 min (Deacon 2006 Nat Protoc). Endpoint photo count, not tracking.
- Hole-board: head-dip count and duration (File & Wardill 1975); nose point.
- Conditioned place preference: time in paired side post − pre, or paired − unpaired (Cunningham 2006 Nat Protoc). ezTrack ROI time R² = 0.99 [S: ezP]. Checked 2026-11-17 against protocol pages on the web (not the paper's full text): both scores are used; post − pre needs the pre-test video of the same animal; the paired side is either counterbalanced or the initially non-preferred side ("biased design"). Implemented in `vole.measures.place_preference` (session 11).
- Resident-intruder: attack latency, bouts; needs multi-animal pose and classifiers.
- Rotarod, nest building: not video.

## Zone-entry criteria
- **EthoVision "In zone"**: per-sample point-in-zone. Default point is centre; with three-point tracking, any point or all points. Zone exit threshold default 0 cm: once in, stays in until the point is more than the threshold beyond the border; manual's example 2 cm, shrinking the zone by half the threshold to compensate [S: EV-zone, EV-app].
- **ANY-maze**: centre point, head position, or % of the animal's area in the zone (80% EPM, 85% Y-maze examples) [S: AM-EPM, AM-Y]. "Minimum visit duration" added in v7.10. Its measures document warns that centre-point line crossings give spurious entries and recommends the % area method [S: AM-PDF]. Separate exit percentage: not verified.
- **SimBA ROI**: one body part, point-in-shape per frame; entries = contiguous in-zone runs; **no hysteresis, no minimum dwell** [S: SimBA-roi].
- **BehaviorDEPOT**: in-zone vector convolved over a 10-frame window, count threshold 6 [S: BD]. **DLCAnalyzer**: boolean smoothing over an integration period [S: DLCA].
- Our configurable set: body point(s); any vs all; % of body in zone; exit distance; minimum dwell.

## Movement metrics
- EthoVision: Lowess smoothing (second-order local fit, half-window default 10 samples); Minimal Distance Moved (2 mm in manual example); "Direct" and "Along the path" modes give different totals [S: EV-low, EV-app].
- EthoVision Movement: start/stop velocity thresholds with hysteresis (2.00 / 1.75 cm/s is [M]); a point missing for > 3 samples ends the state and those samples belong to no state [S: EV-mov, EV-zone].
- ANY-maze: adaptive smoothing scaled to animal size [S: AM-PDF].
- ezTrack: raw frame-to-frame distance, no jitter filter [S: ezP].
- DLCAnalyzer: likelihood < 0.95 → missing → interpolated; moving = speed above cutoff, boolean-smoothed [S: DLCA].
- BehaviorDEPOT: moving ≥ 1 cm/s for ≥ 0.1 s [S: BD].

## Manual vs automated agreement (published values)
- VideoFreeze: r = 0.971, slope 0.974, Bland–Altman bias 0.89% [S: Ana].
- ezTrack freezing R² = 0.94 per session, 0.88 for 30-s bins; ROI time R² 0.97–0.99 [S: ezP].
- DBscorer r² = 0.87 (TST), 0.90 (FST); bias 5.4 and 2.3 percentage points [S: DB].
- Sturman: inter-rater r ≈ 0.96 (floating); EthoVision vs raters r = 0.99; head dips r = 0.82 (EthoVision) vs 0.92 (DLC); rearing frame-wise accuracy 86 ± 3% [S: St].

## Reported problems from differing defaults
- Sturman 2020: same animals, TSE beam-grid distance differed significantly from EthoVision and DLC; EthoVision head dips differed from all human raters and missed a yohimbine effect (P = 0.064 vs 0.004 manual); supported-rear counts differed between every system pair [S: St].
- Noldus docs: mobility thresholds are sample-rate dependent [S: EV-mob].
- Y-maze denominators differ between published protocols [S: PJ vs AM-Y].

## Licences of the tools read
SimBA: "BSD 3-Clause (Modified for Academic and Research Use Only)" — not open source; do not reuse code. ezTrack, BehaviorDEPOT, DLCAnalyzer, Pathfinder, DBscorer: GPL-3 — reimplement from papers, do not copy.

## Source keys
- EV-zone / EV-app / EV-low / EV-mov / EV-mob: Noldus EthoVision XT 18–19 help pages ("In zone", application manual data analysis, Lowess smoothing, Movement, Mobility).
- AM-Y: any-maze.com/support/guides/automatically-scoring-spontaneous-alternations-in-the-y-maze-test/
- AM-EPM: any-maze.com/applications/elevated-plus-maze/
- AM-PDF: any-maze.com/wp-content/uploads/2023/01/a-detailed-description-of-the-any-maze-measures.pdf
- WF: PMC3623971. VW: PMC2895266. Maei: doi:10.3389/neuro.07.004.2009. Lue: PMC5614391. PJ: PMC7854095. KB: PMC3197404. CanT: PMC3353516. DB: PMC8570685. St: PMC7608249. Ana: doi:10.3389/fnbeh.2010.00158. ezP: PMC6934800. PFp: PMC6974928.
- SimBA-roi: `simba/roi_tools/roi_aggregate_statistics_analyzer.py`. SimBA-alt: `simba/data_processors/spontaneous_alternation_calculator.py`.
- ez: `ezTrack/FreezeAnalysis/FreezeAnalysis_Functions.py`. BD: `BehaviorDEPOT/code/classifiers/`. DLCA: `DLCAnalyzer/R/DLCAnalyzer_Functions_final.R`. PF: `Pathfinder/SearchStrategyAnalysis/Pathfinder.py`.
