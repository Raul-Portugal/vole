# Home-cage monitoring of group-housed mice: tools, measures, data (checked 2026-12-05)

Summary: no open, video-only tool or openly licensed dataset covers four same-coloured mice with fur-mark identity
over weeks; every working long-term system found uses RFID, ear tags or depth hardware, and video sleep scoring is
validated only for single-housed mice.

Gathered by a research agent (web, primary pages where possible) for `docs/HOMECAGE.md`. Marks: **[V]** page or
API opened; **[S]** search-result summary only; **[U]** not verified. Re-check anything marked S or U before a
decision rests on it.

## 1. Tools

Open:
- **Live Mouse Tracker** (de Chaumont et al. 2019, Nat Biomed Eng, doi 10.1038/s41551-019-0396-1) [S]: depth camera
  plus RFID antennas under the floor; up to 4 mice; days to months (2026 preprint doi 10.64898/2026.11.20.768067)
  [S]; analysis code GPL-3.0, active (github.com/fdechaumont/lmt-analysis, pushed 2026-10-09) [V]. Events (from
  memory, the README shows them as an image) [U]: contact, oral-oral, oral-genital, side by side (same and opposite
  way), train of two, follow, approach, escape, break contact, groups of 2/3/4 made and broken; single-mouse move,
  stop, rear, huddle. Cannot take a plain infrared video. **The reference catalogue of four-mouse events.**
- **idtracker.ai** 6.0 (2025; Torrents, Costa & de Polavieja, bioRxiv 10.1101/2025.05.30.657023, later eLife
  107602) [V/S]: contrastive identity (Vole reimplements it from the paper), unmarked animals, GPL-3.0. No 24 h
  benchmark found [U].
- **TRex** (eLife 64000) [V]: background subtraction and visual identity, real time at 60 Hz for many animals;
  AGPL-3.0 with a paid licence for companies (github.com/mooch443/trex, active) [V]. Not usable as code in a BSD
  project; ideas only.
- **SLEAP** (BSD-3-Clause-Clear) [V], **DeepLabCut** (LGPL-3.0) [V]: pose; identity over hours weak. In a JAX-linked
  evaluation (arXiv 2507.07929) SuperAnimal + DLC on three mice gave IDF1 72 and 24.5 identity switches per minute
  [V].
- **DeepOF** (MIT; Nat Commun 2023, doi 10.1038/s41467-023-40040-3) [V]: analysis of DLC/SLEAP output, supervised
  social annotators and unsupervised embedding, tested on chronic social defeat; no tracking.
- **JABS** (MIT, Kumar lab; eLife 107259) [V/S]: one mouse in an arena; classifiers.
- **SBeA** (Nat Mach Intell 2024, doi 10.1038/s42256-023-00776-5; GPL-3.0) [S/V]: identity over 90% with several
  cameras, 3-D.
- **AlphaTracker** (Front Behav Neurosci 2023) [S]: detection, pose, identity; no licence, dormant since 2023 [V].
- **vmTracking** (Azechi & Takahashi, PLOS Biol 2025, doi 10.1371/journal.pbio.3003002) [S]: maDLC/SLEAP output reused
  as "virtual markers"; better than maDLC for 2-3 black mice on white; no licence [V]. A possible retraction note on a
  related JoVE page was seen in a search result, not confirmed [U].
- **Project Aeon** (SWC) [S/V]: `aeon_mecha` BSD-3, active [V]; mice identified by tattoo and RFID, tracked with SLEAP
  from overhead [S]; social datasets of about three weeks, terabytes, by Globus, no licence on the page [V].

Closed or commercial:
- **Smart Lids / MOT** (Delalić et al. 2025, Front Behav Neurosci, doi 10.3389/fnbeh.2025.1696654) [V]: the closest
  match in purpose: near-infrared fisheye in a standard home cage, 640 x 480 at 10 fps, 2-5 mice (C57BL/6J and
  BALB/c), continuous; identity from a custom ear tag read every 5-10 s, about 98% per mouse; 21 outputs (sleep,
  eating, drinking, rearing, climbing, aggression, social distance and others). Proprietary, cloud service.
- **JAX Envision** [S/V]: commercial, group-housed 24/7 video; the arXiv 2507.07929 preprint reports identity 95.3%
  and IDF1 88 on three mice per cage from barcoded ear tags; CC BY-NC-ND, no code.
- Camilleri 2023 (Edinburgh thesis) [V]: infrared video plus coarse RFID, HMMs of group behaviour; datasets IMADGE,
  TIDe, ABODe, licence and links not found [U].
- HomeCageScan, Noldus PhenoTyper, Tecniplast DVC, Actual Analytics HCA, IntelliCage: vendor pages not retrieved [U].
  DVC is described (Iannello 2019) as whole-cage activity from capacitive plates, not per animal [S].

Marked mice: no packaged tool supports bleach or dye marks; Sotelo et al. 2023 (Curr Biol 34:132) used fur dyes with
DeepLabCut for identity of triplets over 24 h [V].

## 2. Sleep from video

- Pack et al. 2007 (Physiol Genomics 28:232) [S]: still for at least 40 s = asleep; 92% agreement with EEG/EMG on 10 s
  epochs (88-94%), single-housed C57BL/6J males.
- Fisher et al. 2012, **J Biol Rhythms 27:48** (doi 10.1177/0748730411431550) [V] (not PLoS One, as the earlier
  conversation said): video tracking in the home cage, r > 0.94 with EEG/EMG, limits of agreement about -5.5 to +6 min
  per 24 h [S].
- Geuther et al. 2022, **Sleep 45(2):zsab260** [S]: wake, NREM and REM from breathing, movement and posture in 16
  single-housed mice against EEG/EMG; Zenodo 5180680, CC BY-NC-ND 4.0, features and a classifier container, no raw
  video [V].
- Group-housed: no video-only sleep scoring validated for huddled mice found. With EEG in groups: Karamihalev et al.
  2019 (Sci Rep, doi 10.1038/s41598-019-51375-7) [V]: sleep synchrony, dominance affects sleep; Sotelo et al. 2023 [V]:
  triplets, wireless EEG and video, fur dyes; huddling = within 5 cm for 1 s; siblings synchronise sleep and fragment
  NREM.

## 3. Home-cage signs of chronic stress

- Wells et al. 2017 (J Neurosci 37:7656) [V abstract]: chronic social defeat changes REM and slow-wave sleep and the
  circadian rhythm of temperature and locomotion, growing with repeated stress and partly lasting.
- Karamihalev et al. 2020 (eLife 58723) [V abstract]: rank from automated monitoring of groups predicted outcomes
  after chronic stress, with opposite effects in the two sexes.
- Circadian indices (interdaily stability, intradaily variability, relative amplitude) after stress: mixed, e.g. PLOS
  Biol 2020 (doi 10.1371/journal.pbio.3000709) lower intradaily variability, no stability difference [S]; single-housed
  mice in those studies.
- NoSeMaze (eLife 109354) [S]: RFID tube competition ranks groups of 10; chasing and dominance partly dissociate.
- Neurobiol Stress 2026 (doi 10.1016/j.ynstr.2026.100815, CC BY) [V abstract]: longer or harsher CUMS gives stronger
  phenotypes; isolation worsens deficits.
- Not found: a study combining unpredictable chronic stress, group housing and continuous video with circadian
  indices; automated nest building or feeding patterns under CUS from video. **The owner's study would be among the
  first of its kind**, which is an opportunity and a reason to validate each measure.

## 4. Data

- LMT Shank2 database, Zenodo 5828117, CC BY 4.0 [V]: 4 mice, LMT output (SQLite), no raw video.
- ADPT part 3, Zenodo 14218678, CC BY 4.0 [V]: socially housed mice in a home cage, 1.5 GB (labels and one camera
  zip); length, camera and identity truth not stated. Still the best lead to open.
- DeepEthoProfile, Zenodo 14782614, MIT [V]: 36 h of 5-minute home-cage clips with per-frame behaviour labels,
  single-housed [S]: useful for single-mouse home-cage behaviours (eating, drinking, grooming), not identity.
- Aeon single-mouse 2 h sample, Zenodo 13881884, CC BY 4.0, 20.9 GB [V]; Aeon social (three weeks, two mice) no
  licence stated [V].
- MABe22 mouse triplets (Caltech rdsa8-rde65, 36.5 GB) [V]: no licence named; 1-minute sequences [S]. Unknown licence.
- CRIM13 (Caltech 4emt5-b0t10, CC BY) [V/S]: resident-intruder pairs, not a home cage.
- Jhuang et al. 2010 home-cage set [S]: single mouse, academic non-commercial terms not seen [U].
- Already used by Vole: UDMT (three and five black mice, CC BY), DAMM (home-cage and infrared clips, CC BY).
- **TIDe** (Camilleri et al. 2023, Edinburgh DataShare doi 10.7488/ds/3848, **CC BY 4.0**, licence file read 2026-12-05) [V]: three group-housed mice per cage (MRC Harwell, Actual Analytics HCA rig), **side-view** infrared, 25 fps, 30-minute segments, several per cage (cage A: 16 segments), RFID antenna position of each mouse on a 3 x 6 floor grid every frame, boxes with names every 4 s on chosen 3-minute snippets (Single, Huddle, Tentative); segments whose mice huddle most of the time are marked as not usable for their evaluation. 23.9 GB zip, one segment 290-450 MB, fetched member by member (`eval/tools/remote_zip.py`). The only open set found with names and huddles in a home cage; side view, not top-down, and no marks. **Not used**: Vole is built for a camera above the floor, and the owner chose not to spend effort on side views (2026-12-05).
- **Project Aeon social 0.2-0.4** (Campagner et al. 2025, bioRxiv 10.1101/2025.07.31.664513; aeon.swc.ucl.ac.uk datasets page, read 2026-12-05) [V for what is listed, U for the rest]: two C57BL/6J males per experiment in a habitat over 2 m wide, overhead FLIR cameras 1440x1080 at 50 Hz under constant infrared, two weeks together; identity from tail tattoos (their SLEAP, about 0.96) and RFID reads at the nest, patches and gates (sparse events, 0.83 detection). Globus only (an account and its transfer tool), terabytes per experiment, hourly chunks; **no data licence stated** (the preprint is CC BY-NC-ND, which says nothing about the data). The only candidate for names across days, but two small mice in a large arena, not a cage of four. **Postponed**: licence first, and it would need the owner's Globus account.
- **ADPT Part 3** (Tang et al., eLife 13:RP95709, 2025; Zenodo 10.5281/zenodo.14218678, **CC BY 4.0**, read 2026-12-05) [V]: "homecage social mice", two unmarked C57BL/6 mice, 10 minutes, one of three cameras (911 MB) plus labelled frames (573 MB, back points every 30 frames in minute 1). Camera angle and lighting not stated anywhere read. **Postponed**: two mice, no heap, no names; worth fetching only if one frame shows it top-down.
- **DAMM** (already on the data disk, CC BY 4.0): `home_cage_social_72` (49 s) and `multi_ir_lighting` (37 s, infrared), top-down, a person's names on every frame: a short check of cage mode, not of names across files.
- Searched again 2026-12-05 for top-down group home-cage video with huddles: nothing open (Geuther 2022 sleep: features only, CC BY-NC-ND; Aeon social: Globus, terabytes, no licence; ADPT part 3: two mice, 10 min; MABe22: open arena, licence not shown).
- **Not found: anything long (30 min or more) with four or more black mice, top-down infrared, identity truth and an
  open licence.** Drawn videos and the owner's pilot (if offered) are the only route to a real test of the whole chain.

## 5. Speed others report

LMT real time; TRex real time at 60 Hz; Envision's identity step 30 fps (hardware not stated); SLEAP up to 600-800
frames/s in batch (pose only) [S]; no tool reports the time to process 24 h. At 30 fps one cage-day is 2.6 million
frames.

## 6. Open real videos for a home-cage check, searched again (session 35, 2026-12-06)

Asked by the owner: top-down home-cage video, or top-down infrared video of any setting, to check home-cage mode
before the pilot. Searched Caltech Data, SLEAP's dataset page, GitHub, eNeuro and general search; Zenodo did not
answer from this machine all day (records 4985087 "Towards large scale automated cage monitoring", 4261722, 8187356
and others found by search are still unopened). Found:
- **Used:** CalMS21 task-1 videos (CC BY 4.0, CaltechDATA s0vdx-0k302; infrared per the MARS record of the same
  rig, 7mh1s-yph35, CC BY-NC 4.0): overhead, resident's home cage on bedding, a black and a white mouse, 10 videos
  already on disk. SLEAP `mice_hc` tracking clip (legacy.sleap.ai; no licence stated, internal use only): overhead
  clear home cage, two white mice, 102 s with people's points and names on every frame, 170 MB, on the data disk.
- **Not usable or not open:** MABe22 mouse triplets (pose files only, no video); CalMS21 `unlabeled_videos.zip`
  (pose JSON, no video); IIT PAVIS "MBADA" (overhead, but a thermal camera, password by e-mail request); Project
  Aeon (no licence, Globus); JAX video sleep (Geuther 2022, features only, it seems); IMADGE/ABODe and TIDe
  (Edinburgh, side-view infrared); DeepEthoProfile (side view, single mice); MouseVUER (a depth-camera system, no
  video released); MouseSIS (top view, event camera, CC BY-SA, not infrared); the 2023 Sci Rep mouse pose dataset
  (home cage, infrared, view unconfirmed, repository not found).
- Nothing open gives hours of overhead infrared video of three or four group-housed mice with heaps; the pilot stays
  the only way to check heaps, sleep and names over weeks.
