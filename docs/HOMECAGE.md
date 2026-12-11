# Home-cage deep phenotyping: can Vole do it, and the plan (session 34, 2026-12-05; approved by the owner the same day, progress in section 10)

The owner's question: four group-housed black C57BL/6J mice per cage, a top-down 850 nm infrared camera, recorded
day and night for about eight weeks of chronic unpredictable stress (CUS); identity from bleached fur marks, no RFID;
an IR-transparent red shelter; food and water in a side bay. Would Vole be capable of the analysis, perhaps better
than other tools, and what must change? Inputs read: the Raspberry Pi pilot-rig build guide, an outside plan for the
recordings, and an earlier conversation about the set-up (all in the owner's own folder, not in git).

Evidence for this document: `docs/research/home-cage-survey.md` (tools, measures, data, checked 2026-12-05) and
the measurements named in each section.

## 1. The answer in short

**Partly today, fully after a focused milestone.** Vole already has most of the hard parts, measured: up to four
mice in one arena with every possible name change listed rather than hidden, learned identity that must pass an
exam before it may decide anything, a learned body finder that does not depend on the floor, a learned splitter
for touching mice, a pose model that beat SLEAP and DeepLabCut on the owner's own two-mouse videos, behaviour
classifiers, movement syllables, social measures, batch runs that survive crashes and sleep, exact frame times and a
full run record for every result.

What it lacks is the home cage itself. Vole thinks in **videos of minutes**; the study is **a cage over eight weeks**
(about 1,350 hourly files per cage). Five things follow, in order of how much they matter:

1. **One timeline per cage across files**, on the room's clock (lights-off, stressors, cage changes), instead of
   one result per video. Names, places and measures must carry from one hourly file to the next.
2. **Names that mean the same mouse for weeks.** Today learned identity names groups "1-4" afresh in every video.
   With bleach marks the person should name the four mice once per marking period, and every file after that
   should be named automatically, with an exam per file and a warning when the marks fade.
3. **Finding mice that sleep in a heap for hours** in a cage whose floor changes (nest moved, bedding dug, a
   fresh cage every week). The fast tracker learns the empty floor from the video; four mice asleep in one corner
   for a whole hour become "floor" (known gap 9). The learned finder, trained on infrared home-cage frames, must
   become the default here, and a heap must be reported as a heap with its members, not as four invented points.
4. **Home-cage measures**: activity, sleep and circadian rhythm per mouse, feeding and drinking visits, shelter and
   nest use, who huddles with whom, social events of four mice, all per hour of the room's clock and relative to
   each stressor.
5. **Throughput and quality control at scale**: ten cages for eight weeks is about 13,000 hours of video. Positions
   and names for all of it, pose and syllables only for chosen windows, and a daily quality report per cage
   instead of a person reviewing contacts.

**Would it be better than the alternatives?** For this exact study (marked black mice, video only, weeks, a
biologist running it), there is no open tool that does the whole chain today; see section 3. Live Mouse Tracker is
the closest in purpose but needs RFID chips and a depth camera. idtracker.ai and TRex keep names over long videos
but give no pose, behaviour or home-cage measures. SLEAP and DeepLabCut give pose but leave identity over hours,
huddles and everything downstream to the user's own code. Vole's advantages would be the whole chain in one
program, honest uncertainty (it says where names could be wrong and how often), and measured accuracy on the
owner's kind of video. Its disadvantages: throughput (TRex is faster), a young home-cage measure catalogue (Live
Mouse Tracker's is mature and published), and no RFID-grade identity guarantee.

## 2. What Vole already has, measured, and how each part fares in a home cage

| Part | Measured so far | Home-cage outlook |
|---|---|---|
| Several mice in one arena (2-4) | UDMT three black mice, 7 min, a person's names: no unlisted name change, found 99.9-100%, with learned identity and pooling 0 of 117 contacts left to check, names right on all 94 judged frames (tuned on that video). Drawn four mice: 58% of contacts listed without identity. | Four is the limit, which is exactly the study. Look-alike mice need the learned look; **bleach marks make this the easy case** (drawn mice with two faint marks: pairs 0 contacts listed, every verdict right). |
| Learned identity with an exam | Passes on UDMT three mice; fails safely on identical drawn mice and on five mice. | Works within one video. **Gap: no names across files, no "these are the mice I marked".** |
| Learned body finder | White mice on white bedding 84% found (brightness 0%); DAMM infrared pair 80% (brightness 75%). | The right base for a changing floor and sleeping heaps; **not trained on infrared home cages, not yet the default anywhere**. |
| Learned splitter of touching mice | Held-out touching pairs: outline overlap 0.987. | Pairs fine; heaps of 3-4 asleep are beyond it and should not be split at all. |
| Pose (general model, few labels, adapting without labels) | Owner's social videos, 20 held-out frames: Vole taught 1.8 px, general 2.5, SLEAP 2.5, SuperAnimal 2.9, DeepLabCut trained 3.9 median. | Never seen infrared fur or bleach marks; adapting and 50-100 labels from the pilot should cover it (the few-label curve: ahead of DLC and SLEAP at 10-100 frames). |
| Behaviour: rules, classifiers, syllables, pair motifs | Rearing in the human range (Sturman); pair classifiers on CalMS21 (investigation F1 0.85); syllables found a diazepam effect with no false alarms. | Per mouse on chosen windows; heaps left out. Classifiers must be trained on the user's own home-cage videos (transfer between set-ups failed). |
| Social measures | Contact, distance, nose-nose, nose-tail, approaches; per pair. | Needs a four-mouse matrix, huddle membership and longer-time events. |
| Zones | Any zones drawn without code; layers that overlap. | Feeding window, spout, shelter, fixed; **the nest moves** and needs a zone found from the video. |
| Batch, crash recovery, exact frame times, run records | One hour at 1080p: memory 488 MB, flat with length. | Hourly files suit this. **Gap: no clock time of day, no gaps between files, no "watch this folder" for files still arriving.** |
| Validation tools | The check, scoring by hand, agreement statistics. | **Gap: no check by hand for several animals** (naming mice on random frames across the study). |

Speed, measured this session on UDMT's three mice (7 min, 652 x 636, 67 fps), tracker alone without learned
identity: about 39 frames per second on the processor, half of it in one outline step (section 6).

## 3. What exists elsewhere

Details, licences and how each was checked: `docs/research/home-cage-survey.md`. In short:

- **No open, video-only tool tracks four same-coloured mice by fur marks for weeks.** Every long-term group system
  found keeps names with hardware: RFID (Live Mouse Tracker, IntelliCage, Project Aeon, Actual HCA) or ear tags read
  by a network (Smart Lids 2025, about 98% per mouse; JAX Envision, 95.3%). Bleach or dye marks are used in papers
  (Sotelo et al. 2023, dyed triplets with DeepLabCut, 24 h) but no packaged tool supports them.
- **Closest in purpose:** Smart Lids (near-infrared home-cage lid, 2-5 mice, 21 outputs incl. sleep, eating,
  drinking, aggression; proprietary cloud service) and Live Mouse Tracker (four mice, about 35 social events; GPL;
  needs its depth camera and RFID). LMT's event list is the catalogue Vole's four-mouse events should match.
- **Identity over long videos:** idtracker.ai 6 (contrastive; Vole already reimplements it) and TRex (fast,
  real time; AGPL, ideas only). Neither gives pose, behaviour or home-cage measures.
- **Pose tools** (SLEAP, DeepLabCut) lose names over hours: in a JAX-linked evaluation SuperAnimal + DeepLabCut on
  three mice switched identities 24.5 times a minute. Downstream packages (DeepOF, keypoint-MoSeq, SimBA) assume
  the names are right.
- **Sleep from video** (still at least 40 s) agrees with EEG on about 92% of 10 s epochs, but only in single-housed
  mice (Pack 2007; Fisher 2012, J Biol Rhythms). Nothing validated for huddled mice; groups with EEG show sleep
  synchrony and dominance effects (Karamihalev 2019; Sotelo 2023).
- **The study itself is new ground:** no paper was found that combines unpredictable chronic stress, group housing
  and continuous video with circadian measures, nest or feeding patterns. Each measure therefore needs its own check.
- **No open dataset** has a long recording of four or more black mice from above in infrared with true names. The
  whole chain can only be tested on drawn videos and on the owner's pilot, if offered.

So the honest comparison: for this study Vole would not be replacing a tool that does the job; it would be the
first open program to attempt the whole chain from plain video. The gap in the field is exactly identity from
video over weeks plus measures downstream of it, and that is where Vole's identity exam and listed uncertainty are
the right design.

## 4. Design decisions

1. **A cage study, not a video list.** A new kind of study: cages, the mice in each (name, mark, group), the
   folder each cage's camera writes to, the room's light schedule, and an events table (stressors, cage changes,
   marking, weighing, room entries; typed in or imported as CSV). Every hourly file is placed on the room's clock
   from its file name (the Pi writes `rig01_YYYYMMDD_HHMMSS`) or its container's start time, and its own frame
   timestamps; gaps between files are kept as gaps, never as stillness. Results are per mouse per time bin
   (default 1 h, and 10 min for circadian work), in Zeitgeber time (ZT0 = lights on).
2. **Two tiers of analysis.** *Every hour*: positions, outlines, names, heaps, zones, activity, sleep, at a
   reduced rate (tracking every second or third frame may be enough for these; to be measured, not assumed).
   *Chosen windows* (for example ZT12-ZT16 on checkpoint nights, chosen before looking at results): full frame
   rate, pose, syllables, classifiers and social events. Both tiers run from the same files; a window can be
   added later without tracking again.
3. **Names: the person names the mice once; Vole names every file.** After the first hours of a marking period,
   Vole shows each learned group as a strip of its clearest pictures and the person says which mouse it is
   ("shoulder stripe", "unmarked"). From then on every file is named by a per-cage identity model (the learned
   look, refreshed as the marks change), under an exam in every file as today: the certain contacts must agree.
   A mouse no longer seen apart (in a heap or the shelter) keeps its name until it leaves, and when three are
   named outside, the fourth is named by elimination. **No solo calibration clips are needed** (the outside plan
   asks for them; they add handling and an unfamiliar box, and Vole learns the look from the home cage itself).
4. **A heap is reported as a heap.** When two or more mice lie together and cannot be told apart, Vole records
   the heap (outline, place, how many mice, which names entered it) instead of guessing a point for each. Places
   and kinematics are not reported for mice inside a heap; time in a heap and its members are measures. This
   follows the convention that a tracker may say "not found" but never invents a position.
5. **The floor is learned as it changes.** In home-cage mode the learned finder decides what is a mouse; the
   brightness model is kept per short stretch (minutes, not the whole file) for outlines and contrast, and is
   never learned while every mouse is in one heap. The nest and bedding layout are found from a picture of each
   stretch with the mice removed (the median of frames in which the mice moved), which also gives the nest's
   place and size over time and detects a moved cage.
6. **Quality is reported, not reviewed by hand.** 13,000 hours cannot be checked contact by contact. Each cage-day
   gets a quality line: share of frames with all four mice found or accounted for (in a heap or the shelter),
   share of time each mouse's name is sure, contacts left undecided, dropped frames, gaps, camera or cage moved,
   picture contrast (lid fogging). The person sets cut-offs before looking at results; days that fail are marked
   and left out of the group tables unless the person decides otherwise. Spot checks (below) measure the error.
7. **Everything stays checkable.** The existing check, extended to several animals: random frames from across the
   study, shown without marks, the person names each mouse (or "can't tell"), and Vole reports names right per
   mouse and per condition (apart, touching, near the shelter). Plus short scoring-by-hand clips for sleep,
   feeding and drinking, with the existing agreement statistics.

## 5. Steps, in order (each ends with numbers, as every milestone has)

**H0. Data and a first look (no product code).** Build drawn home-cage videos with known answers: a cage with a
side-bay window, a shelter, a moving nest, four mice that sleep in a heap for long stretches and wake at
"lights-off", optional faint marks, one hour long (the synthetic generator already simulates groups and marks).
No open long recording of four marked mice exists (section 3); run today's Vole as is on the short real clips that
do (UDMT's black mice, DAMM's home-cage and infrared clips, ADPT's home-cage video once opened and its licence and
contents checked). If the owner's pilot
rig produces video, a week of it is the real test bed (asked, not assumed). Bar: the baseline numbers recorded
before anything changes.

**H1. The cage study and its clock.** Study type, cages, mice and marks, light schedule, events table; files placed
on the room's clock with gaps; a folder watched for new hourly files (the batch queue already resumes and reuses
finished work); the arena (cage floor, side-bay window, spout, shelter) fitted once per cage and re-found per file
(the camera-moved check, per file, with a warning when the cage sits elsewhere after a cage change). Bar: a week of
drawn hourly files with gaps, a cage change and a clock change placed exactly; no file analysed twice.

**H2. Finding mice in a home cage.** Learned finder trained on infrared home-cage pictures (DAMM's infrared and
home-cage sets, drawn heaps, and, if the owner agrees, 200-300 outlined frames from the pilot); brightness model per
stretch; heaps as heaps; the shelter as a zone where a dimmer mouse is expected. Bars: on drawn hour-long videos
every mouse found or accounted for in at least 99% of frames, including an hour of sleep in one heap; no position
reported inside a heap; on real held-out infrared frames found as well as or better than brightness.

**H3. Names across files and weeks.** Per-cage identity model; naming once from picture strips; exam per file;
names by elimination; a warning when the look drifts (marks growing out) and a prompt to name again after
re-marking. Bars: no unlisted name change on drawn videos (as always); drawn marked mice over a simulated week of
files, names right on at least 99.5% of frames where a mouse is apart; the share of time each mouse's name is sure
reported per day; on real marked mice (pilot or public), measured by the check and reported as it comes out.

**H4. Home-cage measures.** Per mouse and per bin of the room's clock:
- *Activity*: distance, time moving, speed; whole-cage motion that needs no names.
- *Sleep* (behavioural): still for at least 40 s counts as asleep, the rule checked against EEG in single-housed
  mice (Pack et al. 2007; Fisher et al. 2012). In a heap a mouse inherits the heap's stillness; reported separately
  as "asleep in a heap", because huddled sleep has not been checked against EEG. Bouts, their lengths, and
  fragmentation (bouts per hour of sleep).
- *Circadian*: actograms; interdaily stability, intradaily variability, relative amplitude, the most active 10 h
  and least active 5 h (Van Someren et al. 1999); activity onset relative to lights-off; change from each mouse's
  own baseline weeks.
- *Feeding and drinking*: visits to the side-bay window and the spout (nose within a set distance from the pose
  model, head towards it), counts, durations, time of day; checked against the weighed food and water per cage-day,
  and against a lick sensor if one is fitted (section 7).
- *Shelter and nest*: time in the shelter, time in the nest, nest place and area over time (from the mice-removed
  picture of H2), who is in the nest with whom.
- *Social, four mice*: time within one body length for every pair (a 4 x 4 matrix per bin), heap membership and
  size, contacts, nose-to-nose and nose-to-anogenital, approaches and who retreats, following. Each event uses
  names only where names are sure; the share left out is reported. Rank-like measures (approach-retreat) are
  reported as unvalidated until checked against a tube test the lab runs anyway.
- *Windows relative to events*: measures from N h after each stressor or cage change, with the hours after a cage
  change marked by default.
- *Export*: one long table (cage, mouse, group, day, ZT bin, measure, value, quality) ready for a mixed model with
  cage and mouse as random effects; the methods text says that cage-mates are not independent.
Bars: every measure on worked examples from its cited definition; on drawn videos the measure from tracking
against the measure from the truth (as for every assay).

**H5. Throughput and the daily quality report.** Reduced-rate tracking for all hours; full tracking, pose and
behaviour only on chosen windows; several cages at once on one machine; the quality line per cage-day and a calendar
of it. Bars (proposed, to be measured): one cage-day of the every-hour tier in at most 3 hours on the reference
laptop's processor; with a desktop NVIDIA card, ten cages' day finished within the next day; memory flat over a
week of files.

**H6. Behaviour on the chosen windows.** Pose adapted to infrared fur (adapting without labels first, then the
pilot's labels); syllables pooled over cages and weeks (heaps and unsure frames left out; frames with a sure name
only); classifiers the user trains for grooming, rearing, digging and nest building on their own home-cage clips;
pair motifs for each pair of the four. Bars: pose error on held-out pilot frames at most 1.5 times the error on the
owner's social videos; classifiers against the user's held-out clips (as in the Behaviours window today).

**H7. The application.** A home-cage study screen: cages and mice, naming the mice from picture strips, the
quality calendar, per-cage timeline (actogram with events), per-mouse page, the check for several animals across
the study, and Results/Export per bin. Screens looked at on drawn and real video, both themes. No tutorials or help
screens (the owner's standing instruction).

**H8. Validation and independent review.** The check (names on random frames, a person), sleep strips scored by a
person (10 s epochs), feeding and drinking against a lick sensor or a person's scoring, an independent fresh-context
review against this plan. `docs/VALIDATION.md` updated with every measured number.

Order of value if time runs short: H1, H2, H3 and the activity, sleep, zone and pair-matrix parts of H4 give a
usable 24/7 study; H6 and the rest of H4 can follow.

## 6. Speed and size, as far as measured

Measured this session (2026-12-05) on the reference laptop's processor, one process, learned identity off, UDMT's
three black mice (652 x 636, 67 fps):
- Whole 7-minute video (27,980 frames): 11 min 55 s, about **39 frames tracked per second** (0.58 times real time at
  67 fps; 1.3 times real time for a 30 fps video). Results as recorded before (117 contacts, 51 listed, no unlisted
  name change).
- Profile of its first minute (4,020 frames, 98 s): **outline analysis 50% of the time** (mostly the distance
  inside the body, grown one pixel ring at a time: 2 million small image operations a minute), finding the regions
  25%, the learned splitter of touching mice 14%, decoding the video under 2%.

What this means for 24/7 recording at 30 fps (estimates from the measurement above, not measured on home-cage video):
- Full frame rate: one cage-day takes about 18 hours of one process. Not workable for ten cages.
- Every third frame (10 frames a second) for the every-hour tier: about 6 hours per cage-day per process; four
  processes at once (scaling not measured for several mice) about 1.5 hours per cage-day, so ten cages about 15 hours
  of each day on the laptop. Whether tracking every third frame keeps names as well must be measured (a running mouse
  moves half a body length in 0.1 s).
- The outline step is an obvious target: computing that distance in one pass instead of ring by ring should roughly
  halve the time. Any change there needs the full regression set in CLAUDE.md.
- Pose with the general model on the graphics card was about 60 times faster than the processor (session 30), so the
  chosen-window tier is limited by tracking, not by pose; learned identity takes minutes per file on the card.
- Track files: about 100 bytes per mouse per frame, so about 15 MB per cage-hour at 10 frames a second for four mice,
  about 20 GB per cage for eight weeks; the video itself about 24 TB for ten cages.

Bar proposed for H5: one cage-day of the every-hour tier in at most 3 hours of one process on the laptop (twice
today's estimate), and ten cages' day done within the following day on a desktop with an NVIDIA card.

## 7. Ideas for the recording side (from what the analysis needs)

These are suggestions for the owner's rig and protocol; none is needed for Vole to work, each makes a result
stronger or a check possible.

1. **A clean picture of every fresh cage.** At each cage change, set the fresh, furnished cage on its taped spot
   for 30 seconds before the mice go in. Vole then has the exact empty floor for that week (the hardest thing to
   learn when four mice sleep in one place for hours) and a reference for "cage moved". Costs nothing.
2. **A light and climate logger on the Pi.** The 850 nm filter makes room lights invisible to the camera, so the
   video cannot say when the lights changed or someone entered in the dark phase. A small light sensor (for example
   a BH1750 on the Pi's I2C pins) and a temperature and humidity sensor (BME280), logged every few seconds with the
   same clock, give exact lights-on and lights-off, room entries with lights, and the cage climate the pilot must
   check anyway. Vole would read the log as events. Add a true CO2 sensor (for example a Sensirion SCD41 on the
   same pins; the BME280 does not measure CO2) for the ventilation check in item 10.
3. **A lick sensor on the spout** (a capacitive touch board such as the MPR121, wired to the sipper tube and read by
   the Pi): a true record of every drinking bout to check Vole's drinking visits against, for a few euros. A beam
   across the side-bay window does the same for feeding visits. Either can stay on one cage only, as a check.
4. **Marks that differ from every angle under infrared.** Check the bleach contrast at 850 nm in the pilot (near
   infrared is reflected differently by melanin than visible light; marks may look weaker). Prefer marks that
   differ in size and place along the body (one large patch at the shoulders, one at the rump, two spots, none)
   over thin stripes, and away from the tail base, which the shelter and the heap hide first. Note each marking
   date in the events table; Vole would ask to name the mice again after it.
5. **No solo calibration clips.** Vole learns each mouse's look from the home cage itself; the person names four
   picture strips once per marking period. Less handling during a stress study.
6. **Keep the camera's own timestamps** and the file-name start times (the guide already does both), and keep the
   Pi's clock synchronised; Vole places files on the room's clock from them.
7. **Resolution is ample; bitrate matters more.** Vole tracks on a picture where a mouse is about 40 px long and
   crops pose at about 128 px per body length, so 3.5-5 px/mm (a mouse 300-450 px long) is more than enough. What
   could hurt is compression smearing the bleach marks at 4 Mbit/s when four mice move at once; check a frame from a
   busy moment at full size in the pilot.
8. **The pilot week with mice is also Vole's first real test bed** (only if the owner wants it used): about 200
   frames outlined and named by a person, 20 random frames per day named for the check, and ten 2-minute clips
   scored for sleeping, feeding and drinking. The guide's "label 200 frames in SLEAP" step can be done in Vole's
   own labelling window instead.
9. **Compute.** Ten cages for eight weeks is about 13,000 hours of video and about 24 TB at 4 Mbit/s. The every-hour
   tier should keep up on a desktop with an NVIDIA card; a laptop can do a pilot cage. Numbers in section 6.
10. **Ventilation of a clear lid (added 2026-12-11, the owner's question).** A clear plate lying flush on the cage
   with a ring of 5 mm holes is likely to ventilate far worse than the cage's own lid: about 100 holes give roughly
   20 cm² of open area (an estimate, not measured), while a wire-bar lid is mostly open and a filter top breathes
   through a much larger filter. Over weeks of 24/7 housing that is a welfare matter and, in a stress study, a
   confound (CO2, humidity, ammonia and heat stress the mice on their own); condensation would also fog the picture.
   Prefer a clear top over a mesh collar (riser) between the cage rim and the top: air moves through the mesh
   sides, the camera still looks down through clear material, the mesh sits at the edge of the view outside the
   floor Vole analyses, and rearing mice gain height (openings below what a mouse squeezes through, roughly under
   6 mm). Before mice live in it for weeks, log CO2, temperature and humidity in one pilot cage beside a standard
   cage for a few days: CO2 and humidity close to the standard cage and no condensation pass; check ammonia at cage
   change. Housing changes are the facility vet's and animal welfare body's decision; the log is the evidence for
   them. For short recordings in an ordinary cage (a few hours, light phase), leave the top open and stay nearby
   rather than laying a sheet on it.

## 7a. Alternative if 24/7 recording is not possible: sampled sessions in the home cage (added 2026-12-11)

The owner's question: if a clear, well-ventilated lid for weeks cannot be made (section 7, item 10), what is the
best long-term, semi-continuous alternative? Answer: **scheduled top-down sessions in the mice's own cage at fixed
times of the room's clock**, optionally with a continuous whole-cage activity record. Not built; a design option.

**The cage during a session.** The mice stay in their own cage (bedding, nest, tube, cage-mates); only the lid is
exchanged for the session. Session top: a separate flat sheet of wide wire mesh on the cage rim (ventilates like an
open top, stops escapes, modifies nothing; the bars are still, so they should become part of the empty cage, but the
pilot must check they do not cut the mice's outlines), or nothing in the light phase with someone nearby. Food
pellets on the bedding; water from a gel cup if the facility uses them, or sessions kept to about 3 hours (the
facility decides). Camera on a fixed stand near the rack, cage on a taped spot. Dark-phase sessions need the
infrared camera and an 850 nm lamp.

**Two kinds of session, each two or three times a week per cage** (the owner's choice), on fixed weekdays and
times for the whole study:

| Session | Time | Length | What it gives |
|---|---|---|---|
| Around lights-off | ZT11-ZT14 | about 3 h | activity onset (circadian phase), peak activity, feeding, social events |
| Middle of the light phase | about ZT4-ZT6 | about 2 h | sleep, huddling, heap membership |

- At most one session per cage per day, kinds on alternating days (two of each a week: four days; three of each:
  six days a week).
- Every lid exchange is a disturbance, and at three of each a week the mice are disturbed nearly daily during a
  stress study. Fine if every cage, control included, gets the same schedule and the facility agrees; whether the
  disturbance response fades over the two baseline weeks should be looked at before the stress starts. Two of each
  a week is the lighter default; three gives a third sample per week for each mouse's weekly estimate.
- Two baseline weeks before the stress starts, so each mouse has its own baseline.
- The first 20-30 min after the lid exchange reported apart (done identically, a "response to disturbance" measure
  in itself).
- Sessions placed relative to stressors by a rule fixed before the study (for example never within a few hours after
  one), every stressor in the events table.
- Volume per cage over two baseline and eight stress weeks: about 100 h (two of each a week) to 150 h (three of
  each), against about 1,350 h for 24/7. Every frame can be tracked, and pose, behaviour and syllables run on all of
  it (in the 24/7 plan only on chosen windows).

**Kept:** per-mouse activity in comparable windows; activity onset when lights-off is inside the window; the
four-mouse social matrix and huddling; sleep in the light-phase window; pose, behaviour, syllables; names per
session (easier: short files). **Lost:** measures that need whole days (IS, IV, RA, M10, L5, total daily sleep and
its fragmentation), daily feeding and drinking patterns, rare night-time events and anything outside the windows.

**Optional continuous part, cage untouched:** whole-cage activity without names gives the daily rhythm per cage
(not per mouse). Either the facility's racks already sense activity under each cage (for example Tecniplast's
Digital Ventilated Cage), or a camera through the clear cage wall from which Vole measures only how much the picture
changes, never recognising animals from the side (the owner ruled side-view recognition out; this one is the
owner's call). Dark hours need the infrared camera.

**What Vole would need.** Sessions are files with gaps, which the study already handles. To build: re-finding the
cage in every file (placed by hand each session; left from H1), every frame tracked for sessions instead of every
third, and the whole-cage motion measure if the continuous part is chosen. The heap repair from neighbouring hours
(H2) has no neighbours here; it matters little, since the mice move after the lid exchange and the empty cage can be
learned from the session itself.

## 8. On the attached documents, from the analysis side

- **The build guide** suits Vole: global-shutter mono camera, 850 nm bandpass, off-axis diffuse light, fixed
  exposure, hourly files with per-frame timestamps, synchronised clock. Two additions: the empty-cage picture at
  each cage change and the light/climate log (section 7). Its "label 200 frames in SLEAP" step can be done in Vole.
  One caution (added 2026-12-11): a flush clear lid ventilated only by drilled perimeter holes is likely too
  closed for weeks of housing; see section 7, item 10.
- **The outside plan** is right that occlusion and contrast decide most of the outcome, but: its solo calibration
  clips are unnecessary for Vole and add handling; its 300-500 labelled frames for SLEAP are more than Vole's
  few-label results needed (10-100 frames were ahead of SLEAP and DeepLabCut), though the home cage's heaps will
  need labels from heaps; and keeping a pose tracker's names "through" huddles is the wrong goal: report heaps,
  rename at exit (decision 4). The earlier conversation's correction already caught its factual slips (the HQ camera
  is rolling shutter; flip augmentation needs left/right pairs; figures that do not exist).
- **The earlier conversation's answers** (permanent recording cages, nothing changed during the study, analyse
  selectively, treat huddles as a state, measure identity error by spot checks, cage as a random effect) match this
  plan; the plan adds how Vole would do each. Two corrections from the research: Fisher et al. 2012 is in J Biol
  Rhythms, and Geuther et al. 2022 in Sleep.

## 9. What this plan does not do

- RFID, depth cameras, ultrasonic vocalisations, 3-D, rats, live (real-time) analysis.
- Sleep stages (REM and non-REM) from video: published for single mice with EEG (section 3); not attempted
  without EEG data to check against.
- Statistics beyond the group table and the export for mixed models.

## 10. Progress

**H0 (2026-12-05).** Drawn home-cage videos with known answers (`vole.synth.homecage`: cage, side-bay window,
shelter, nest, four black mice that sleep in a heap and wake at lights-off; data on the external disk, not in git).
Today's tracker as is (`eval/tools/homecage_baseline.py`, `eval/results/homecage/h0_off.json`, measured): an hour
of daytime with the mice asleep in one heap, **0% found** (the heap never moves, so it is learned as part of the
empty cage, and the tracker waits for all four apart before starting); a busy hour after lights-off 92.7% found,
mice under the shelter 79%, no unlisted name change; an hour with a cage change in the middle 78.7% found, 7,600
positions where no mouse was, **9 name changes not listed**.

**H1 (2026-12-05).** The cage study, the room's clock and the file series (`vole.homecage.study|clock|series`):
files placed on the room's clock from their names, gaps and overlaps found, the light schedule's ZT, the events
table (cage change), a rescan reads nothing twice. Week check (`eval/tools/homecage_week.py`,
`eval/results/homecage/h1_week.json`): 165 hourly drawn files with two gaps, an overlap and a cage change, every
start exact, both gaps and the overlap found, ZT right, a rescan read no file again. **Bar met.** Left from H1 for
later: re-finding the arena per file, watching a folder through `vole.batch`.

**H2 (2026-12-05), built, bar partly met.** All of it sits behind `CageOptions` (`track_video_multi(cage=...)`,
default none): every other test runs the same code path as before (checked: tests, harness).
- *A heap asleep for the whole file* is repaired from the cage's other hours (`vole.homecage.background`: 30
  frames per file from the 12 hours either side, cached; `tracking/classical/absorbed.py`): only where this file's
  empty cage is darker than both the other hours' empty cage and the floor around it, in patches at least a third
  of a mouse. An old nest seen in other hours is never brought back (test `tests/test_absorbed.py`).
- *Starting before all four are apart* (`partial_start`).
- *Heaps reported as heaps* (`tracking/classical/heaps.py`): a shape of at least three mice whose middle stays within
  0.05 body lengths on 80% of the frames 30 s either side. Its members get no position, the track signals
  `heap_size`, `group_x`, `group_y` say which heap they are in; an unfound mouse last seen near the heap is counted
  in it (a heap of four often looks like three); a mouse not seen yet only if a heap was there in the file's first
  10 s (after the review, H8). Awake mice bunched at the food move on and keep their positions
  (on the drawn hour: 0% of awake bunched frames called a heap, 94.7% of sleeping-heap frames).
- *A cage change inside a file* (`vole.homecage.scenes.scene_changes`, about 0.3 s per hour file): found to the
  frame on the drawn change (frame 4501, 30% of the floor changed; none in the busy hour); each side gets its own
  empty cage, and the change is listed for review as a "cage changed" contact (names may have been exchanged while
  the mice were out).

Measured on drawn hour-long videos (`eval/tools/homecage_find.py`, `eval/results/homecage/h2_cage.json`; "accounted"
= found within half a body length, or reported in a heap whose middle is within a body length):

| Hour | Before (H0) | Now | Notes |
|---|---|---|---|
| Asleep in a heap all hour | 0% found | 98.5% accounted | about 2,400 positions where no mouse was; 3.8% of heap frames still get a position |
| Asleep, nest moved 7 h earlier | 0% | **99.4%** | no stray position; 2.9% of heap frames still get a position |
| Busy hour after lights-off | 92.7% | 92.7% | shelter 79% (unchanged) |
| Cage change in the hour | 78.7%, 7,600 stray, 9 unlisted | 79.4%, 901 stray, **0 unlisted** | the heap before the change is not repaired: this single file has no neighbouring hours |

Against the bars (99% of mice found or accounted for on every hour, no position inside a heap, no unlisted name
change): 99% met on one asleep hour, **missed** on the other (98.5%), on the busy hour (92.7%) and on the cage-change
hour (79.4%); "no position reported inside a heap" **missed** (2.9-3.8% of heap frames, at the heap's edge or when
the heap breaks into parts); no unlisted name change on all four (met). Not done: the learned finder on infrared home-cage pictures (no real infrared four-mouse footage yet;
the heap rule's 30 s / 0.05 body lengths was set on drawn mice and must be checked on real infrared video); the
shelter as a zone where a dimmer mouse is expected. Speed: 25-31 frames/s on the processor with other jobs
running.

**H3 (2026-12-05), built, bar partly met.** Names across files (`vole.homecage.names`; tool
`eval/tools/homecage_names.py render|track|pictures|name`, results `eval/results/homecage/h3_names.json`; lessons in
`docs/notes/names-across-files-need-whole-mice-and-own-cuts.md`). How it works:
- each file is tracked on its own as in H2;
- pictures of each mouse whole and alone, five a second;
- stretches cut at each mouse's own frames (not at the tracker's contacts, which a mouse in the shelter keeps open
  for minutes);
- the cage learned once from the first files, with pictures varied while learning so that the marks carry across
  files;
- the person names the groups once from picture strips (simulated here from the drawn truth: 91.5% of the
  pictures agreed);
- every later file named by the cage, sure only when the file passes its exam: contacts the tracker was certain
  of, or, in a quiet file, the mice seen at the same moment taking different names;
- names by elimination; centres refreshed from sure files.

Nothing else changed: `learn_embeddings` gained two options, both off by default.

Drawn week (four black mice with bleached marks, 14 five-minute files at 20:00 and 08:00, marks fading 8% a day;
learned from the first five files; scored where a mouse is apart from the others):

| File (day, time) | Frames apart | Best guess right | Sure | Sure but wrong | Exam |
|---|---|---|---|---|---|
| day 3, 20:00 | 595 | 87.4% | 69.9% | 0 | passed (no collision in 15.7 s of mice apart together) |
| day 4, 20:00 | 1,320 | 98.3% | 86.4% | 0 | passed |
| day 5, 20:00 | 1,156 | 98.7% | 0% | 0 | no evidence (0.2 s of mice apart together) |
| day 6, 20:00 | 1,392 | 94.8% | 86.6% | 0 | passed |
| **later files** | 4,463 | **95.9%** | **61.9%** | **0** | 3 of 4 passed |

After the independent review (H8): each mouse's cuts merged before its stretches are read, and a file's duplicate
sure names checked again after naming by elimination; the file under the cage's names is now scored as written too
(`shown_sure_wrong`: 0 of 2,762 sure cage-mouse frames off their mouse). Before these fixes the same week gave 96.7%
right, 25.6% sure, 1 of 4 passed (GPU learning is not repeatable to the digit, so part of the change is the run).

The 08:00 files hold no mouse apart (asleep). Against the bars: no sure name wrong, met; best guess right on 99.5%
of frames apart, **missed** (95.9%). A classifier taught with the true names, on the same pictures, reaches 89-99%
per later file: the drawn pictures, not only the learning, set the limit. The share of sure time per day is
reported. The "name again" warning fires on every later file: its yardstick is the naming files' own pictures, so
it needs a held-out one before it means anything (the study screen no longer shows it). Not done: picture strips in the application for the naming; a
real marked cage (no open top-down marked-cage video exists; the pilot).

**Real top-down check of cage mode (2026-12-05).** DAMM's two overhead home-cage clips (CC BY 4.0, a person's names
on every frame, two mice each; `eval/tools/damm_real.py --clip homecage|infrared --cage`, results
`eval/results/damm/*_off_cage.json`): with cage mode on, the home-cage clip is unchanged (94.3% found, names 90.4%
right, no unlisted name change); the infrared clip is 75.3% found against 74.9%, names 72.7% against 73.0%, no
unlisted name change. Cage mode does no harm on real overhead home-cage video. It is not tested there either: two
mice never make a heap of three.

**H4, first part (2026-12-05): activity, sleep, zones, pairs, circadian measures, the long table; built, bars
partly met.** `vole.homecage.measures`, worked examples in `tests/test_homecage_measures.py`.
- Everything on a one-second grid, with positions, headings and outline sizes smoothed by a 5 s running median.
- *Activity*: distance and time moving (above 2 cm/s).
- *Sleep*: 40 s still (Pack 2007, Fisher 2012), runs joined across at most 2 restless seconds when the mouse is
  back within 1 cm. Asleep alone and asleep in a heap are reported apart. Sleep bouts and bouts per hour asleep.
- *Zones*: a heap counts where its middle is; a mouse not seen since it went into the shelter counts as "in the
  shelter, not seen".
- *Pairs*: time near per pair, sure names only, and the time left out.
- *Circadian*: IS, IV, M10, L5 and RA (Van Someren 1999).
- *Export*: a long table (cage, mouse, day, ZT bin, measure, value).

Tracking against the drawn truth, same definitions (`eval/tools/homecage_measures.py`,
`eval/results/homecage/h4_measures.json`; all four mice summed):

| Measure | Asleep hour (ZT3) | Busy 20 min | 20 min with a cage change |
|---|---|---|---|
| Asleep in a heap | 13,327 s of 14,076 (95%) | none in either | 0 of 1,151 (heap not repaired: one file, no neighbouring hours) |
| Asleep alone | 667 of 181 | 2,375 of 4,065 (58%) | 1,708 of 2,631 (65%) |
| Distance | 162 of 100 cm | 1,388 of 1,040 cm (1.33x) | 1,263 of 863 cm (1.46x) |
| Nest | 13,635 of 14,089 s (97%) | 1,211 of 1,154 s | 305 of 1,170 s |
| Shelter (seen) | 162 of 201 s | 832 of 1,544 s (54%) | 678 of 1,272 s |
| Near, all pairs | 20,660 of 20,673 s | 2,941 of 3,279 s (90%) | 3,241 of 5,226 s (62%) |

What is right: heap sleep, nest time, pairs on asleep and busy hours. What is not:
- *Sleep alone* is short by a third, mostly a resting mouse under the shelter that the tracker loses: 79% found
  under the shelter, from H2.
- *Distance* is long by a third: tracked jitter of resting mice that a 5 s median does not remove.
- *The cage-change hour* lacks the heap: H2's repair needs neighbouring hours.

These are tracking limits, not definitions. The measures are right on the truth (worked examples). Not done:
- feeding and drinking by the nose (needs pose, H6);
- nest place and area over time;
- windows after events;
- approaches, following, nose contacts for four mice (the social test's measures exist for pairs);
- the methods text.

**H5 (2026-12-05), throughput and the daily quality line; built, bars partly met.**
- *Every n-th frame* (`CageOptions(every=N)`; lessons in
  `docs/notes/home-cage-hours-need-a-frame-step-and-several-processes.md`). On the drawn hours at 15 fps, every
  3rd frame (5 a second) found as many mice as every frame: busy hour 91.9% against 92.7%, asleep hour 99.7%
  accounted against 98.5%, no unlisted name change (`eval/results/homecage/h2_cage_e3.json`). The H4 measures
  (`h4_measures_e3.json`) were as close on the busy hour, but **worse on the asleep hour**: distance 274 cm against
  the truth's 100 (162 at full rate) and 39 s moving against 13 (17): a resting mouse's jitter between tracked
  frames 0.2 s apart reads as steps. Sleep alone moved the other way (98 s against 181; 667 at full rate).
- *Speed* (`eval/results/homecage/h5_speed.json`): 27 tracked frames a second per process. A cage-day at 5 tracked
  frames a second takes 4.4 h in one process (bar 3 h, **missed**); the time scales with tracked frames, so a 30 fps
  camera at every 3rd frame would take twice that (the study screen therefore picks the step for about 5 tracked
  frames a second). Processes scale almost perfectly (4 give 103 frames/s, 8 give 143): one cage-day would take 70
  minutes on four processes and ten cages' day about 8.4 h on eight, but only with several processes, which the
  study screen does not run yet (it tracks one file after another); the desktop bar is met by the tool, not by the
  screen.
- *Memory* flat over a run of files: 156 MB after the first of fourteen, 166 MB after the last, peak 248 MB
  (**met**).
- *The daily quality line* (`vole.homecage.quality`; `eval/tools/homecage_quality.py`, `h5_quality.json`): per
  cage-day the hours recorded and tracked, a calendar of recorded hours, mice accounted for, names sure, contacts
  to check, cage changes, in one line of words.

Not done:
- the one-pass outline distance (the way to 3 h in one process);
- pose and behaviour on chosen windows (H6), whose throughput is the graphics card's;
- running the hours through `vole.batch`'s queue (the Run step's machinery) rather than a tool.

**H7 (2026-12-05), the home-cage study screen; built.** "Home-cage study…" on the first page opens a window on a
study's results folder. The window (`app/homecage_window.py`) calls only `vole.homecage.workspace`, which is
headless and tested on two drawn files from folder to tables (`tests/test_homecage_workspace.py`; window test
`tests/test_app_homecage.py`). On the left, the cages; on the right, five tabs and an export:
- *Study*: name, lights, time bin, events typed or read from CSV.
- *Files*: each file's start, length, tracked, named. The cage floor and zones are clicked on a frame. "Track" runs
  in the background, about 5 tracked frames a second whatever the camera's rate (every 3rd frame at 15 fps), and
  can be stopped between files.
- *Names*: learn the cage, name each group from its picture strip (strips kept, so naming can wait), name every
  file; per file, passed and names sure (a file that did not pass counts its mice together only).
- *Quality*: the daily lines and a calendar of recorded hours.
- *Activity*: an actogram per mouse and measure, with dark hours shaded.
- *Export*: `homecage_measures.csv` (the long table with cage, group and each day's recorded hours and share of
  mice accounted for; per mouse only from files whose names passed, "all mice" from every file),
  `homecage_circadian.csv`, `homecage_quality.csv` and `homecage_run_record.json` (after the review, H8).

Per-file measures are kept until a file's tracks change. Screens looked at (drawn cage, light theme). Not done:
- pixels per cm measured by two clicks (typed now);
- tracking through `vole.batch`'s queue with several processes (the window tracks one file after another);
- the per-mouse page and the check for several animals across the study;
- the dark theme looked at.

**H8, review part (2026-12-05): independent fresh-context review, "pass with fixes"; acted on.** The reviewer
confirmed that every other test runs the same code as before (`CageOptions` off by default). Fixed:
- *A sure name on the wrong mouse* in the file under the cage's names (`names.cage_tracks`): it kept the last frame
  on which all names were known. Now each cage mouse shows the tracked animal named as it (a sure one first), or is
  not found; test `test_a_name_no_animal_carries_leaves_that_mouse_unfound`, and the drawn week is scored on the
  written file too (0 sure frames off their mouse).
- *Cuts nested inside each other* started a stretch inside a contact: each mouse's cuts are merged first; duplicate
  sure names are checked again after naming by elimination.
- *A mouse never seen counted in any heap*: now only in a heap there in the file's first 10 s (`heaps.py`, test
  `tests/test_heaps.py`). The drawn hours' results are identical (re-marked on the stored tracks, which is exact:
  the marking runs after tracking); one file of the drawn week had a later heap that had taken a mouse never seen.
- *Export*: per-mouse rows only from files whose names passed their exam ("all mice" from every file; each row says
  how its file was named); each day's recorded hours and share of mice accounted for beside every row; speed while
  moving, mean sleep bout and bouts per hour asleep computed again from summed parts (they were dropped);
  `homecage_circadian.csv` (IS, IV, M10, L5, RA per mouse, from activity per recorded hour);
  `homecage_run_record.json` (version, revision, study, settings, arena, per file its tracker, frame step and
  names). A sleep bout running from one file into the next still counts as two (said in the run record).
- *The study screen*: tracks at about 5 tracked frames a second whatever the camera's rate; the "name again" warning
  no longer shown (it fired on every file); names sure is the share of mice seen on both the Names tab and the daily
  line; folder scans and the cage model are not read again when unchanged; a cage needs two to four mice of
  distinct names.
- *Smaller*: a cage change between tracked frames goes to the first tracked frame after it; overlapping files are
  counted once in a day's recorded hours; the names file says its contacts refer to the tracker's animals.
- *Reports*: every missed bar now stated (H2's 99% on the busy and cage-change hours, positions inside heaps; the
  asleep hour's distance and moving time worse every 3rd frame; speed tied to tracked frames a second and to
  several processes the screen does not run), in this section and `docs/VALIDATION.md` 18e.

Not done in H8: the check by a person (names on random frames, sleep strips in 10 s epochs, feeding and drinking
against a sensor): it needs real top-down home-cage video of marked mice, which does not exist openly (the pilot).
H6 (pose and behaviour on chosen windows, infrared) is not built.

**Session 35 (2026-12-06): several files at once, a faster outline step, and the first real home-cage videos.**
- *Several files at once* (H5's "not done"): `HomeCageWorkspace.track_jobs` tracks a list of (cage, file) in worker
  processes (`vole.machine.homecage_processes`: one per two processor threads, as memory allows, at most eight),
  reports overall progress and each finished file, and stops at once on request (files not finished are not written
  and are tracked next time); the study screen's "Track" uses it. The drawn naming week (14 files, 21,000 tracked
  frames) took 139 s with eight processes (151 tracked frames a second) against about 919 s of tracking in one: a
  cage-day at 5 tracked frames a second in about 48 min. Same tracks as one file after another
  (`tests/test_homecage_workspace.py`). The neighbouring hours' sample cache is written to a file of its own per
  process. Not yet tried in the installed program (next build).
- *The outline step* (`shape.distance_inside`) is twice as fast with bit-identical tracks; a busy drawn hour in
  one process went from 27.3 to 30.1 tracked frames a second. The learned splitter of touching mice is now the
  largest cost in a home cage (58%; `docs/notes/several-mice-tracking-speed.md`). One cage-day in 3 h in a single
  process: still not met.
- *Real video* (`eval/tools/homecage_calms21.py`, `homecage_sleap_hc.py`; VALIDATION 18e; data search in
  `docs/research/home-cage-survey.md` section 6): CalMS21's 10 infrared overhead home-cage videos (a black and a
  white mouse, 48 min) and SLEAP's `mice_hc` clip (two white mice, 102 s, people's points), through the workspace as
  the window runs them. Mice found 93.4% (every-frame tracker 90.8%) and 90.1% (89.7%); centres a median 2.3 cm
  from the reference; time near agrees on 89% and 99% of seconds, time moving on 73-79% and 68-73%. Names as
  tracked 61% and 51%, 90% on CalMS21 after every listed contact is answered (every frame: 93%); 53% of contacts
  listed (every frame 41%), because the coat needs ten tracked frames alone each side. Heaps, sleep and marked
  look-alike mice remain untested on real video (the pilot).
