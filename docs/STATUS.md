# Where the project stands

Last updated: 2026-11-13, end of the third working session. Read this first when resuming.
The contract is `docs/DESIGN.md`; the owner's brief is `docs/BRIEF.md`.

## In one paragraph

The design is approved. Milestone 0 (foundations) is **closed**. Milestone 1 (elevated plus
maze end to end) is **built and reviewed (pass with fixes)**. Milestone 2 (trust and review) is
**built and independently reviewed (pass with fixes; see "What the milestone 2 review found")**,
with three parts of it not on screen yet. The guided flow is now *Videos → Assay → Arena →
Check tracking → Run → Review → Validate → Results*. New in this session: the user can correct
the tracking on Review (every fix can be undone and is listed in the run record; the tracker's
own output is never changed); the Validate step shows about 30 frames without the tracker's
marks, the user clicks the animal, and the program reports how far the tracking was from those
clicks; the user can score a video by hand with keys and see how closely the software agrees;
Results shows the outcome of the check, how much each number moves if the maze outline is
3 pixels off, and a methods paragraph written from the run records; an analysis can be run
again from its run record and gives identical numbers. **Nobody has yet done the check or the
scoring by hand on a real video**: every number below about them comes from scripted answers or
synthetic videos. Still open from before: the body centre across two floor colours (gap 1) and
the sensitivity to the arena fit (gap 2, now shown to the user). Nothing has been published; the
repository is local only.

## What exists and how well it works

Every number below was produced in the session that added it; rows marked *(session 3)* were measured on 2026-11-13 in the third session, and the harness, the three plus-maze videos and the packaged build were all run again then with unchanged results. "Synthetic" means videos drawn by our own
generator with exact answers; such numbers show the code does what was intended, not that it
works on animals. "Real" means recordings of real mice.

| What | Evidence | Kind |
|---|---|---|
| Video reading with exact timestamps | Every frame of the nine sample videos decodes once in order; 1,800 random seeks (200 per video) each returned exactly the requested frame. Dropped frames measured: Y-maze videos lose 2.8–3.2% of their time, two tail-suspension videos 0.8%, plus-maze none. | Real |
| Track file format | Round trip exact. A file written by the current code passes the `movement` package's own check and its velocity function runs on it (movement 0.18.0, in a separate environment; the automated test for this is skipped unless `movement` is installed). Files written before this session still load. | Test, run by hand |
| Project database and job queue | 26 tests incl. four processes claiming 60 jobs with none lost or doubled, resume after a simulated crash, and a worker that lost its job being refused when it reports late. Not yet used by any other code. | Test |
| Fast tracker, standard conditions | Body centre median error 0.8–1.1 mm, nose 3–4 mm, heading 1.0–1.5°, head and tail never confused, animal found in 100% of frames; 13, 13 and 12 of 13 acceptance bars met on the 12-second open field, plus maze and Y-maze (the Y-maze misses the distance bar by a hair: ratio 1.020 against a limit of 1.02). The bars now include zone times and entries, and a value the tracker does not report counts as a failure. | Synthetic |
| Fast tracker, hard conditions | 12-second videos. Position handled (about 1 mm error, 100% found): animal resting 70% of the video in one place, dropped frames, reflection, lighting drift, sensor noise, uneven light, glare, light animal on dark floor. But distance for a resting animal is over-credited under uneven light, glare and shadow (10, 7 and 17 cm per minute against a bar of 1) and under-credited behind an occluder (-30 cm per minute). Partly handled: dark animal on dark floor (98.9% found but 49% of frames marked doubtful, centre error 4.2 mm), shadow (3.5 mm), partial occlusion. | Synthetic |
| Nose, tail base, heading from the outline | 570 human-labelled frames, each analysed alone: nose median 3.3% of body length (about 3 mm), 90th percentile 9.4%; heading 2.3°; head and tail confused in 1.9% of frames (0.9% on the three recordings whose failures were never inspected). | Real |
| Plus-maze measures | Match hand-calculated answers (15 tests); the reviewer's own point-in-polygon code gave the same zone times to four decimals. | Test |
| Zone times and entries after tracking, full 5-minute synthetic plus mazes | Three videos, each compared with the same measures computed from the true positions: an animal moving between open and closed arms, an animal that settles in one closed arm for 93% of the test, and a dark animal with a long rest. In all three the animal is found in 100% of frames, the worst zone time is off by 0.14%, 0.08% and 0.01% of the test, and all entries (18, 4, 7) are right. Before this session's fix the two resting animals were found in 5% and 6% of frames. **Not met:** median centre error is 2.9 and 2.6 mm on the first two (bar 2 mm; 0.8 mm on 12-second videos), and on the dark animal 14.7 mm with head and tail the wrong way round in 94% of frames while it rests across two floor colours (gap 1). | Synthetic |
| The owner's three plus-maze videos | Animal found in 99.6–100% of the 5-minute window; the arm placing the mouse is detected and the trial start set automatically (4.5–6.3 s). Zone assignment agreed with a blind labeller on **104 of 104** frames the labeller could judge; the labeller called a further 76 frames "on a line", which are not scored, and those are the frames where gap 1 applies. The labeller was an AI model looking at still frames, not a person. Rerun after this session's tracker fix: every measure within 0.05 s and 0.2 cm of before, entries identical. The milestone 1 reviewer recomputed open, closed and centre time, both entry counts and the latency for the first video with its own code from the raw track file: all equal. No position is reported in the first 3 s of any of the three videos, when the maze is empty (0 of 90 frames each). | Real |
| Memory | Peak 340 MB while analysing one 5.5-minute 1280×720 video, reached while the empty arena is learned and flat from 10% of the run to the end. A one-hour video has not been measured (target: under 500 MB at 1080p). | Real, one run |
| Speed | On one 1280×720 plus-maze video (331 s, 9,943 frames), machine otherwise idle, measured once each on the final tracker: **4.8× real time (144 frames/s) with the whole program confined to one processor core**; 4.3× when left free to use all cores, which is slower and not yet explained. The target is 5× on one core. | Real |
| The application (guided plus-maze flow) | Driven by a script through every step on the owner's first plus-maze video, really tracking it, in light and dark themes; I looked at every screen (`eval/out/app_screens/`, made by `eval/tools/app_screens.py`). The numbers on its Results screen equal the command-line results. 27 automated tests. Nobody has used it by hand yet; no person other than its authors has seen it. | Real video, scripted |
| Self-contained Windows build | `dist/Vole/Vole.exe` and a 121 MB zip (314 MB unpacked: OpenCV 111 MB, Qt 74 MB, FFmpeg 64 MB). Started on this machine without using the project's Python: first window after 2.8 s on the first start and 1.6–1.7 s on the next two (target 2 s); 134 MB of memory when idle. Its built-in self-check analysed the first plus-maze video in a worker process and wrote all files; the 15 measures equal the stored results exactly. Not tried on a second computer. Not a setup program yet (no installer tool is on this machine). | Real, this machine |
| Corrections *(session 3)* | A list of fixes ("body centre is here on this frame", "not visible from here to there", "straight line between these two frames") applied to a copy of the tracker's output. 10 tests: the tracker's arrays are byte-identical afterwards, undo is exact, interpolation is linear in time across a dropped frame, a fix moves the measures it should. The reviewer tried to break these with its own code and could not. | Test |
| The two-minute check *(session 3)* | 20 frames drawn evenly over the analysis window plus up to 10 the tracker doubted, shown without marks; the summary (median and largest distance, same-zone count, animal missed, animal reported where none) matches hand calculation in 7 tests and in the reviewer's own recomputation. On the owner's first plus-maze video, driven by a script that clicks 0.4 cm from the tracker's own position, the screens report 0.40 cm, as they should. **No person has done the check yet, so there is still no human-measured error on the owner's videos.** | Test; scripted on real video |
| Agreement statistics *(session 3)* | Intraclass correlation reproduces Shrout & Fleiss 1979 (0.17, 0.29, 0.71); Bland-Altman reproduces the 1986 paper's example (bias -2.1, SD 38.8, limits -79.7 and 75.5); Cohen's kappa, time-weighted agreement and event precision/recall match hand calculation (10 tests). The reviewer's own numpy code agreed to 1e-14 on random data. | Published examples; test |
| Scoring by hand *(session 3)* | A window that plays the video at 0.5-4x and takes O / C / X key presses; the result is compared with the software's zones over the stretch that was scored: seconds per zone, entries, share of time in agreement, kappa. 16 tests on synthetic video. Not tried by a person. | Test |
| Reproducibility *(session 3)* | An analysis run again from its stored run record (read back from the JSON file) gives identical positions, frame states and measures: on an 8-second synthetic video in the tests, and on the owner's first plus-maze video (9,943 frames, 16 measures, none different; 62 s). Corrections in the record are reproduced too. A record made from uncommitted code says so in its revision and cannot be tied to exact code. | Test; real, one video |
| Methods text *(session 3)* | A paragraph written from the run records: version, how the animal was found, scale, window, zone rule, distance rule, share of the window with a position, corrections, the check. Every statement is read from the record; the reviewer read it as a journal reviewer would and two overstatements were corrected. | Test; read |
| Doubtful frames on real video *(session 3)* | The tracker marks 0.7%, 1.2% and 0.04% of the analysis window of the owner's three videos as worth a look (cap: 5%). Whether those frames are where the errors are can only be shown by a person doing the check. On synthetic standard videos 0-1.9% is marked. | Real; synthetic |
| Pose mode feasibility | A 4.5 M-parameter network on a 256×256 crop: 52 frames/s on one CPU thread (194 with default threads); usable model from 100 labels in 2.7 min (pretrained start) or 5.7 min (from scratch) without a GPU; error 3.0–3.7 px on two held-out mice against DeepLabCut's published 3.09 px. Pretrained weights were not needed. The general-model question is untouched. | Real |

Results for the owner's plus-maze videos (5 minutes from trial start, default entry rule;
distances assume 30 cm arms, which the owner has not confirmed):

| Animal | Open arms | Closed arms | Centre | Open / closed entries | Open-arm time, % of arm time | Distance |
|---|---|---|---|---|---|---|
| MIR369 | 16.3 s | 208.7 s | 75.0 s | 4 / 13 | 7.2% | 790 cm |
| MIR370 | 29.3 s | 222.5 s | 47.0 s | 4 / 8 | 11.6% | 703 cm |
| MIR372 | 2.8 s | 261.4 s | 35.7 s | 1 / 6 | 1.1% | 593 cm |

The entry rule changes the entry counts roughly fourfold on these videos: body centre with no
entry depth gives 17, 14 and 11 open-arm entries; the default (2 cm depth) gives 4, 4 and 1;
"80% of the body in the arm" gives 3, 3 and 1.

## Known gaps (each is recorded in the harness, so progress will show)

1. **Body centre across two floor colours.** When the animal stands across a light and a dark
   floor (centre square and closed arm), its outline is too tight on the dark side and the body
   centre shifts towards the light floor, by up to about 1 cm on the owner's videos. Centre time
   and closed-arm time are affected; entries less so because of the 2 cm entry depth. A fix that
   worked on every synthetic video made real frames worse and was withdrawn. It needs real
   frames marked by a person. See `docs/notes/two-coloured-floors-shift-the-body-centre.md`.
2. **The arena fit moves the numbers.** Shifting the plus-maze template by 3 pixels (0.3 cm)
   changes open-arm entries by one (of 4) on two of the owner's three videos, open-arm time by
   up to 2.6 s and centre time by up to 5 s; making the arms 4 pixels narrower changes open-arm
   time from 16.3 to 21.2 s on one. Where the arms end makes no difference. The Results step
   now shows this for every video (for the first video, with the outline moved 3 pixels each
   way: open-arm time 15.7-18.0 s around 16.3; centre 71.8-75.0 s; open-arm entries 3-5). See `docs/notes/arena-fit-moves-plus-maze-numbers.md`.
2b. **Head and tail on real frames** are the wrong way round in 1.9% of single frames, against a
   bar of 0.5%. The tracker's whole-video pass, which should fix most of these, has not been
   measured on real video (it needs labelled consecutive frames, which we do not have yet).
3. **Implant cable.** The cable is taken for the tail in 17–29% of frames of the cable scenario.
   The body centre is unaffected (0.4 mm). See `docs/notes/cable-is-not-yet-told-from-tail.md`.
4. **Hand at the arena edge.** 16 frames of the hand scenario still give a position where
   there is no animal. On the real videos the gloved hand was handled correctly.
5. **Very low contrast** (animal 5 grey levels from the floor): found in only 43% of frames.
6. **Too many doubtful frames in dark-on-dark** (49% on the 12-second synthetic video; the
   5-minute dark-animal video has 5.7%), related to gap 1.
7. **Speed on one core is 4.8× real time**, under the 5× target (not measured again in session
   3). In session 3, with other work running on the machine, the three videos took 5.4-5.7×
   with all cores free and the packaged build's self-check took 60.5 s (5.5×; it was 95 s
   before, not explained).
8. **Distance for a resting animal** is wrong under uneven light, glare, shadow and occlusion.
9. **An animal in one spot for more than about 98% of the video** is still lost (reported as
   not found). See `docs/notes/resting-animal-and-the-learned-background.md`.

In the application:
- **Milestone 2 parts with no screen yet:** marking the animal by hand on every Nth frame
  (the library does it: `corrections.manual_tracks`, `Session.set_manual_tracks`); intraclass
  correlation and Bland-Altman limits across several hand-scored videos (the library computes
  them; the screen shows per-video agreement and kappa only); re-tracking a stretch with other
  settings. Swapping two animals belongs to milestone 6.
- The comparison of a hand scoring with the software is not strictly like with like: the
  software counts a change of zone once the body centre is 2 cm into the next zone, a person
  presses when the animal visibly crosses, so agreement near crossings is lowered by design.
  Key presses are stamped with the playback clock, not with the frame on screen.
- There is no list of the corrections made, only their number, Undo, Redo and "Take back all".
  The "Fix the tracking" card sits below the trial-start card and needs scrolling at the
  smallest window size; the marked stretch on the timeline is faint.
- A second check ("Check again") draws new frames, but the user may still remember the video.
- Check tracking cannot be cancelled while it runs (several seconds).
- A worker that crashes is reported and the other videos continue, but a worker that hangs
  (for example on a damaged file) is only stopped by Cancel; there is no time limit.
- Changing the videos, the arena or the tracking settings clears all results, corrections and
  checks, and every video has to be run again.
- The arena can only be fitted by dragging (plus save and load); no number fields.
- Once, during the automated tests of session 2, Windows reported memory corruption while a
  video frame was being decoded in the background as the theme changed. It has not recurred.
- The project database and job queue are still not used: the application keeps a session in
  memory and writes result files beside the videos. **Closing it loses the session, including
  corrections and checks** (whatever was exported remains).

## What has not been started

- A setup program (the build is a folder and a zip), code signing, macOS and Linux builds.
- The four-corner fit for a camera that is not overhead; the arena editor for other assays.
- Using the project database from the application (planned with batch runs, milestone 3).
- Milestones 3–7, and the milestone 2 parts listed above.

## Next steps, in order

1. **The owner (or anyone in the lab) does the two-minute check on the three plus-maze videos**
   and, if possible, scores one by hand with the keys. That gives the first human-measured
   error on real video, and the clicks (`<video>_check.json`) are the marked frames that gap 1
   has been waiting for. Until then "validated" is untested by a person.
2. **Finish milestone 2:** a screen for marking the animal on every Nth frame; agreement across
   several hand-scored videos (intraclass correlation, Bland-Altman) on screen; a list of
   corrections; stamp key presses with the frame on screen; say on the scoring comparison that
   the software's entries lag a visible crossing by the entry depth.
3. **Milestone 3** (`docs/DESIGN.md` section 13): batch runs on the project database (which
   also makes corrections and checks survive closing the application), Y-maze, tail suspension.
4. Left over from milestone 1, in this order: a time limit for a hung worker; cancel for Check
   tracking; keep results when only the trial start or the entry rule changes (corrections
   already survive that); speed to 5× on one core; measure memory on a one-hour video; a real
   setup program once the owner agrees to a tool for it; try the packaged build on a second
   computer.
5. Milestone 1 proofs still missing: agreement with a person's scoring of the plus-maze videos
   (needs the owner's manual scores, or step 1 above); the "on a line" frames of the blind
   check remain unjudged.

## What the milestone 0 review found (2026-11-13)

Verdict: pass with fixes. The reviewer reran the tests and the harness, checked three sample
videos frame by frame with its own code (timestamps identical to ffprobe; 126 seeks all exact;
dropped-frame counts as stated), and recomputed centre error and zone times by hand; all matched.

Fixed in this session:
- Track files used dimension names that the current `movement` package no longer accepts. They
  now use the current names (file format 2); older files still load.
- A harness bar was silently skipped when the tracker did not report the value it checks, and
  frames a tracker did not return were not counted as misses. Both now fail the bar.
- The bar on distance credited to a resting animal only caught too much, not too little. It is
  now two-sided.
- A job-queue worker that had lost its job to another worker could still overwrite the result.
  It is now refused. A job and its results can be stored in one step.
- Inconsistent figures in the two feasibility reports and one line of the design were corrected
  or marked. This file had called glare, uneven light and shadow "handled" without mentioning
  their resting-distance errors; that is now stated.

Not fixed, still open:
- The project database uses a mode (WAL) that is unsafe on network or cloud-synced folders,
  where lab data often lives; it should detect this and warn. One shared database connection
  will also not survive the interface using threads. Both matter when the interface arrives.
- The pose feasibility numbers cannot be rechecked: their raw outputs were never stored in the
  repository. The nose report's table of working sizes has no stored result either.
- The three open-field recordings kept as an untouched check influenced one tuning choice
  through their summary figures, so they are no longer fully untouched.
- The harness tells the tracker the animal's exact length; a 30–40% error in that length
  changed centre error from 0.8 to at most 1.1 mm in the reviewer's test, so this is minor.
- The seek test in the test suite compares the reader with itself; the reviewer's independent
  check passed, but that check is not part of the automated tests.

## What the milestone 1 review found (2026-11-13)

Verdict: pass with fixes. The reviewer reran the tests and the five-minute harness suite (same
numbers as above), recomputed the plus-maze measures of one real video with its own code (all
equal), re-ran the application through every step on the real video (finished without error,
same numbers as the command line), and read the interface code against eight specific claims
(time from timestamps, no marker on not-found frames, the 5% warning, empty cells for missing
values, re-measuring after moving the trial start, a complete run record, no Qt in the core,
crashed workers reported): all held on reading.

Acted on: the Arena step's text contradicted the fit used for the validated results and now
says what matters (the centre square's edges); the sensitivity of the results to the arena fit
was measured (gap 2); the repeated unit in the wide table's column titles is fixed; the "no
animal" check on the empty seconds of the real videos was counted (zero positions); peak memory
was measured.

One finding was wrong and is recorded so it is not repeated: the reviewer attributed a
difference between two result sets to the length of the closed arms. The older set had been
made with a tracker change that was later withdrawn; arm length changes nothing (measured).

Still open from the review: no time limit for a hung worker; no setup program; the proofs listed
under "Next steps" item 3; nobody other than the authors has used the application by hand.

## What the milestone 2 review found (2026-11-13)

Verdict: pass with fixes. The reviewer (fresh context, Sonnet at medium effort) reran the tests
and the lint, recomputed the agreement statistics with its own code (all equal, published
examples confirmed), tried to make corrections alter the tracker's output or undo inexactly (it
could not), recomputed a check summary by hand (equal), reran an analysis from a JSON run record
on its own synthetic video (identical), and read the screens from screenshots.

Acted on:
- The check overclaimed. A clean result said "nothing stands in the way of using the results";
  twenty frames miss a fault in 10% of the video about one time in eight. The screen and the
  methods text now say the check shows the typical error and cannot rule out rare or local
  failures.
- "Check again" asked the same frames again; it now draws new ones and the summary records the
  attempt.
- A frame on which only the nose was corrected counted as "found" although its body centre was
  unknown; the share of the window with a position now comes from the body centre itself.
- The methods text called the background model "the empty apparatus" (it is estimated from the
  video with the animal in it) and lacked the picture size and how the zones were placed.
- Sentences that mixed "19 frames" and "1 of 20" without saying which were which.

Not acted on, still open: the items under "In the application" above (like-with-like scoring,
no list of corrections, statistics not on screen); the run record of an analysis made from
uncommitted code cannot identify that code; the methods text does not state the tracker's
measured accuracy or the known body-centre bias (it should once a person's check exists).

The reviewer did not use the application by hand and did not make a separate pass for what the
brief promises beyond the list the authors gave it.

## Waiting on the owner (from `docs/DESIGN.md` section 16)

0. **New, and the most useful thing now:** ten minutes with the application on the three
   plus-maze videos, doing the Validate step by hand (see "Next steps" item 1).

1. Manual scores or EthoVision/ANY-maze output for the sample videos. Without them, agreement
   with human scoring cannot be reported.
2. Real dimensions of the plus maze, Y-maze and tail-suspension box. Distances for the
   plus-maze videos currently assume 30 cm arms.
3. A hosted repository (private is fine). Until then only Windows is tested.
4. Licence: proceeding with BSD-3-Clause unless told otherwise; own FFmpeg build before any
   public release is recommended but not decided.
5. Scope: assuming mice and rats, recorded video only.

## How this session worked, for whoever continues

- Session 3 cost: the main session is the expensive part, not the subagents. Reading the
  status, design, notes and core code and writing the core modules took a third of the
  five-hour allowance in about a quarter of an hour of wall time; the two screen builders (Opus
  and Sonnet at medium effort, 214k and 102k tokens) and the reviewer (Sonnet, 147k) together
  took about as much again. Next time: read less of the code up front, batch edits into patch
  scripts, and let subagents and background runs work while the main session waits.
- Giving the screen builder a finished, tested session interface (and a test file showing how
  it behaves) worked well: it returned with everything passing and four useful findings about
  that interface. The reviewer found real overclaims that tests could not have found.

- Cost, as a share of one five-hour allowance: the independent review of milestone 0 (Opus,
  medium effort) about a sixth; building the interface (Opus, medium effort, 140 tool calls)
  about a quarter. Check the allowance before starting either.
- A change to the silhouette step improved every synthetic number and made the real-frame nose
  test much worse (90th-percentile nose error 9% → 31% of body length). It was caught only
  because the real-frame test was run before committing. Keep doing that.
- Subagents (Opus or Sonnet at medium effort, as the owner asked) built the synthetic
  generator, the project database, the pose feasibility test and the blind labelling. Each was
  verified by running its tests and looking at its output. Usage limits interrupted them several
  times; an interrupted agent can leave a report with unfilled placeholders, so check before
  relying on one.
- The harness and the real labelled frames were both needed. Two changes that improved the
  synthetic numbers made real frames worse, and only the real-frame check showed it.
