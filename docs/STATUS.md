# Where the project stands

Last updated: 2026-12-23, the third review's faults fixed (`docs/REVIEW-3.md` section 9; see Next steps). Before it, 2026-12-06, thirty-sixth working session (disk space: `eval/data`, `eval/out`, `eval/envs` moved to the data disk D: behind links at their old paths, 115.6 GB, nothing in the code changed, `docs/DISK-PLAN.md`; before that the thirty-fifth: release 0.1.2 published; home-cage files tracked several at once; the outline step twice as fast with identical tracks; home-cage mode run on real infrared and visible home-cage videos, VALIDATION 18e; published: https://github.com/Raul-Portugal/vole, pre-release v0.1.2, 2026-12-06). Read this first when resuming.
The contract is `docs/DESIGN.md`; the owner's brief is `docs/BRIEF.md`.

## In one paragraph

The design is approved. Milestone 0 (foundations) is **closed**. Milestone 1 (elevated plus
maze end to end) is **built and reviewed (pass with fixes)**. Milestone 2 (trust and review) is
**built and reviewed, complete on screen except for re-tracking a stretch**. Milestone 3 (batch,
Y-maze, tail suspension) is **closed** (session 7: reviewed, pass with fixes, acted on; harness
run and recorded; the packaged build rebuilt and its self-check passed). What it delivered: batch runs are in the application
(the Run step queues its videos in the results folder, so pausing, closing the window or a crash
loses nothing; a folder of videos, animal and group per video, a camera-moved check, a results
gallery worst first and a group table); the Y-maze has a default entry rule chosen without a
person's scoring, because the owner will not supply one for now (85% of the body in the arm,
ANY-maze's convention and the closest of the rules to a blind close-up check; still labelled
"not checked against a person" on screen); tail suspension works **in the application too**
(compartments to drag, each mouse with its own start and its own results, a timeline per mouse
on Review), immobility agreeing with a blind AI labelling on 85-90% of 4-second moments
(threshold chosen on the other videos). The hand-score proof of milestone 3 rests on AI blind
labels, the fallback the design allows, not on a person. **Milestone 4 is closed** (session 12: independent review, pass with fixes,
acted on; the exceptions to its proof are listed under "Milestone 4 closed" below). Built in sessions 7-11:
the open field, elevated zero maze and light/dark box are **in the application** (every step, on
drawn videos) and pass the harness on full-length drawn videos. The open field has now been run on
**20 real videos** (Sturman et al. 2020) and the plus maze on their **24**, against the DeepLabCut
tracking Sturman's lab trained on those set-ups: body centres a median 0.5 and 0.4 cm apart, centre
time within 3.8 s on average (r = 0.998), closed-arm entries within 0.3. Getting there needed a tracker
fix: reflections in glossy walls had been taken for a hand (mouse found in 9% of an open field, now
99%). The light/dark box was run on its first real video in session 9 (OpenBehavior, four boxes in one
320 x 180 picture): right compartment at 97% of 149 clearly placed moments against blind AI labels;
in one box the tracker stayed on a fold of the dark floor cloth while the mouse was elsewhere. Fixed in
session 10: 98.7% (147 of 149), every other real and synthetic result unchanged. The zero maze is still untested on a real video. Forced swim is in the application (session 9) and is the project's **first comparison of immobility with
people**: on 10 Sturman et al. (2020) videos scored by four people, the software agrees with the
people's majority on 92.6% of seconds, each person with the other three on 89.2%. Nobody has yet
done the check or the scoring by hand on one of the owner's videos. Since session 10 forced swim and
tail suspension also export the last 4 minutes (many labs score only those): on Sturman's swim videos
15.8 s from the people's mean on average there, each person 24.9 s from the other three. Still open from before: the body
centre across two floor colours (gap 1) and the sensitivity to the arena fit (gap 2). **Freezing was
checked against a person for the first time in session 14** (BehaviorDEPOT's two scored demo videos): the
provisional rule found no freezing at all on real video; the new rule (frames 0.2 s apart, threshold 0.9)
agrees with the person on 85-88% of seconds with the threshold chosen on the other video. **Milestone 6 (animals sharing an arena) was built in session 16**: two to four mice followed together, every contact after which names may be exchanged listed for review (none missed on drawn videos, but over half listed for climbing mice and groups), social measures with and without the names; see its section. **Session 17** checked it on a real 7-minute video of three black mice with a person's names (UDMT): the tracker had left 16 name changes unlisted; fixed (mice lost together, or one coming back where another was, are now contacts): none unlisted, but 70% of contacts listed. It also added learned identity (idtracker.ai's method, on a GPU when there is one), which may decide contacts only after passing an exam it was not trained on; and a faint shadow taken for a mouse was fixed (found on a second UDMT video, of five mice): on the three mice **8 of 117 contacts listed instead of 70%, the look passing both exams, still none of the person's name changes unlisted** (rules partly set on that video); on five mice the look learned nothing usable, 57% listed, none unlisted. **Session 18**
made **a black and a white mouse together** trackable (the usual resident-intruder pairing; before, Vole looked only for
animals darker, or only lighter, than the floor): on four clips from another lab with a person's names on every frame
(DAMM, CC BY 4.0) mice found 75-94%, names right 73-90%, no name change unlisted, contacts decided by coat colour. It
also reran the learned-identity checks on the current tracker: unchanged on drawn mice, and on the processor alone
UDMT's three mice now have 19 of 117 contacts listed (16%), none unlisted. The repository and its pre-releases have been public since session 29.

## Where the bulky data lives (session 36)

`eval/data` (datasets, 60.8 GB), `eval/out` (outputs, 42.8 GB) and `eval/envs` (DeepLabCut, SLEAP, keypoint-MoSeq,
12.0 GB) are on the data disk, `D:/vole-data/repo/`, behind Windows junctions at their old paths. With the disk
connected nothing changes; without it the application, unit tests and sample tests run, data tests skip, and
validation tools say a file is missing. `eval/tools/data_links.py status|link`; never `git clean -x`. Safety copy of
what cannot be downloaded again in `D:/vole-data/backup-2026-12-06/`. The moved data has one copy (on D:). The project
folder on C: is now about 9 GB. The owner's own video folder (the three social videos, three May tail-suspension
videos, the social comparison's report and overlay videos) is in `D:/vole-data/owner-videos/` (its only copy; the
plus-maze, Y-maze and tail-suspension samples there are identical to `20261012/`). Plan and record: `docs/DISK-PLAN.md`.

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
| Memory | Peak 340 MB while analysing one 5.5-minute 1280×720 video. **One hour at 1080p (session 11): peak 488 MB** (target under 500 MB), the same as on a 10-second clip of it: memory does not grow with the video's length (learning the empty arena from 100 frames is the peak). That hour took 19.4 min to track (3.1× real time, before the thread fix below), the longest silence between progress reports was 8.8 s (the application stops a worker silent for 10 minutes), files 25 MB, measuring again in the window 3.1 s. Test video made by repeating the first plus-maze video, enlarged (`eval/tools/long_video.py`, `eval/tools/long_run.py`). | Real video repeated, one run |
| Speed | On one 1280×720 plus-maze video (331 s, 9,943 frames), machine otherwise idle: **5.6× real time with the program free to use the cores (session 11; it was 3.4×)**, 4.6× confined to one core (target 5× on one core: not met). The slower result with all cores free was OpenCV's own threads, one per logical core (16 here): capped at 4 per tracking process (`vole.tracking.limit_opencv_threads`) it ran at 5.35× in the experiment, 2 threads 4.9-5.1×, 1 thread 4.3-4.7×, 8 threads 3.65×; tracks identical frame by frame with 16 and 4 threads (second plus-maze video). The application runs up to 4 videos at once, so 4 threads each fill the cores. Several videos at once were not timed again. | Real, one run each |
| The application (guided plus-maze flow) | Driven by a script through every step on the owner's first plus-maze video, really tracking it, in light and dark themes; I looked at every screen (`eval/out/app_screens/`, made by `eval/tools/app_screens.py`). The numbers on its Results screen equal the command-line results. 27 automated tests. Nobody has used it by hand yet; no person other than its authors has seen it. | Real video, scripted |
| Self-contained Windows build | `dist/Vole/Vole.exe` and a 121 MB zip (314 MB unpacked: OpenCV 111 MB, Qt 74 MB, FFmpeg 64 MB). Started on this machine without using the project's Python: first window after 2.8 s on the first start and 1.6–1.7 s on the next two (target 2 s); 134 MB of memory when idle. Its built-in self-check analysed the first plus-maze video in a worker process and wrote all files; the 15 measures equal the stored results exactly. Not tried on a second computer. Not a setup program yet (no installer tool is on this machine). | Real, this machine |
| Corrections *(session 3)* | A list of fixes ("body centre is here on this frame", "not visible from here to there", "straight line between these two frames") applied to a copy of the tracker's output. 10 tests: the tracker's arrays are byte-identical afterwards, undo is exact, interpolation is linear in time across a dropped frame, a fix moves the measures it should. The reviewer tried to break these with its own code and could not. | Test |
| The two-minute check *(session 3)* | 20 frames drawn evenly over the analysis window plus up to 10 the tracker doubted, shown without marks; the summary (median and largest distance, same-zone count, animal missed, animal reported where none) matches hand calculation in 7 tests and in the reviewer's own recomputation. On the owner's first plus-maze video, driven by a script that clicks 0.4 cm from the tracker's own position, the screens report 0.40 cm, as they should. **No person has done the check yet, so there is still no human-measured error on the owner's videos.** | Test; scripted on real video |
| Agreement statistics *(session 3)* | Intraclass correlation reproduces Shrout & Fleiss 1979 (0.17, 0.29, 0.71); Bland-Altman reproduces the 1986 paper's example (bias -2.1, SD 38.8, limits -79.7 and 75.5); Cohen's kappa, time-weighted agreement and event precision/recall match hand calculation (10 tests). The reviewer's own numpy code agreed to 1e-14 on random data. | Published examples; test |
| Scoring by hand *(session 3)* | A window that plays the video at 0.5-4x and takes O / C / X key presses; the result is compared with the software's zones over the stretch that was scored: seconds per zone, entries, share of time in agreement, kappa. 16 tests on synthetic video. Not tried by a person. | Test |
| Reproducibility *(session 3)* | An analysis run again from its stored run record (read back from the JSON file) gives identical positions, frame states and measures: on an 8-second synthetic video in the tests, and on the owner's first plus-maze video (9,943 frames, 16 measures, none different; 62 s). Corrections in the record are reproduced too. A record made from uncommitted code says so in its revision and cannot be tied to exact code. | Test; real, one video |
| Methods text *(session 3)* | A paragraph written from the run records: version, how the animal was found, scale, window, zone rule, distance rule, share of the window with a position, corrections, the check. Every statement is read from the record; the reviewer read it as a journal reviewer would and two overstatements were corrected. | Test; read |
| Doubtful frames on real video *(session 3)* | The tracker marks 0.7%, 1.2% and 0.04% of the analysis window of the owner's three videos as worth a look (cap: 5%). Whether those frames are where the errors are can only be shown by a person doing the check. On synthetic standard videos 0-1.9% is marked. | Real; synthetic |
| Corrections list and tracking by hand *(session 4)* | Review lists every correction in plain words; any one can be taken back unless a later one needs it (then the screen says so and nothing changes). A separate window shows frames every 0.5-5 s without marks, the user clicks the animal, and the distance between those marks and the tracking is reported. 17 tests incl. exact click-to-pixel mapping in a letterboxed window. Driven by script on the real plus-maze video; not tried by a person. | Test; scripted on real video |
| Agreement across hand-scored videos *(session 4)* | Results shows, per zone, time and entries by hand and by the software over all scored videos: intraclass correlation, mean difference, 95% limits of agreement; needs three videos; undefined values shown as a dash. Numbers equal the library's (9 tests). Key presses in the scoring window are stamped with the timestamp of the frame on screen (tested at all four speeds and paused). | Test |
| Y-maze measures *(session 4)* | Arm entries, alternations, alternation % under four conventions (usual, per entry, same-arm returns not counted, start arm counted), same-arm and alternate-arm returns, the order of arm entries as text, time per arm, distance. All match hand-worked answers on scripted paths (9 tests); the session 4 reviewer's own code, from the raw track files of the three real videos, gave identical entries, order and alternation: leaning into an arm is not an entry, leaving an arm by 2 cm and returning is, the window decides the start arm, fewer than three entries gives "not defined", not zero. | Test |
| Y-maze after tracking, 8-minute synthetic *(session 4)* | Two videos: the order of arm entries from tracking equals the order from the true positions in both (8 and 5 entries), animal found in 100% of frames, worst zone time off by 0.10% and 0.01% of the test. **Not met** on the first: median centre error 2.9 mm (bar 2 mm) and 2 of 12 zone entries differ (the order of arm entries is still right). The simulated animal changes arms far less than a real mouse (1-9 arm visits in 8 minutes over 25 seeds; the two seeds were picked for having most), so this is a weak test. | Synthetic |
| The owner's three Y-maze videos *(sessions 4-5)* | Trial start found automatically (4.9, 6.9, 7.4 s). Animal found in **100%** of the 8-minute window of all three since session 5 (was 96.0%, 98.3%, 98.4%); 2.9%, 1.4%, 1.6% marked doubtful, mostly frames at the end walls. Blind check, an AI model labelling one picture per second (480 per video) without seeing any tracking: the zone of the tracked body centre agreed on **1,368 of 1,391** pictures the labeller could judge (98.3% pooled, bar 98%; per video 99.1%, 98.2%, 97.7%, so the last video alone is under the bar); every disagreement is within 24 pixels (3 cm) of a zone edge. **The order of arm entries does not agree exactly**: labels and software differ by 5 entries in each video (of 36, 26 and 45 by the labels), and the alternation % that follows differs by 5 to 17 points in both directions. One picture per second cannot see a visit shorter than a second, so this does not yet say which is right. Results in `eval/results/ymaze_real/`. | Real |
| The application, Y-maze *(session 4)* | Driven by script through all eight steps on the owner's first Y-maze video, really tracking it; numbers on its Results screen equal the command-line run (41 entries, 64.1%). I looked at the Assay, Arena and Results screens; the builder looked at 14 screens in both themes. The plus-maze pass gave the same numbers as before the change. Nobody has used it by hand. | Real video, scripted |
| Batch runs, without screens *(session 5)* | `vole.batch` on the project database: a folder of videos queued with one arena and one assay (the same request is not queued twice), worker processes that take one video at a time, pause (the video in progress goes back to the queue), recovery after a crash or restart (a run silent for 2 minutes is queued again), plain-words failures that do not stop the others, a gallery worst first, and one group table (a row per video, then mean, SD and n per group). 7 tests on synthetic videos incl. two worker processes sharing a batch. On the owner's three Y-maze videos with two workers: 281 s, every number equal to the command-line tool's except one arm time 0.04 s apart (saving an arena rounds its corners by 0.004 px, which moved one frame across a line; the application's workers already use the rounded arena). **Not in the application yet.** | Test; real, one run |
| Camera-moved check *(session 5)* | Compares each video's median picture with the one the arena was drawn on, searching shifts up to about 64 px. Owner's videos: the three plus-maze and the three Y-maze videos each agree within 0.3 px; a plus-maze video against a Y-maze one is rejected; a synthetic copy shifted by (6, -4) px is found within 0.7 px. **Not reliable for tail suspension** (the mice never leave the picture). See `docs/notes/camera-check-needs-a-bounded-search.md`. | Real; test |
| Y-maze default entry rule *(session 6)* | 85% of the body outline in the arm (assay definition version 2; was the body centre 2 cm in). Chosen without a person's scoring: ANY-maze's published Y-maze convention; fewest differences from the session 5 close-up four-paw labels (13 over 100 labelled entries, against 18-20 for 1-4 cm depths; the reviewer recomputed all six totals); no more sensitive to the fit (outline moved 6 px: alternation ranges 11, 8, 5 points against 11, 8, 6). Same numbers on fresh tracks (found 100%) as on the older ones. Post hoc on three videos and one AI labeller each, so not distinguishable from the depths; the labels count more same-arm returns, so their alternation is lower (56, 52, 41% against 57, 71, 58%). | Real; AI labels |
| Batch runs in the application *(session 6)* | The Run step queues its videos in the results folder (`BatchRunner` on `vole.batch`): Pause keeps unfinished videos queued; Continue carries on, also after closing the window or a crash (a run silent for 60 s is taken up again); a video analysed before with identical settings and version is reused (only if its files are still there); waiting work with old settings is cancelled; a crashed or silent worker fails only its video; a video moved to another folder is followed. The session gains Add a folder, animal / group / treatment per video (saved), the camera check against the first video, a gallery worst first, and a group table (mean, SD n-1, n per group; empty cells, never zeros; the numbers on screen, corrections included). 24 tests; screens looked at in both themes; the reviewer reproduced two failures (deleted files, moved video), both fixed. Not tried by a person; a one-hour video and many videos at once not tried. | Test; scripted on real video |
| Tail suspension in the application *(session 6, late)* | All eight steps: the test and its immobility settings (measured again without tracking again), a compartments box to drag with a count (1-8), each mouse's outline on six frames, Run with the compartment tracker, Review with a timeline per mouse (found, immobile stretches, window, movement against the threshold) and the frame with the mice named and marked still or moving, a Validate step that says the check by hand is not there yet, Results with a column per mouse, and Export / group table with a row per mouse. Mouse names come from typed commas or the file name (TST_MIR357-360 gives MIR357-MIR360). The numbers on its Results screen equal the command-line run (MIR357 175.0 s immobile, 49.3%). 14 tests; every screen looked at in both themes on the owner's first video (real tracking, 212 s for the whole scripted pass). No corrections for tail suspension; not tried by a person. | Real video, scripted |
| Milestone 3 review fixes *(session 7)* | The batch database now stores every mouse of a tail-suspension video (it stored mouse 1 only), and its group summary has a row per mouse; a group or treatment list of the wrong length (3 groups for 2 mice) now gives no group and says why in the table, instead of one group named "a, b, c"; a tail-suspension run record can now be run again (each mouse identical, a start moved by hand kept); one start for all mice is refused. 4 tests added. | Test |
| Open field, zero maze, light/dark box in the application *(session 8)* | Arena step: four draggable floor corners (open field, light/dark box with a square handle on the wall between the compartments and a "dark side is the other one" button), a ring for the zero maze (outer and inner edge, squash for a slightly slanted camera, turn, which quarters are open); centre size for the open field (% of the floor); real size per test. Words, colours (exposed orange, sheltered blue), scoring keys (C/W, O/C, L/D), the entry-rule table and the "few pixels off" table per test; methods text says how the centre was laid out and how the covered compartment was counted; the open field's band is drawn as two squares. Driven through all eight steps on drawn videos (`eval/tools/app_screens.py --maze new`, pictures looked at). 26 tests. Results carry a warning that the test has not been run on a real recording. | Test, screens |
| Open field, zero maze, light/dark box on full-length drawn videos *(session 8)* | Tracker against truth, same zone rule: open field 10 min, every bar met (centre entries 64 of 64, centre time 189.1 against 188.9 s); zero maze 5 min, entries exact (49 of 49), worst quarter time 0.96% of the test (bar 1%), but the 95th-percentile body-centre error is 10.02% of a body length (bar: at most 10%; cause not looked at yet); light/dark box with a covered dark side, entries exact (20 of 20), dark time 97.5 against 96.8 s. Total distance cannot be measured under a lid (0.89 of truth; the assay reports distance in the light only). | Synthetic |
| Open field and plus maze against DeepLabCut *(session 8)* | Sturman et al. 2020 videos (20 open field, four fisheye cameras, 10 min; 24 plus maze, 10 min), each against the DeepLabCut tracking published with them (`github.com/ETHZ-INS/DLCAnalyzer`, trained on these set-ups; a strong independent reference, not ground truth). The arena is built from DeepLabCut's own arena points; measures from both tracks go through Vole's same code and window. **Open field:** body centres a median 0.51 cm apart (95th percentile at most 1.15 cm on every video); Vole finds the mouse in 99.3-99.7% of each test; same zone 98.6% of the time; centre time +3.4 s on average (mean absolute 3.8 s, largest 10.8 s, r = 0.998), centre entries mean absolute difference 0.9 (r = 0.992), near-wall time -4.7 s, distance 5% lower than DeepLabCut's (r = 0.987). **Plus maze** (30 cm arms assumed): 0.40 cm median apart; found 92.7-100%; same zone 95.5%; closed-arm entries mean absolute 0.29 (r = 0.996), open-arm entries 1.4 fewer on average (r = 0.981), open-arm time 6.3 s less (of 110 s; r = 0.998), distance 8% lower (r = 0.999). Which of the two is nearer the truth for distance or open-arm time is not known: DeepLabCut's point jitters more than an outline's centre (more path), and the two place the body centre differently near an arm's edge. Results in `eval/results/sturman_dlc/`. | Real, against another tracker |
| Forced swim against people *(session 8)* | Sturman et al. 2020 videos (top view, one beaker), the compartment tracker of tail suspension with one compartment, immobility from the share of the outline changing per second. 10 videos, 4 people's floating labels; a person whose marks do not span the 6 minutes (missing end mark, 2 cases) is left out of that video. Threshold chosen with each video left out (1.75 or 2.0; 1.75 over all ten): floating time off from the people's mean by 20.1 s on average (largest 36 s, mean bias -0.1 s, r = 0.94); one person is off from the other three's mean by 29.0 s on average (largest 91 s). Seconds agreeing with the majority: software 92.6%, each person against the other three 89.2% (the software's majority is of four people, a person's of three). Animal found in 100% of every window. Tracking ~20 s per 6-minute video. Headless only (`forced_swim` definition, threshold 1.75); results in `eval/results/fst_sturman/`. | Real, people |
| Open field, zero maze, light/dark box *(session 7, milestone 4)* | Arenas: open field and light/dark box from the four floor corners (zones laid out on the real floor through the perspective, so "centre = half the floor" is half the real floor); zero maze as four quarters of a ring. Definitions with cited plain-language measures: open field (10 min; centre time and %, centre entries, latency, thigmotaxis time %, distance in centre and near the walls; centre half the floor area by default, a quarter selectable, stored with the arena), zero maze (5 min; open time %, entries, latency), light/dark box (5 min; time in light %, transitions, latency to dark; time out of sight counts as dark only when the animal vanished and reappeared within 3 cm of the dark side). 13 tests against hand-worked scripted paths. In the application since session 8; on real and drawn videos see the rows for sessions 8-10. | Test |
| Tail suspension, the measure *(session 6)* | `vole.tracking.compartments`: one mouse per compartment (pixels under half the brightness of the learned empty compartment, brightness = largest colour value so the red tape is background), its own start (present 5 s without a break: 8-42 s on the owner's videos, so windows are 318-355 s, not 360), and the share of its outline changing per frame (a track signal). Immobility: under 3.5 body areas per second averaged over 1 s, stretches of at least 1 s. Blind check, 179 random 4-second strips of single mice, no tracking shown, one AI labeller per video: threshold chosen on two videos and tested on the third, agreement 86.4%, 90.0%, 85.0% (kappa 0.73, 0.80, 0.70). Results: found in 97.9-100% of each window, immobile 44-63%. A drawn test video and 7 tests. About 2.8x real time (once, other work running). | Real; AI labels |
| Leaving a false spot behind *(session 10)* | The tracker follows the region nearest the animal's last position; when the animal walked off a spot the learned background got wrong (a fold of floor cloth that changed mid-test), it stayed on the spot. Now, if the followed region has stayed within 0.1 body lengths for 1 s while a region at least twice as strong moved continuously elsewhere, it takes that one. Light/dark box A: time on the false spot 101 s -> 22 s (what remains is the mouse resting there), blind agreement 35 -> 38 of 39, light time 21.8% -> 34.3%; all four boxes 147 of 149. Unchanged to the last digit: harness `single` and `assay`, the real-frame nose test (162 numbers), the owner's plus-maze (81 measures) and Y-maze videos (162 values), Sturman open field (481) and plus maze (624) against DeepLabCut. 5 unit tests. | Real; AI labels |
| Last 4 minutes of forced swim and tail suspension *(session 10)* | Immobility measures can start later in the window (`from_s`); both definitions (version 2) export time and % immobile from 2 minutes after the window opens beside the whole window. Forced swim, Sturman's 10 videos, threshold chosen on the others: 15.8 s from the four people's mean on average (mean +2.6 s, largest 33.6 s, r = 0.944), 90.8% of seconds agree with the majority; each person is 24.9 s from the other three. Owner's tail-suspension mice: 55-90% immobile in the last 4 minutes (45-63% over the whole window); every earlier number identical. 2 tests. | Real, people; test |
| Water maze *(session 10)* | Arena: a round pool from its centre, edge and platform; quadrants a quarter of the pool each, the target centred on the platform (Maei et al. 2009); arenas can now have *layers*, further zones that overlap the main ones (the platform, a 20 cm zone round it, a 15 cm band along the wall). Measures (60 s window): escape latency (the trial's length if never reached), path length to the platform, distance, speed, mean and cumulative distance to the platform (Gallagher), time in each quadrant and % in the target, platform crossings, time near the platform and along the wall. 7 tests against a hand-worked scripted swim. In the application through every step (drawn and dragged pool and platform, cm fields; screens looked at). Drawn 60 s trials: found 100%, body centre 1.4 mm, quadrant entries 16 of 16, worst quadrant time 0.1 s; with a lamp reflected on the water 99.8% (was 50.5% before the fix in the next row). **Not run on a real recording.** | Test; synthetic |
| A flickering light is not a hand *(session 10)* | A region over 3 animals large no longer counts as a hand when an animal-sized region in the same frame is at least 3 times as strong (a reflection dimming on water: contrast 10-15 against the mouse's 86). Unchanged: harness on every earlier scenario, nose test, owner's plus-maze and Y-maze videos, Sturman against DeepLabCut; light/dark video box C found 95.3 -> 96.6%. `docs/notes/a-flickering-light-is-not-a-hand.md`. | Synthetic; real unchanged |
| The whole video on Validate, and the hand scoring exported *(session 11, asked by the owner)* | Validate has "Watch the whole video": the video plays (0.5-4x, frame by frame, or by clicking a strip) with the tracking drawn on it and the zone the software puts the animal in filled, by the test's zone rule (the same frame-by-frame zones the measures use, corrections included), its name beside the picture, and a strip of the software's zone over the whole video (paler where the animal was not found, the ends outside the window shaded). Once the video is scored by hand two more strips appear, your scoring and where the two differ, with Next / Previous difference (skipping those under 1 s, which crossings produce by design); the share of frames that differ equals the comparison's disagreement. It asks the user to score by hand before watching. Export now writes the hand scoring whenever there is one: `<video>_scored_by_hand.csv` (one row per visit), `scored_by_hand_measures.csv` (per video and zone: seconds, % of the scored stretch, entries and time to the first visit by hand, beside the software's over the same stretch), and two columns in the frame table (`zone_compared`, `zone_by_hand`). 3 tests; screens looked at on the owner's first plus-maze and Y-maze videos. Not for tail suspension or forced swim (no hand scoring there yet). Not tried by a person. | Test; scripted on real video |
| Conditioned place preference *(session 11)* | A new test in the application, every step: a box of two or three compartments fitted by its four floor corners (perspective) with the walls between compartments dragged; the drug-paired side is said **per video** on the Arena step (it is usually counterbalanced) and changing it only recomputes the measures. Measures: time on the paired and unpaired sides, paired minus unpaired, % of side time on the paired side, entries into and latency to the paired side, time and entries per compartment (left/right as in the picture), centre time (empty in a two-compartment box), distance. Without a paired side those measures are empty and Results says so. Group table has a 'Drug-paired side' column; methods text says the compartments and the sides given. Scoring by hand: L, C, R. Post minus pre-test (two videos of one animal) is not computed: the definition says how to get it. Worked examples (3 tests), app tests, a 15-minute drawn video in the assay harness (zone time 0.33% of the test off at worst, no entry wrong of 301), screens of every step looked at. Not run on a real video; not tried by a person. A darker right floor (95 against 210 on the left, a mouse 90 grey levels darker than each) failed two bars (worst zone time 1.2% of the test; centre error 12% of body length at the 95th percentile): the two-coloured floor limit already known, not tuned on drawn video. | Worked examples; drawn video |
| Barnes maze path measures *(session 11)* | In the application, every step: a round table fitted by its edge and the target hole (the one with the escape tunnel), quadrants centred on it, a zone around the hole (5 cm by default). Measures (Pitts 2018, Bio-protocol e2744, read in full): primary latency (body centre reaches the hole zone), total latency (out of sight at the hole for 5 s or to the end: into the tunnel; the light/dark box's out-of-sight rule now works on a layer), path length to the hole, distance, speed, mean distance to the hole, visits and time at the hole, target and opposite quadrant time. Since session 13, errors and primary hole distance from nose visits once the holes are laid out (milestone 5); search strategy not measured. Worked examples (3), app tests, screens looked at. Drawn 3-minute video with 40 dark holes: 2 bars fail (worst quadrant 2.5% of the test, 2 of 27 entries): the trimmed outline over dark holes, and the quadrants' meeting point; recorded, tracker not tuned. No real video. | Worked examples; drawn video |
| T-maze, spontaneous alternation *(session 11)* | In the application, every step: a T fitted like the plus maze (junction, two goal arms, start arm, width, rotation). Entry rule: 95% of the body outline in the arm (d'Isa et al. 2021, Sci Rep, read in full: four paws and the tail tip). Per video (one trial): the arm chosen (L/R), latency to choose, time per arm; for continuous alternation in one video, the order of goal-arm entries and alternation % (alternations / (entries - 1)). Across trials: `t_maze_trials.csv` on export, one row per named animal, its videos in file-name order, the first as the sample run, a choice an alternation when it differs from the trial before (a trial without a choice breaks the chain). Worked examples (4), app tests, a 3-minute drawn T (all 13 bars pass, 40 entries, none wrong), screens looked at. No real video; trials are not split inside one video. | Worked examples; drawn video |
| Freezing (fear conditioning) *(session 11; rule replaced in session 14)* | A compartment test beside tail suspension and forced swim (one mouse per chamber, several per video): time freezing and % of the window, latency, stretches, longest, and freezing in **each minute** of the window. Rule: the share of the outline changing between frames **0.2 s apart** (the tracker's `changed_share_lagged`), averaged over 1 s, under **0.9** for at least 1 s (assay version 2). **Checked against a person on two real videos** (BehaviorDEPOT demo data, Gabriel et al. 2022, GPL-3.0, one person's frame-by-frame scoring each; a grid-floor chamber at 50 fps, and a mouse with a head cable at 30 fps): with the threshold chosen on the other video, 88% and 85% of seconds agree, kappa 0.67 and 0.65 on frames, freezing time +10.0 s and -9.4 s against the person's 27.4 s and 45.1 s; short freezes are often joined or missed (16 and 12 stretches against 20 and 27). The old rule (consecutive frames, 0.5) found **no** freezing on either video (`docs/notes/freezing-needs-frames-a-fixed-time-apart.md`). Two videos, one person, no human baseline. | Measured against one person, 2 videos |
| Building a test without code *(session 11)* | "Your own test" on the Assay step opens the test builder: a name, the length (or the whole video), the entry depth, zone names, measures picked from a list (time, % of the test, entries, latency, distance, speed, mean distance to a zone, path to the first entry, order of entries, alternation, whole-test distance and speed) for chosen zones, and formulas over them such as `(novel_time - familiar_time) / (novel_time + familiar_time)`; mistakes are refused in words; saved as a `.vole-assay.json` file to share and open again (`vole.measures.builder`). On the Arena step the user draws the floor and each zone corner by corner and sets the scale with a line of known length; the rest of the floor is the zone 'elsewhere' (`Arena.background`: the animal is there only when in no other zone; entry depth counts into the zone entered). Everything after works as for a built-in test: check, run, review, validate (zone strips in the test's own colours, hand scoring with keys 1, 2, 3 ...), results, the entry-rule table (its first zone measures), the outline check, export, methods text, saved session. Built by a subagent for the screens on a tested session interface; worked examples, session and screen tests, screens of every step looked at (a drawn open field with two corner zones). Not tried by a person. A test length of 0 now means the whole video for every test. | Worked examples; screens |
| Immobility scored by hand *(session 12)* | Validate for tail suspension, forced swim and freezing: one mouse at a time, the scoring window cropped to its compartment, keys I (F for floating and freezing) and M; the comparison over the stretch scored (seconds still by hand and by the software, % of time agreeing, kappa) and across mice once two are scored; "Watch the whole video" with strips of the software's still/moving, the person's, and where they differ (Next/Previous skip under 1 s). A new threshold compares again without tracking again. Saved with the session; Export writes `<video>_<mouse>_scored_by_hand.csv/.json` and rows in `scored_by_hand_measures.csv`. 9 tests (headless and driven through the page with real key presses); screens on the owner's first tail-suspension video looked at, light and dark. The screens use a stand-in scoring (the software's shifted 0.5 s): **nobody has scored a mouse with it yet.** Screens not made for forced swim or freezing. Built by a subagent on a tested session interface. | Test; scripted on real video |
| Animal length check *(session 12)* | The typed animal length sets the tracker's size limits. On the first plus-maze video, typed 9 / 14 / 18 / 25 cm: mouse found in 98.5 / 98.5 / 31 / 0% of the video. The Check step now estimates the animal's length from its area on the checked frames (9.2-9.9 cm there whatever was typed) and says so when it differs from the typed length by more than a factor 1.6 (flagged at 4, 18 and 25 cm; not at 9 or 14). No false alarm on the three Y-maze videos or four light/dark boxes. Tracking unchanged. `docs/notes/animal-length-sets-the-size-limits.md`. | Real, one video per assay |
| Milestone 4 review fixes *(session 12)* | The forced-swim figure (92.6%) is now said to be judged on each video with the threshold chosen on the other nine (it was; the words did not say so); open field and light/dark Results say what real-video checking was done instead of "not run on a real recording"; time in a zone is said to follow the entry rule; a damaged test file or impossible numbers (negative length, entry share over 100%) are refused in words. Also: a choice after the T-maze time limit (60 s sample, 180 s choice runs, d'Isa et al. 2021) counts as no choice (`over_limit` column); the Arena step says when a drawn zone lies partly off the floor. Tests for each. | Test |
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

Results for the owner's Y-maze videos (8 minutes from trial start, default entry rule since
session 6: 85% of the body in the arm; the scale assumes 50 cm arms, which the owner has not
confirmed; **not validated against a person, see gap 11**):

| Animal | Start arm | Arm entries | Alternations | Alternation | Same-arm returns | Per entry / without returns / start arm counted | Distance |
|---|---|---|---|---|---|---|---|
| MIR369 | C | 37 | 20 | 57.1% | 2 | 54.1% / 63.6% / 55.6% | 3,733 cm |
| MIR370 | B | 23 | 15 | 71.4% | 2 | 65.2% / 84.2% / 68.2% | 2,207 cm |
| MIR372 | B | 42 | 23 | 57.5% | 4 | 54.8% / 69.4% / 56.1% | 3,364 cm |

The same tracks under other entry rules (arm entries, alternation): body centre crossing the
line 52 / 36.0%, 36 / 38.2%, 63 / 32.8%; 1 cm depth 60.0%, 54.2%, 52.2%; 2 cm depth (the default
until session 6) 41 / 64.1%, 23 / 71.4%, 47 / 53.3%; 3 cm depth 63.2%, 75.0%, 54.8%. With the
outline moved 6 pixels each way the alternation ranges over 52.8-63.9%, 66.7-75.0% and
56.1-61.5%.

Results for the owner's tail-suspension videos (from each mouse's own start to the end of the
video, 318-355 s; threshold 3.5; checked against AI labels, not a person; no dimensions, so no
distances):

| Video | Mice | Immobile, % of window | Latency to first immobility | Longest immobile stretch |
|---|---|---|---|---|
| TST_MIR357-360 | MIR357-360 | 53.4, 46.2, 44.9, 40.2 | 36.1, 67.2, 62.4, 71.1 s | 32.5, 37.6, 55.6, 60.7 s |
| TST_MIR361-364 | MIR361-364 | 64.3, 54.1, 52.9, 43.7 | 57.9, 40.8, 66.5, 69.4 s | 35.9, 33.0, 23.6, 21.9 s |
| TST_MIR365-368 | MIR365-368 | 51.6, 54.5, 58.1, 46.0 | 61.4, 50.9, 72.8, 79.7 s | 45.4, 52.3, 42.7, 42.2 s |

(Session 33, tail suspension version 4: movement inside the mouse with its swing taken out, threshold 0.30; -7.5 to
+7.7 points from version 3; latencies under 2 s from five mice to one. Version 5: each window starts when the glove
lets go, 2.3-4.0 s later, 17 s for MIR360; 0.0 to +2.1 points; MIR359's latency 1.8 -> 62.4 s, the hand-held seconds.)

Latencies under 2 s (five mice) may be a moment of stillness when let go or a release the
software does not see; not checked.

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
   way: open-arm time 15.7-18.0 s around 16.3; centre 71.8-75.0 s; open-arm entries 3-5). Confirmed in session 9 on Sturman's 24 plus-maze videos: moving the outline 0.3 cm changes centre time by a median 17.6 s (worst 79 s) and open-arm entries by 2, more than Vole and DeepLabCut differ (4.3 s, 1). Snapping the outline to the maze's edges would be the remedy (not started). See `docs/notes/arena-fit-moves-plus-maze-numbers.md`.
2b. **Head and tail on real frames.** Single frames: wrong way round in 1.9% (bar 0.5%). The whole-video
   decision, measured for the first time in session 21 on every frame of Sturman's 44 videos against DeepLabCut:
   4.4% (open field) and 8.3% (plus maze) before, mostly quick swaps (the owner saw them); 0.35% and 2.3% since
   (the plus maze was not used to choose the setting). What remains on the plus maze: stretches of 1-5 s where
   no tail shows and the ends look alike. See `docs/notes/head-and-tail-need-the-ends-to-stay-put.md`.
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
9b. **A floor that changes during the test** (bedding moved, cloth dragged): the learned background
   is one picture for the whole video, so a changed spot can look like a faint animal. Since session 10
   the tracker no longer stays on such a spot when the animal is clearly elsewhere (the light/dark box
   video), but it can still pick it up while the animal is out of sight or fainter, and needs 1 s to
   leave it. A background that follows a changing floor would be the root fix (not started). See
   `docs/notes/light-dark-box-first-real-video.md`.

10. ~~Y-maze: the animal is lost at the ends of arms B and C.~~ **Fixed in session 5**: the
   rearing mouse looked more than three times the size expected from the settings and was
   refused as a hand; "too big" is now judged against the animal's own measured size. Found
   in 100% of the test; the order of arm entries is the same as before under every rule. See
   `docs/notes/y-maze-animal-lost-at-arm-ends.md`.
11. **Y-maze: alternation depends heavily on the entry rule and is not validated against a
   person.** Since session 6 the default is 85% of the body in the arm (see the table above and
   `docs/notes/y-maze-alternation-depends-on-the-entry-rule.md`); line crossing gives 33-38%, the
   default 57-72%. The AI four-paw labels count more returns into the same arm, so their
   alternation is lower by 1 to 19 points. Only a person's scoring (or the lab's stated
   convention for re-entries) can settle it.
12. **The synthetic animal rarely changes arms in a maze**, so synthetic Y-maze tests exercise
   few entries. The generator should send the animal through the junction more often.
13. **Tail suspension: passive swinging and turning.** After a struggle the mouse swings for
   tens of seconds; the area-change signal counts that as movement, so the threshold sits high
   (3.5 body areas per second). A signal that ignores the swing did not agree better. The
   threshold was chosen on the owner's three videos against AI labels; another set-up needs its
   own check. See `docs/notes/tail-suspension-each-mouse-has-its-own-start.md`; plan to fix in
   `docs/TST-PLAN.md` (session 33). Measured against a person on iMOSS (16 mice): r 0.94, 16 s per mouse; the
   swing reads higher than small real movements (`docs/notes/tail-suspension-against-a-person-and-a-sensor.md`).
14. **Tail suspension: no mouse has a full 6 minutes** in the owner's videos (hung 8-42 s into
   a 6-minute recording). Results warn; the "last 4 minutes" (since session 10) then covers what is left
   after the first 2 minutes, and its % is of that.

15. **Zero maze: body centre near walls and the ring's edge** (session 8): 95th-percentile error 10.02% of a body length on the drawn 5-minute zero maze against a bar of at most 10% (missed by a hair); times and entries are within their bars.
16. **Forced swim's threshold rests on one set-up** (Sturman's beakers, top view, 25 fps); 0.225 against 0.30 for tail suspension (since session 33, both on the flow signal), so each set-up needs its own check; Validate suggests one from the user's scoring. In the application since session 9 (it says so on the Assay and Results steps).
17. **Synthetic mice used to get stuck at walls** (fixed for new scenarios only; see `docs/notes/synthetic-mouse-stuck-at-walls.md`). Probably the cause of gap 12 and of the resting plus-maze scenario.
18b. **Plus maze of a fourth lab, against SLEAP** (session 13; `movement` test data, CC BY 4.0, tall walls seen in
   perspective, outline fitted by eye, scale assumed): Vole found the mouse in 99.3% of 10 minutes, SLEAP was sure
   (> 0.9) in 68%; where both were, body centres a median 7 px apart (5.7% of the mouse's length, 95th percentile
   21 px), same zone in 96.8% of frames. Against SLEAP at its usual 0.6 cut-off: closed time 137.0 vs 136.1 s, closed
   entries 13 vs 13, open entries 15 vs 16, open time 100.1 vs 112.2 s, centre time 62.9 vs 50.4 s: the same direction
   as gap 18 (and gap 2, the fit). `eval/tools/movement_epm.py`, `eval/results/movement_epm/`.
18. **Plus maze, open arms, against DeepLabCut** (session 8; explained in session 9): on Sturman's 24 videos Vole has 1.4 fewer open-arm entries (of 16.5) and 6.3 s less open-arm time (of 116 s) on average; closed arms agree. Mostly a convention, not a tracking error: Vole's centre (outline centroid) sits 0.35 cm towards the tail of DeepLabCut's mid-back point when the mouse stretches on an open arm, which alone accounts for half the entry gap; 75% of the disputed seconds are rater-labelled head dips and stretches (protected stretches four times over-represented). No tracker change. See `docs/notes/open-arm-gap-is-where-the-centre-sits.md`.
20. **Water maze: escape latency rests on a 10 cm platform.** On the drawn trial it is 12.1 s when the body centre crossing the platform's edge counts, 49.9 s with a 2 cm entry depth, and 12.0-49.8 s with the outline moved 3 pixels: the drawn mouse grazes the platform's edge (a real mouse climbs on). Entry depth is 0 by default for this test; check the path picture. The resting-distance bar of the drawn trial is missed (7 cm per minute), an artefact of 4.6 s of rest: 0.54 cm in two frames.
19. **Hand from straight above**: since session 8 a hand counts as "reaching in" only if it crosses the watched band from its outer line, or makes the animal's region more than 3 animals big. A hand dropped from above the camera's view onto the floor is caught only by the size check; no real video of that has been seen. See `docs/notes/reflections-tripped-the-hand-detector.md`.

21. ~~**A rig whose walls hug the floor in the picture**~~ **Fixed in session 28** (the band narrows itself when
   something "reaches in" on most sampled frames; checked on 40 frames each of 8 videos, not whole tracking;
   `docs/notes/a-learned-finder-for-mice-the-floor-hides.md`). (Bohacek lab's diazepam open field: fisheye, transparent walls,
   the mouse's reflection in them): the default band watched for hands beyond the floor saw a hand in every frame and
   the mouse was found in 0% of frames. A band of 0.2 body lengths fixed it; the application has no setting for it.
   See `docs/notes/discovered-patterns-are-not-named-behaviours.md`. The Check step should detect "foreign object on
   most frames" and offer the narrower band.

In the application:
- **Milestone 2 part with no screen yet:** re-tracking a stretch with other settings.
  Swapping two animals belongs to milestone 6.
- Y-maze: the end of arm A lies below the picture on the owner's videos, so its handle cannot
  be grabbed there; loading a saved fit through the dialog was not tried by clicking; the
  agreement card mixes
  scorings made over different stretches without saying so.
- The comparison of a hand scoring with the software is not strictly like with like: the
  software counts a change of zone once the body centre is 2 cm into the next zone, a person
  presses when the animal visibly crosses, so agreement near crossings is lowered by design
  (the Results step now says so).
- The "Fix the tracking" card sits below the trial-start card and needs scrolling at the
  smallest window size; the marked stretch on the timeline is faint.
- A second check ("Check again") draws new frames, but the user may still remember the video.
- Check tracking cannot be cancelled while it runs (several seconds).
- A worker that crashes is reported and the other videos continue; one that sends nothing for
  5 minutes (for example hanging on a damaged file) is stopped and reported (session 5).
- Changing the videos, the arena or the tracking settings clears all results, corrections and
  checks, and every video has to be run again.
- The arena can only be fitted by dragging (plus save and load); no number fields.
- Once, during the automated tests of session 2, Windows reported memory corruption while a
  video frame was being decoded in the background as the theme changed. It has not recurred.
- Batch (tail suspension): the files the batch worker writes beside the tracks name the mice
  by compartment, not by the names typed; the Export step's files use the typed names.
- Tail suspension: no corrections and no check by hand (Validate says so); a mouse's start can
  not be moved by hand; the gallery tile says "0% marked for a look" (the compartment tracker
  marks nothing doubtful); Review has no Play button.
- The Arena step's side panel is clipped by a few pixels on the right (scroll area width).
- Batch: a phase that reports no progress for 10 minutes is stopped even if the worker is alive
  (saving to a very slow disk); after a crash of the window, work left running is taken up again
  only after 60 s; starting a batch cancels other waiting work in the same results folder.
- The application keeps its session in memory and writes result files beside the videos. Since
  session 5 the whole session (settings, corrections, the check's answers, scoring and marks
  by hand) is saved as `vole_session.json` in the results folder a moment after every change
  and on closing, and "Open saved work…" on the Videos step opens it again (measures are
  recomputed from the stored track files; 4 tests). Not yet tried by hand. Since session 6 the
  analyses themselves are queued in the project database in the results folder.

## What has not been started

- Code signing, macOS and Linux builds (a Windows setup program exists since session 23).
- The four-corner fit for a camera that is not overhead; the arena editor for other assays.
- Milestone 7 and the milestone 2 parts listed above.

## Milestone 6 (animals sharing an arena), built in session 16: what exists, what is left

**Session 17 (2026-11-19/20), asked by the owner: make the tracking of several animals work well, learn from tools that
already work, use a GPU where it helps and say so in the application.**
- **First real check with a person's names over minutes** (UDMT, Zenodo 14580256 / 20355567, CC BY 4.0: three
  unmarked black mice on bedding, 7 min at 67 fps, a person's box and identity every 4.5 s; `eval/tools/udmt_real.py`,
  `eval/results/udmt/`). The session-16 tracker left **16 name changes unlisted** (the drawn videos had none). Causes
  and fixes (`docs/notes/several-animals-names-and-contacts.md`): several mice lost at once (frames taken for a hand
  when the three bunched at the floor's edge) and one mouse lost alone coming back on another's mouse are now contacts;
  the brightness-and-size rule needs 10 spreads instead of 2 to decide (it exchanged names wrongly at 2.2).
  **After: no name change unlisted** (16 -> 8 -> 1 -> 0), mice found in 98.4-98.7% of frames (was 95.5%), but
  **91 of 130 contacts listed (70%; about 780 per hour)**: the review burden on real look-alike mice is heavy. Judged
  only on the person's frames, not within 0.3 s of a contact. One video, one lab.
- Unchanged after the fixes: drawn social suite (no unlisted name change; listed 9%, 24%, 56%, 0%, 56%, 58%, the
  same bar missed), Aeon clip (3 contacts, all listed, none missed), octagon (18 contacts, 11 listed, none missed).
- **Learned identity** (`vole.identity`, `docs/notes/learned-identity-needs-an-exam.md`): idtracker.ai's 2025
  contrastive method, reimplemented from the paper. Runs when PyTorch is installed (the `train` extra, now the CUDA
  build on Windows and Linux), on an NVIDIA or Apple GPU when there is one, else on the processor; the Run step says
  which. It may decide contacts only after an exam it was not trained on (the contacts the tracking was certain of).
  *Near* exam (the stretches either side of each, 95% of at least 8) passed: it may confirm names kept at a contact
  between two mice (heaps of three or more stay listed). *Far* exam too (stretches joined by certain contacts 20 s
  apart, 95% and under 1% likely by chance): it may also exchange names. A contact is decided only where every
  stretch either side is 0.99 sure and clearly its group's own (distance margin 4). A deeper network on a GPU, a
  lighter one on the processor.
  **Real UDMT mice (GPU, deep network, 474 s of training): near exam passed, far never possible (no chain of
  certain contacts spans 20 s); 66 of 130 contacts listed (51%; was 91, 70%), 54 decided by the look (all 7 the
  person's frames can judge right), no name change unlisted.** What it learned puts 97.8% of the person's frames
  on the right group. On the processor alone (light network, stopped at its 15-minute limit): 69 of 130 listed
  (53%), 52 decided by the look, none unlisted; 95.1% of frames on the right group. Caveat: the margin and the pairs-only rule were set on this same video (one confirmed
  three-mouse heap kept wrong names before the pairs-only rule); no second real video of 2-4 look-alike mice with a
  person's names was found. When training is slowed (three runs sharing the GPU) it stops at 15 minutes, the
  groups are unclear and the look is not used: listed as without it.
  **Then a faint-region rule** (a shadow on the wall beyond the floor, 8-10 grey levels against 139-187 for the
  mice, was taken for a mouse on UDMT's five-mouse video while two touching mice counted as one: one name change
  unlisted; regions fainter than a fifth of the strongest are dropped). Tracker alone: three mice 51 of 117
  listed (was 91 of 130), five mice 101 of 177 (was 138 of 188), none unlisted, found 99.2-99.5%. **With learned
  identity, three mice: both exams passed, 8 of 117 listed (7%), 97 decided by the look (11 of 11 judged right),
  none unlisted.** Five mice (UDMT mice_5, 8 min, beyond the four Vole follows: the evaluation tool raises the
  limit; held out from the identity rules): the look does not learn (silhouette 0.35), 101 of 177 listed, none
  unlisted. Drawn social suite, Aeon and octagon unchanged by the rule. Other data searched (`docs/research/
  multi-animal-identity-survey.md`): DAMM's five short clips (CC BY, every frame named) downloaded, not yet run.
  Drawn mice that differ slightly (two faint marks, sizes within 0.4 cm; `synth.identity_scenarios`, test set):
  pairs pass both exams, 0 listed, every verdict right; confirm mode lowers the climbing pair from 16 to 7 of 30
  listed, the trio 17 -> 13 of 43, four 26 -> 17 of 33; no name change unlisted. Identical drawn mice: never
  passes; drawn social suite, Aeon and octagon clips unchanged (social suite recorded).

**Session 18 (2026-11-20): a black and a white mouse; reruns on the current tracker.**
- **Black and white mice together** (`docs/notes/black-and-white-mice-need-both-sides-of-the-floor.md`): a third
  setting, "some mice darker and some lighter than the floor" (polarity "both"; on the Check step for several animals
  only). The animal is wherever the picture differs from the empty arena either way; a resting animal's patch is told
  from the floor by closeness to the floor around it; an animal resting in nearly every sampled frame is found as an
  animal-sized patch of the learned floor far from its surroundings and replaced where frames show the floor; the
  contrast that names the mice keeps its sign, so contacts are decided by coat. Drawn black and white pair (a new
  test): found over 98%, every contact decided by appearance, names right.
  **Real, against a person's outline and name on every frame** (DAMM tracking sets, Kaul et al. 2024, CC BY 4.0,
  `eval/tools/damm_real.py`, `eval/results/damm/`; floors drawn by eye, scale assumed from a 9 cm mouse): home cage
  49 s found 94%, names right 90%, 0 of 13 contacts listed; operant chamber 14 s 91% / 87%, 0 of 1; CalMS21
  resident-intruder 65 s 87% / 88%, 3 of 15; infrared cage 37 s 75% / 73%, 5 of 6 (the white mouse on white bedding
  hardly differs in grey). No name change unlisted on any. Before the resting-animal rules: 49-86% found. The
  ghost threshold (30 grey levels) was set looking at CalMS21. "Names right" also falls with position misses.
  Three white mice on white bedding (phone camera): not found at all (tint, not brightness): out of reach.
- **Reruns on the current tracker** (after the faint-region rule): drawn identity test set unchanged (slightly
  different mice: 0, 7, 13, 17 listed, every verdict right, none unlisted; identical mice: look never used, listed
  9%, 24%, 56%, 0%, 56%, 58% as without it). UDMT three mice on the processor alone (light network, 15-minute limit
  reached): both exams passed, **19 of 117 contacts listed (16%), 80 decided by the look (10 of 10 judged right), none
  unlisted** (`eval/results/udmt/mice_3_auto_cpu.json`; the GPU gives 8 of 117).

**Built, in the library and the application; independent review pass with fixes, acted on. Not closed:** the
review burden misses its bar for look-alike mice that climb over each other and for three or four mice, and the
real-video proof rests on two short clips.
- **Tracker** (`tracking/classical/multi.py`; `track_video` hands over when the context has 2-4 animals): every
  animal found each frame (a region whose strong part falls into separate pieces is one candidate per piece:
  a tail touching another mouse had made one region and lost a mouse); animals per touching group from size and
  predicted positions; a group split around the predicted positions; best overall match frame to frame;
  contact frames joined into *contacts*. A contact is listed for the user unless the frame-to-frame match never
  came within 0.9 body lengths of the other naming, or motion across it confirms the names kept, or the animals
  look clearly different (appearance then decides); a look favouring an exchange forbids confirming. Motion
  never exchanges names (wrong 5 times in 6 when it did). Each contact is also followed backwards in time; only
  contacts on which both directions agree can be left off the list, and where they disagree the backward names
  are taken (right 6 times in 8). See `docs/notes/several-animals-names-and-contacts.md`.
- **Drawn test videos** (`synth.social_scenarios`, harness suite `social`; rules set on the separate `social-tune`
  videos): six videos, 2-4 mice, 2-3 min. **No name change left unlisted** (bar met; 152 contacts, 15 ended with
  the names exchanged, all listed). Positions: median 1.1-1.5 mm, found 99.98-100%. Contacts listed: 0% (marked
  pair), 9% and 24% (look-alike pairs that touch), **56%, 56%, 58%** for a pair that climbs over each other, three and
  four mice (bar: at most half; **not met**; before the backward pass 56%, 56%, 63%). Names right before checking:
  100% for pairs that touch and the marked pair, 60%, 83%, 60% in the hard cases. Attempts to lower the burden
  further are in the note: no evidence the tracker has separates right from wrong there. Speed 2.6-5.5x real time at 640x480. One-animal harness (`single`, `assay`)
  identical on all 30 cases.
- **Real clips** (`movement` test data, CC BY 4.0, `eval/tools/multi_real.py`, `eval/results/multi_real/`):
  three mice in Project Aeon's arena, 12 s, names proofread by a person: found 99.9%, centre a median 4.1 mm from
  the person's, one exchange (all three huddled 5-9 s), listed (3 of 3 contacts listed); two exchanges correct it on Review. Two
  mice in a dim octagon, 3 min, against SLEAP (not proofread): found 98.4%, centres a median 15 mm from SLEAP's (the
  outline sits on a grey-lit mouse's dark underside), 12 name changes against SLEAP all at listed contacts, 10 of 17
  contacts listed. Neither is long enough for a swap rate.
- **Social measures** (`measures/social.py`, the `social_interaction` test, 10 min): not needing the names: time in
  contact (outlines within 1 cm), contacts, mean distance between animals, time apart; per animal, needing them:
  contact time, nose to nose, nose to the other's tail base, nose to its body (2 cm), approaches made and
  received. A hand-worked example; the reviewer's own code gave the same contact time, distance, time apart and
  nose-to-nose on the Aeon clip. **Not compared with a person's scoring.**
- **Corrections**: `exchange_names` (from a frame on, everything about two animals exchanged) and `names_checked`;
  an answer belongs to the one contact on whose end frame it is made; names at a contact follow earlier exchanges.
- **Application**: Assay (2-4 animals), Videos (names by commas), Review (every animal in its colour with its name;
  Contacts card with Names right (R) and Exchange names (X), a pair chosen for three or four), Validate (a plain
  message: the check by hand follows one animal), Results (one column per animal, the measures that do not need the
  names apart, a warning while contacts are unchecked, every animal's path), export one row per animal, methods text
  (contacts found, listed, checked, exchanges). Screens built by a subagent on a tested session interface, looked at
  in both themes (`eval/tools/app_screens.py --maze so`). Not tried by a person.
- **Left:** the review burden for climbing and groups (a whole-video pass joining stretches by appearance, DESIGN 6.2;
  splitting lying mice by shape); the Check step's preview shows one animal; no check by hand for several animals;
  undoing an exchange that a later hand-placed point depends on moves that point to the other animal without a
  warning; a longer real clip with a person's names for a swap rate; sniffing and approaches against a person.

## Milestone 5 (pose mode), built in session 13: what exists, what is left

**Built, in the library and the application.** Independent review (fresh context, Sonnet at medium effort):
**pass with fixes**, acted on (below). Not closed: two parts of its proof cannot be met with the data that exists.
- **Points from other programs** (`vole.pose.importers`; Run step, per video): DeepLabCut results (CSV, single and
  multi-animal) and labelled frames, SLEAP analysis files; placed on Vole's own timestamps; which point is the body
  centre asked when ambiguous (Sturman's `centre` is the arena's, SLEAP's sample the mouse's); likelihood cut-off;
  frame offset suggested against the fast tracker; the run record names the file with its fingerprint and the run is
  repeated identically from it. Real files: Sturman's DeepLabCut CSV with its video, `movement`'s SLEAP plus-maze
  file with its video (CC BY 4.0; rows equal the video's 18,485 frames, 97.3% found). Not done: SLEAP *labels*
  (`.slp`), a real multi-animal DeepLabCut file, trained models of other programs (ONNX).
- **Vole's own pose model** (`vole.pose`: labels, network, train, run, labelling; Run step "Add a pose model",
  window "Label frames and train a model"): frames to label proposed (varied first, then the model's least sure with
  its guesses), training in a worker (PyTorch, the optional `train` extra) with progress and stop, ONNX Runtime to
  run, crops from the fast tracker's body centre. **Measured:** on the DeepLabCut open-field set, mice held out,
  3.39 px (published DeepLabCut 3.09 px, bar 4.6 px), 2000 steps in 21.5 min on the laptop CPU. **Trained on two labs'
  labels** (adding Labouesse et al. 2022, CC BY 4.0): held-out mice 3.86 and 3.33 px; on a third lab's set-up
  (Sturman, 5 videos) the nose is a median 0.35-0.56 cm from their DeepLabCut nose, 90th percentile 0.67-1.07 cm,
  against 1.7-2.0 cm for Vole's outline nose (`docs/notes/pose-model-needs-several-labs-labels.md`). The reference
  is another program, not people. **Session 15: replaced by a three-lab model** (the Chan lab's labels, Zenodo
4556331, CC BY 4.0, nose and tail base only; 4,000 steps): equal or better on four set-ups it never saw, see the
session 15 section. **Shipped** as the general top-view mouse model (`vole.pose.general`; "Use the
  general mouse model" on the Run step; its card credits the data; the `.onnx` is rebuilt from the public data by
  `eval/tools/pose_general.py --install`, not kept in git). On the owner's first plus-maze video (a set-up it never
  saw) it was sure of the nose in 83% of the frames where the mouse was found; the outline's nose stands in for the
  rest and Results says how much.
- **Packaged build rebuilt (session 13):** 154 MB zip, 378 MB folder; carries ONNX Runtime (44 MB) and the general
  model (17 MB), not PyTorch (training says it needs the add-on). Its self-check, which now runs the general model
  too, passed on the owner's first plus-maze video in 96 s. Not tried on a second computer.
- **Nose-based tests** in every step: novel object, object location, three-chamber (sociability, social novelty),
  hole-board, and Barnes maze errors (holes laid out from the target hole on the Arena step; primary errors, all
  wrong-hole checks, primary hole distance; Pitts 2018). Exploration rule: nose within 2 cm, head pointing at the
  object, not on it (Lueptow 2017; per-frame rule reimplemented from BehaviorDEPOT). The reviewer recomputed
  exploration seconds, bouts and the discrimination index, and Barnes errors, with its own code: equal (one boundary
  frame apart on one path). **No real video of any of these tests**, none openly licensed with a person's scoring
  was found (`docs/research/exploration-and-sleap-data-search.md`).
- Proof (DESIGN section 13): pose bars met against DeepLabCut output (not people); import tests on a real DeepLabCut
  and a real SLEAP file met (single animal only); **exploration compared with manual scoring: not met** (no such
  data); general model: trained, measured against another program and shipped.
- Review fixes made: a nose from a pose model now carries its own caution (its error on frames kept aside, "likely
  too kind" when those frames come from the training recordings, and the share of frames where the model was sure
  of the nose; the outline's nose stands in elsewhere); the model card says "kept aside", not "never saw"; training
  needs 20 labelled frames in the library as in the application; a missing labelled picture and a lost animal are
  explained in words; a false pointer to scoring exploration on Validate removed; stale texts updated.
- **Exploration scored by hand on Validate** (keys 1/2 for the objects, L/R cups, H holes, X not exploring; the
  comparison with the software in words; exported). Lets a user check exploration on their own videos. Not tried by
  a person; screens made with a stand-in scoring.
- Left: the learned whole-frame finder
  (DESIGN 6.3); a pass against the model's head-tail swaps (looked at: mostly not swaps); Barnes search strategy;
  a visit already running when the window opens is not counted by the Barnes errors (exploration counts it); frames
  with a nose but no head direction count as not exploring rather than unknown.

## Next steps, in order

**Third review (2026-12-22) and its fixes (to 2026-12-23): `docs/REVIEW-3.md`, section 9 for what was done.**
- The nine critical faults (C1 to C9) and the review's second list are fixed, each with a test that failed on the old code; one
  end-to-end test takes a study from videos to exported table. Exception: distances under a slanted camera are warned
  about, not corrected.
- The published claims are corrected in README and VALIDATION (what was held out in tail suspension, the pose model on DeepLabCut's
  open field and TriMouse, patterns, gait).
- An animal is now its typed name: the same name in two videos is one animal in every group statistic.
- Checks after the fixes: every test passes, the owner's sample videos included; the harness (`single`, `assay`) gives the recorded
  numbers exactly (2 and 8 gated bars missed, as before); the owner's plus-maze videos identical in all 87 numbers; Sturman's 44
  videos identical between old and new code; the Y-maze entries identical. The object test changed: exploration was 5%
  short on BehaviorDEPOT's demo 6, whose frame times are unequal (fault C8), for Vole and DeepLabCut alike.
- PyAV 18.1.0, locked only for running from source on Python 3.11, was withdrawn (a fault in decoding audio, which Vole never
  does). The tested and installed program uses 19.0.2.
- **Released v0.1.3** (pre-release, 2026-12-23, https://github.com/Raul-Portugal/vole/releases/tag/v0.1.3; program built from
  `8b7337a`, tag on `676daf8`, which differs only in tests and documents). Installed copy checked: plus-maze self-check, two-mouse
  social test, pose on the graphics card, clean uninstall (`eval/results/install_check/2026-12-23.json`). GitHub's tests
  passed; the files were downloaded again and match SHA256SUMS. Models unchanged.
- **Next:** one person taking one real study through the program, watched without help (needs the lab). No new features before
  that.

**Behaviour comparison with JABS, SimBA, DeepOF and keypoint-MoSeq: finished 2026-12-23 (`docs/BH-COMPARE.md`, VALIDATION 16b).**
- With the same tidying for every tool, Vole leads on rearing against the wall (kappa 0.87; JABS 0.70, SimBA 0.62) and head dips
  (0.77; 0.60; 0.47), level with people. **The lead is the arena's outline, not the classifier:** without it Vole falls to 0.69 and 0.48;
  JABS given the open field's corners reaches 0.87 on the split where Vole has 0.89.
- On the other five Vole is ahead on stretches, slightly on free rearing, level with JABS on the rest; both below people except
  plus-maze grooming. **On CalMS21 the tools are close:** mean F1 0.86, JABS 0.85, SimBA 0.85.
- An independent review of the report found that the tidying on CalMS21 was chosen by a rule that rewarded marking nothing
  (mean kappa per video, attack in 5 of 19 videos), which had made a lead for Vole. Corrected, with ten smaller points.
- **Found in Vole itself, not changed:** `classify.choose_smoothing` uses the same rule (mean kappa per video), so a behaviour
  absent from many training videos gets too strict a tidying. Measured the same day: one kappa
  over the videos joined finds more attacks (test F1 0.765 to 0.805) with more false ones, but on the 70 training videos gains
  0.011 where 0.02 was asked beforehand. **Not taken**; it waits on the local branch `tidying-rule`
  (`docs/notes/choosing-the-tidying-for-rare-behaviours.md`).
- Not done: SimBA with drawn regions; Vole's own tracking with the shared tidying (dropped, the owner's word).
- The page is made by `eval/tools/bh_compare/report.py` into `eval/out/bh_compare/report.html`. It shows stretches of the people's
  labels (GPL-3.0, evaluation only), so it is not in the repository. Lessons: `docs/notes/comparing-behaviour-tools-fairly.md`.

**Session 37 (to 2026-12-15): where the comparison stood before it was finished.**
- Not ready to publish: only Vole's output is tidied (threshold, smoothing), SimBA's 8-point run stopped at 6 of 20 open-field
  videos, JABS has no CalMS21, and `score.py` must be run again. Terms for finishing it are in REVIEW-3 section 5. The SimBA and
  JABS adapters and two result files are not committed yet.

**Session 35 (2026-12-06): release 0.1.2, home-cage speed, first real home-cage videos.**
- **Released v0.1.2** (pre-release, https://github.com/Raul-Portugal/vole/releases/tag/v0.1.2): tail suspension 5,
  forced swim 3, the early home-cage window (said to be checked on drawn videos only). Full test suite passed; built
  with `build/pkgenv --with-torch` (setup 367 MB); `install_check.py` passed (installed self-check 118 s, pose on
  DirectML; uninstall clean); assets downloaded again and checked against SHA256SUMS. Models unchanged (zip README
  now names 0.1.2).
- **Home-cage files several at once** (`HomeCageWorkspace.track_jobs`, `vole.machine.homecage_processes`, the
  study screen's Track and Stop): 14 drawn files 6.6 times faster with eight processes (151 tracked frames a
  second): a cage-day in about 48 min. Not yet run in an installed build.
- **Outline step** (`shape.distance_inside`): OpenCV-only ring growth, bit-identical tracks (unit test; three DAMM
  clips; a drawn hour; the owner's plus-maze video), about 2x per call; overall +10% in a home cage (the splitter is
  58% there), level for one animal. Harness `single` identical to the 0.1.0 record in every accuracy number (speed
  figures lower: the run overlapped another job; a clean old/new timing on the owner's plus-maze video is level).
- **Real home-cage videos** (`eval/tools/homecage_calms21.py`, `homecage_sleap_hc.py`, VALIDATION 18e, results
  `eval/results/homecage/calms21_cage.json`, `sleap_mice_hc.json`): CalMS21 infrared home cage (10 videos, a black
  and a white mouse) and SLEAP's mice_hc clip (two white mice, a person's points). Found 93% and 90%, centres 2.3 cm
  from the reference, time near 89% and 99% of seconds agreeing. Names after checking listed contacts 90%; cage mode
  lists 53% of contacts (every frame 41%): the coat rule needs ten tracked frames alone each side (a time-based
  version was tried and not kept). No open video has heaps of three or four, sleep, or marked look-alike mice
  (search in `docs/research/home-cage-survey.md` section 6; Zenodo unreachable all day: records 4985087, 4261722,
  8187356 unopened).
- Next: the pilot (a person's check of names, sleep and heaps on real marked cages); H6; the splitter on the
  graphics card or skipped on still heaps for single-process speed; reopen the Zenodo records when reachable.

**Session 34, continued (2026-12-05): home-cage H8, independent review acted on** (`docs/HOMECAGE.md` section 10). Pass with fixes. Fixed: sure names could sit on another mouse's track in the cage-names file (`names.cage_tracks` now maps name by name; scored as written: 0 wrong); nested cuts merged; a never-seen mouse counted in a heap only if the heap was there from the file's start; export per mouse only from files whose names passed, plus "all mice", day quality columns, ratio measures recomputed, circadian CSV, run record; the screen tracks at about 5 tracked frames/s, drops the meaningless "name again", caches scans and the model, needs 2-4 mice. Drawn hours unchanged; drawn week 95.9% right, 61.9% sure, none sure and wrong (bar 99.5% missed). Reports now state every missed bar (VALIDATION 18e). Left: a person's check on real marked cages (the pilot), H6, the batch queue with several processes.

**Session 34, continued (2026-12-05): home-cage H7, the study screen** (`docs/HOMECAGE.md` section 10). "Home-cage study…" on the first page opens `app/homecage_window.py` over `vole.homecage.workspace` (headless, tested from folder to tables): study and events, files (floor and zones clicked, tracking in the background every 3rd frame), names (learn, name the groups from picture strips, name every file), quality calendar, actogram, export of the long table and the daily lines. Not done: batch queue with several processes, per-mouse page, the dark theme.

**Session 34, continued (2026-12-05): home-cage H5 built** (`docs/HOMECAGE.md` section 10, `docs/notes/home-cage-hours-need-a-frame-step-and-several-processes.md`). `CageOptions(every=N)` tracks every N-th frame (`Tracks.frame` holds each row's video frame): on drawn hours every 3rd frame found as many mice as every frame (busy 91.9% against 92.7%, asleep 99.7% against 98.5%, no unlisted name change) and the H4 measures held. 27 frames/s per process, near-linear over processes (143 with 8): a cage-day at 5 frames/s 4.4 h in one process (bar 3 h missed), 70 min on four; memory flat over 14 files (166 MB). Daily quality line per cage-day (`vole.homecage.quality`). Every other test unchanged (the option is off by default).

**Session 34, continued (2026-12-05): home-cage H4 first part built** (`docs/HOMECAGE.md` section 10). `vole.homecage.measures`: per mouse and ZT bin on a one-second grid (5 s median), distance, time moving, sleep (40 s still, alone and in a heap apart, bouts, fragmentation), zones (a heap where its middle is, "in the shelter, not seen"), time near per pair (sure names only), circadian IS/IV/M10/L5/RA, a long table. Against the drawn truth (`eval/tools/homecage_measures.py`): heap sleep 95%, nest 97%, pairs 90-100% on asleep and busy hours; sleep alone 58-65% and distance 1.3-1.5x (tracking: mice under the shelter, jitter); the cage-change hour lacks its heap (H2's repair needs neighbouring hours). Not done: feeding and drinking (pose), nest area, windows after events, approaches and following for four.

**Session 34, continued (2026-12-05): home-cage H3 built, bar partly met** (`docs/HOMECAGE.md` section 10, `docs/notes/names-across-files-need-whole-mice-and-own-cuts.md`). The same names for a cage's mice across files (`vole.homecage.names`): pictures of whole mice alone, stretches cut at each mouse's own frames, the cage learned once from the first files with pictures varied while learning (`learn_embeddings(augment=True)`, off by default: nothing else changed), named once by the person, every later file named and checked by its own exam. Drawn week (`eval/tools/homecage_names.py`, four marked mice, 14 files, marks fading): later files' best guess 96.7% right (bar 99.5%, missed), 25.6% of frames sure, none sure and wrong; a classifier taught with the true names gets 89-99% on the same pictures. The "name again" warning fires on every file (needs a held-out yardstick). Real validation: top-down only (owner, 2026-12-05); TIDe (side view) dropped; Aeon social (RFID, weeks) has no stated data licence and needs a Globus account; ADPT Part 3's camera angle is unconfirmed. DAMM's home-cage clips are on the data disk for a cage-mode check. Next: H4, home-cage measures.

**Session 34, continued (2026-12-05): home-cage H0-H2 built** (plan approved by the owner; details and numbers in `docs/HOMECAGE.md` section 10). H0: drawn home-cage hours (`vole.synth.homecage`, data on the external disk) and today's tracker on them: an hour asleep in a heap 0% found, a cage change 9 unlisted name changes. H1: cage study, room clock, file series (`vole.homecage`); a drawn week of 165 files placed exactly, bar met. H2, behind `CageOptions` (default none, every other test unchanged): a heap absorbed into the learned cage repaired from neighbouring hours (`tracking/classical/absorbed.py`, `vole.homecage.background`), start before all are apart, still heaps reported as heaps (`tracking/classical/heaps.py`, signals `heap_size`, `group_x|y`), cage changes inside a file found (`vole.homecage.scenes`) and listed. Drawn hours: asleep 98.5% and 99.4% accounted (bar 99%), cage change 0 unlisted (was 9); missed: 2.9-3.8% of heap frames still get a position; the heap rule is set on drawn mice only (`docs/notes/sleeping-heaps-vanish-into-the-learned-cage.md`). Next: H3, names across files.

**Session 34 (2026-12-05): home-cage deep phenotyping reviewed, plan written, not built** (owner's request: four
group-housed black mice, top-down 850 nm infrared, 24/7 for about eight weeks of CUS, bleach marks, no RFID; the
owner's Raspberry Pi rig guide and two outside texts read). Plan `docs/HOMECAGE.md` (approved the same day),
evidence `docs/research/home-cage-survey.md`. Verdict: the building blocks exist (four mice, identity with an exam,
learned finder and splitter, pose, behaviour, batch); missing are a cage timeline across hourly files on the room's
clock, names that persist for weeks (name the marked mice once), heaps reported as heaps and a finder for sleeping
heaps on a changing floor, home-cage measures (activity, sleep, circadian, feeding/drinking, shelter/nest, 4 x 4
social), throughput tiers and a daily quality report. No open video-only tool or open long four-mouse dataset does
this (all long-term systems use RFID, ear tags or depth). Measured: the several-mouse tracker runs at about 39
frames/s on the processor (UDMT three mice), half of it in the outline's ring-by-ring distance
(`docs/notes/several-mice-tracking-speed.md`). Steps H0-H8 in the plan; nothing built.

**Session 33 (2026-12-04): tail suspension reviewed, plan written, not built** (owner's request): `docs/TST-PLAN.md`
(waits for the owner's approval), evidence `docs/research/tst-immobility-survey.md`. Findings: never measured against a
person (only AI labels on still strips); passive swinging is not taken out as DESIGN 6.5 promises (the threshold was raised
instead, 3.5, near each mouse's median signal); consecutive-frame comparison makes the threshold depend on the frame rate
(freezing already moved to frames 0.2 s apart); camera-repeated frames (1.7% and 2.6% of two owner videos, 0 in the third)
read as stillness; no tail-climbing or hand flag; bout counts flicker. Public data: one scored set, **iMOSS** (2026, MIT;
4 side-view videos, 16 mice, a person's frame-by-frame immobility for 4 and totals for 16, a force sensor under every
mouse), checked by listing its release; Zenodo 2701965 has 18 unscored videos in three groups. Plan: T0 iMOSS benchmark,
T1 lagged signal + hysteresis, T2 swing removed by a rigid move with rotation, T3 threshold suggested from the user's
scoring on Validate, T4 climbing and hand flags, T5 a learned option only if bars are missed, T6 forced swim re-measured.
Approved by the owner. **T0 done: first measurement against a person** (`eval/tools/tst_imoss.py`, results
`eval/results/tst_imoss/`, VALIDATION 5b, note `tail-suspension-against-a-person-and-a-sensor.md`): iMOSS, 16 mice, one
person, another lab. Shipped threshold 3.5: immobile time per mouse r 0.942, mean abs. error 15.9 s, bias -5.0 s; held out
by video r 0.909, 17.5 s, limits -60 to +55 s; 91.7% of seconds (4 frame-scored mice). The load-cell scoring (iMOSS-AS,
rebuilt) gets 3.4 s. Errors: swing (signal ~4.2, person immobile) against small movements (~2.8, person mobile) cross
over; frames 0.2 s apart and the shift-only shape signal are worse here. Vole's start was 0 s for all 16 mice (they sit on
a shelf before release). **T1 done:** tail suspension (definition version 3) uses `changed_share_30` (frames about
1/30 s apart, slower videos scaled by (gap x 30)^0.32, frames repeated by the camera left out when two or more
compartments show it): halving iMOSS's frame rate moved immobile time 17.9 s per mouse before, 3.4 s after (2 of 16 mice
over 2 points); iMOSS numbers unchanged at 30 fps; owner's blind check held out 88.1/90.0/86.7% (was 86.4/90.0/85.0);
hysteresis gained nothing. **T2 tried, nothing shipped** (`eval/tools/tst_features.py`, `eval/results/tst_imoss/t1_t2.json`):
lining the swing up, filled holes, body without tail, limbs, area change: none better than the shipped outline held out
(16.5 s); brightness inside the mouse 15.6 s; eight signals combined, trained on the load cell, 12.6 s (one lab, not
shipped). **A second person:** TST Score Helper (2026, CC BY 4.0) gives two people's scoring of two trials: 92-94% of
seconds agree; Vole 91.7% against the iMOSS person; its movies are streamed only, not fetched. Next: T4 (start at
release, climbing and hand flags), T3 (threshold from the user's scored strips), T6 (forced swim with the new signal).
**Outside review acted on (2026-12-05):** clock jumps (over 2.5 frame times) no longer compared; warning under 12 fps
(10 fps already 6.5 s per mouse off); specks scaled to the picture (iMOSS 15.9 -> 16.1 s; owner's videos unchanged);
pendulum rhythm no gain. **Optical flow inside the mouse with the rigid swing subtracted** (`eval/tools/tst_features.py
flow`, results `eval/results/tst_imoss/outside_review.json`): iMOSS held out 10.9 s per mouse, r 0.976, limits -31 to
+29 s, 96.5% of seconds with the person (shipped 14.4 s on the same frames, 91.7%); owner's blind strips held out
89.8/93.3/95.0% (shipped 88.1/90.0/86.7). Not in the application yet: next T2b (tracker signal, frame-rate correction:
15 fps reads 6 s more immobile; speed: flow 150-490 s per 6-minute video). **T2b done: tail suspension version 4**
measures `flow_residual` (threshold 0.30, chosen on iMOSS): iMOSS held out 8.2 s per mouse, r 0.988, limits -21 to
+23 s, 97% of seconds; the owner's blind strips 91.6% at that threshold (version 3: 89.4% at its own); 15 fps within
2.0 s of 30 fps; about 1.5 times the tracking time; old tracks fall back to version 3 with a warning.
**T4 done (version 5):** each mouse's window starts when the hand or shelf lets it go (centre drop of 0.3 body sizes
with the area before over 1.2 times the area after; `compartments.release_time`, `attrs["presence_starts_s"]` keeps the
old start): iMOSS 14 of 16 within 0.9 s of the load cell; own-window error 9.5 -> 8.2 s per mouse, bias +4.3 -> +0.6 s;
the owner's 12 each where the glove leaves (looked at). Climbing: `body_height` signal, `shortened_time` measure, a
warning over 10 s; no false alarm on iMOSS's 16 and the owner's 12 (no climbing video found to show a catch). **T3
done:** Validate's "Suggest a threshold from my scoring" (`vole.calibration`; 1.5 s margins; checked on the mice not
used when two or more are scored; "Use" measures again and keeps it with the study); Review shows each mouse's time
within 20% of the threshold and its immobile time at both ends. No person has used it yet. **T6 done: forced swim
version 3** uses the flow signal at 0.225: Sturman held out 10.4 s from four people's mean (was 20.0 s), largest 20 s,
r 0.987, 93.8% of seconds (people 89.2%); 25-41 s tracking per video. Release notes under "Unreleased".

**Session 32 (2026-12-03): Vole, DeepLabCut and SLEAP compared on the owner's social videos** (owner's request;
three 5-minute videos of two black mice; overlay videos and an HTML report in the owner's folder, `output/`, not in
git). Tools `eval/tools/si_compare/` (how to run each in its docstring: `frames`, `label_editor`, `dataset`,
`vole_run`, `dlc_superanimal`, `dlc_train`, `sleap_train`, `run_trainings.sh`, `convert`, `analyse`, `render`,
`report`; label checks `check_labels`, `label_sheets`, `zoom_labels`); results `eval/results/si_compare/` (`labels.json`, `label_corrections.json`, `comparison.json`,
`report_text.json`); tools' environments `eval/envs/dlc|sleap` (DeepLabCut 3.0.2 PyTorch, sleap-nn 0.3.5).
- Labels: 84 frames labelled by Claude, corrected in the label editor by the owner; **only the 44 the owner
  validated are used** (24 train: 19 + 5 + 0 per video; 20 held out: 8, 8, 4; the third video is unseen by every
  trained model). Six slips found after validation and fixed (one ear filed under the other mouse, one ear left out,
  four ear pairs given the wrong way round), listed in `label_corrections.json`; the labels as the owner
  validated them are kept in `labels_as_validated.json`.
- Held-out frames (measured, 20 frames, 40 mice, 157 points; Hungarian pairing, a mouse over half a body length
  away is missed): median error Vole taught 1.8 px (96% of points within 5 px, no mouse missed), Vole general 2.5 px
  (85%), SLEAP 2.5 px (76%, 1 missed), SuperAnimal 2.9 px (62%, 11 missed), DeepLabCut trained 3.9 px (44%, 14
  missed). On the unseen third video (4 frames: a sign) Vole taught 1.7 px, general 2.5, SLEAP 3.2, DLC 3.9.
- Whole videos (no truth; behaviour, measured): both mice found Vole 99.9%, SLEAP 90%, DLC trained 65%, SuperAnimal
  63%; two tracks on one mouse Vole 0.2-0.3%, SLEAP 4.3%; swap proxy Vole 1.0-1.5/min, SLEAP 5.0, DLC 16.3.
  Training on this laptop's 8 GB card: Vole 2.6 min, DLC 5.1 min, SLEAP 74 min.
- Each tool's defaults that had to change are in `docs/notes/comparing-pose-tools-needs-each-tools-traps-checked.md`
  (SuperAnimal's -1 placeholders, DLC's best snapshot chosen on the test frames, its ellipse tracker linking
  nothing, SLEAP's early stopping on two frames, a misfiled label blowing up SLEAP's crops, Windows shells leaving
  children running). Windows' own H.264 encoder (`h264_mf`) refused to open on this laptop; the render uses the
  card's (`h264_nvenc`).
- Not done: the comparison is the maintainer's; no second person checked the scoring. The swap and jump measures are
  automatic proxies.

**Session 31 (2026-12-03): installer 0.1.1 rebuilt, install-checked and published** (owner's go; pre-release
  https://github.com/Raul-Portugal/vole/releases/tag/v0.1.1 with the setup program, the models zip and checksums,
  checked by downloading them again).
- Version 0.1.1 (`src/vole/__init__.py`, `pyproject.toml`, `CITATION.cff`). Built with
  `build/pkgenv` (`onnxruntime-directml` 1.24.4, PyTorch 2.14.1 processor build): setup program 367 MB, installed
  911 MB; Microsoft's `DirectML.dll` left out as designed. Files in `dist/`: `Vole-0.1.1-setup.exe`,
  `vole-models-0.1.1.zip` (the same models as 0.1.0, byte for byte), `SHA256SUMS.txt`. Draft notes at the top of
  `docs/RELEASE-NOTES.md`.
- `eval/tools/install_check.py` (passed, measured): installs in 23 s; the installed copy's plus-maze self-check
  (Sturman EPM_6) done in 146 s with the pose model **on the graphics card through DirectML** (the self-check now
  reports `pose_device`, and the words the Run step shows); learned identity's PyTorch step works (processor);
  uninstall removes folder, entry and shortcut and keeps settings.
- New `--social VIDEO`: the installed copy analyses the owner's first social video (two black mice, 5 min) as the
  social test with two animals (`Vole.exe --self-check VIDEO FIT OUT 2`): done in 11.5 min (pose on DirectML,
  identity learned on the processor, exam 22 of 24, so it decides nothing, as in session 30). Its 30 exported
  measures are identical to the developer set-up's (PyTorch on CUDA, 5.2 min).
- Lesson: PyInstaller reads the sources early in its run; an edit made while it builds is not in the build
  (the first 0.1.1 build had the old self-check). Build after the last edit.
- Not done: the program has still not been tried on a clean machine or on a computer with an AMD or Intel graphics
  card (DirectML there is untested; a card that disagrees with the processor falls back to it).

**Session 30 (2026-12-03): the owner's social-interaction videos, end to end** (three videos of two black mice in a
white open field, 5 min each, in the owner's own folder, not in git; driven through every step of the application with
the general pose model by `eval/tools/si_owner.py`, screens in `eval/out/si_app_*`; all measured):
- **Done in session 31: rebuild the installer** with the DirectML build (`build/pkgenv` already has
  `onnxruntime-directml` 1.24.4), run `eval/tools/install_check.py`, then check in the installed copy that the Run step
  says the pose model runs on the graphics card and a social video analyses; then a release if the owner wants one.
- **Mice found:** a dark mouse at a white wall throws a faint change onto the wall; the several-animal tracker threw
  the whole frame away (both mice lost on 7% of video 1). Now as with one animal (`docs/notes/several-animals-need-the-faint-outside-rule-too.md`):
  each mouse found 99.8-100% of the test on all three videos (was 92.9-93.0% on video 1). The test start waits until
  every animal has been seen apart (video 1: 3.7 s, was 0.0 s while the hand put in the second mouse). Checked on
  real videos with a person's names: UDMT 0 of 117 listed, no unlisted change, found 99.9-100% (was 99.3-99.5%);
  DAMM unchanged but CalMS21 (contacts 15 to 12, found 87.3 to 87.5%); drawn social suite as before.
- **Contacts left to check** fell from 16, 14, 16 to 8, 10, 15 per video. Learned identity misses its exam on all three
  (22/24, 19/21, 15/16; 95% needed), so it decides nothing here; the two decided contacts where it disagreed were checked
  frame by frame (`eval/tools/contact_strip.py`): the tracking was right.
- **Pose labels** checked by eye on sheets from all three videos (`eval/tools/pose_sheet.py`): on mice apart, nose,
  ears (left and right the right way), flanks, hips and tail base where they belong; with the mice touching the far
  mouse's points spread. The nose fell inside the other mouse on about a fifth of contact time (4.8 of 26 s to 13.7
  of 65.5 s), left out of the sniffing measures by design. Not measured against a person.
- **Graphics card and processor give the same results:** all 90 exported measures identical, pose points within
  0.36 px. Three videos at once: 17.4 min with the card, 25.3 min on the processor (VOLE_DEVICE=cpu).
- **A video stopped in the batch** ("no progress for 10 minutes while learning what each animal looks like"): another
  program was training on the card and the identity check overflowed its memory. Fixed
  (`docs/notes/identity-learning-must-leave-room-on-the-graphics-card.md`): 1024 pictures at a time (0.4 GB instead
  of 1.6 GB, no slower), a card with under 1.5 GB free left for the processor; the record now says why learning ran
  on the processor.
- **Installed program and the graphics card** (owner: "says GPU but only processor"): it carries PyTorch's processor
  build, so nothing ran on a card. Now pose models run on any DirectX 12 card through ONNX Runtime's DirectML build,
  only after matching the processor (1.2e-6 of the heatmaps' range, points within 0.004 px, about 60 times faster
  here); Microsoft's `DirectML.dll` is not shipped, Windows' own is used
  (`docs/notes/pose-models-on-any-graphics-card-through-directml.md`). Learning (identity, training, adapting) stays on
  the processor there; its words now say so instead of "no GPU found". Not yet in an installer.
- **Interface:** Review's "Outline and centre" box now hides outlines, centres and name tags on social videos too;
  the pose point key wraps onto its own lines with a colour per point (11 points shared colours); the Run step lists
  the general model's 11 points from its card; the Check step outlines every mouse and no longer calls two touching
  mice "a hand"; the gallery no longer says "at least 100%"; the "Were the names checked?" card quotes the real-video
  checks (UDMT, DAMM).
- **Methods paragraph:** now says when a pose model gave the points (which model, which points, how often its nose was
  used), that videos shorter than the test were analysed to their end, and words the found share for several animals.
- Not done: the box's real side is unknown (50 cm assumed: distances in cm are provisional); the social test's
  default length (10 min) is longer than these videos, so the user should set 5 min on the Assay step.

**Session 29 (2026-12-01): ready to publish on GitHub, waiting on the owner's go.**
- Audit: no secrets, tokens, videos, pictures of the lab's videos or model weights are in git or its history. Found
  and fixed: the Windows user folder in the install-check records and the pose spike (now written as `~`; the tool
  writes it so from now on) and in the brief (path shortened). Every commit carries the owner's personal e-mail:
  the history rewrite to GitHub's private address (`<id>+Raul-Portugal@users.noreply.github.com`, with the home
  folder removed from old file versions) was rehearsed on a throwaway clone with git-filter-repo: clean. Commit
  hashes change, so old run records name revisions of the private history; filter-repo's commit map is to be kept
  in `docs/history/commit-map.txt`.
- Not personal, left in for the owner to decide: the lab's sample videos' animal IDs and recording dates (in
  STATUS, notes, tools, tests) and their measured results (`eval/results/{epm,ymaze,tst}_real/`). No group or
  genotype is recorded anywhere, so the numbers reveal no finding.
- New: `README.md` (rewritten for the public), `docs/VALIDATION.md` (every check, data, comparator, result, missed
  bars, how to reproduce, data credits; every number from a recorded file: spot-checked against the JSON),
  `THIRD_PARTY_NOTICES.md`, `CITATION.cff`, `CONTRIBUTING.md`, `docs/images/` (two screens on Sturman's public
  forced-swim video). The release notes overstated the pose model (ears are behind on one unseen lab; ahead of
  DeepLabCut and SLEAP at 10-50 labelled frames, not to 100): corrected.
- Installer: never in git; a GitHub Release asset. `build_windows.py` now copies every bundled package's licence
  files, the LGPL-3.0 and GPL-3.0 texts (`packaging/licenses/`) and the notices into `licenses/` (Qt's LGPL and the
  FFmpeg build's GPL ask for it); the 0.1.0 installer built this morning lacks them and must be rebuilt.
- **Published (owner's go, 2026-12-01):** history rewritten (192 commits to the GitHub noreply address, home
  folder removed; backup bundle `~/Desktop/vole-private-history-2026-12-01.bundle`, outside the repository; map
  `docs/history/commit-map.txt`); public repository https://github.com/Raul-Portugal/vole (Windows tests run on every
  push); pre-release v0.1.0 with the rebuilt setup program (licence texts in `licenses/`), `vole-models-0.1.0.zip`
  and checksums. The lab's animal IDs and dates stay (owner accepted the recommendation).
- Continuous testing failed on the first push although all 806 tests passed: Qt threads the interface tests leave
  running crashed Python's exit. Fixed (`docs/notes/qt-threads-left-running-crash-the-exit.md`); the application
  stops its threads on quitting too.
- **General pose model published as is** (owner): academic, non-commercial; TopViewMouse-5K's licence foresees
  "resulting software" if its notice travels with it and nothing made with it harms an animal; terms in
  `packaging/licenses/general_mouse_topview-MODEL-LICENSE.txt`. If a dataset author objects, withdraw it and ship
  one trained on CC BY data only.

**Session 28 (2026-12-01): P6, the learned finder** (`docs/PARITY.md` sections 14-15; the owner asked for P6, then
release; all measured):
- **White mice on white bedding are found.** A small network (2.1 M weights, trained on DAMM's outlined mice, CC BY)
  says per pixel how likely it is a mouse's body; the tracker uses that map instead of the difference from the empty
  arena when, on 30 frames spread over the video, brightness clearly fails ("auto", the default; no setting).
  DAMM's three white mice, with that set-up held out of training (one clip, 5.8 s judged by a person): found 84% of
  the person's mouse-frames (brightness 0%), centre p95 15% of a body length, names right 95%, no unlisted name
  change.
- **Nothing that worked changed.** 64 distinct videos (Sturman's 44, the owner's six, BehaviorDEPOT, DAMM, UDMT):
  brightness kept on all but the white mice; recorded results identical; drawn suites as recorded. One fix on the
  way: the first rule took a drawn glare spot for a white mouse.
- **Gap 21 fixed:** a rig where something "reaches in" on most frames sampled for the empty arena gets the narrow
  watched band without a setting (diazepam rig: 0% found before; now every one of 40 checked frames on each of 8
  videos, not whole tracking). Recorded as `narrow_band` ("on"/"off"), so a run repeats exactly.
- **Speed:** with the learned finder 24-26 frames per second for one video on 4 processor threads (30-33 on all 16;
  bar 30), brightness 81-108.
- **Not met / not done:** CalMS21 unchanged ("auto" keeps brightness there; forced, the learned finder finds the white
  intruder less, 74% against 87%); DAMM's infrared pair would be better with the learned finder but "auto" keeps
  brightness; no manual choice in the application.
- In the application: the Check step says when the animal is found "by how it looks"; the methods paragraph says
  when the learned finder or the narrow band was used; the run record stores the choice (`tracker.finder`,
  `tracker.band_narrowed`). Old run records reproduce by brightness.
- **Release candidate 0.1.0 for Windows built** (`dist/Vole-0.1.0-setup.exe`, 368 MB; installed 909 MB; release
  notes `docs/RELEASE-NOTES.md`). Independent review of P6 and release readiness: pass with fixes, all acted on
  (band narrowing and the finder's checksum recorded so runs repeat exactly; version 0.1.0 so old batch results are
  not reused; the build refuses to run without the finder; numbers in these documents corrected). Full fast test
  suite and sample tests pass; harness recorded (single 2 bars missed, assay 8, as before); install check passed
  (`eval/results/install_check/2026-12-01.json`: quiet install, the installed copy's self-check on Sturman's EPM_6 in
  177 s from another folder without Python, finder, splitter and PyTorch run inside it, uninstall clean). Check step
  seen on screen with the new sentences (`eval/out/finder/check_white3.png`).
- **Milestone 7 on Windows: done as far as it can go without the owner.** Still needed before any public release
  (design section 16): a hosted repository (macOS, Linux), an FFmpeg build without the GPL encoders or a licence
  decision, code signing, the name. Not done: a clean-machine install (no Windows Sandbox here); the owner's own
  first-use test (the milestone's amended proof).
- **Next:** the owner tries the setup program; then, if wanted: the DAMM infrared case for "auto", the light mouse on
  light bedding (CalMS21), mount.

**Session 27 (2026-11-30/12-01): mice that touch** (`docs/TOUCHING.md`, approved by the owner; all measured):
- **How big the problem was.** Names were safe (no unlisted name change anywhere) but the installed program had no
  learned identity: UDMT's three look-alike mice left 51 of 117 contacts (44%) to the user. Positions while touching
  stay usable (found 91-98%; centre error 1.4 times that apart on UDMT). Social measures against an expert (CalMS21,
  10 test videos, 48 min, fetched one by one from the 28 GB zip): **investigation F1 0.732 from Vole's own tracking
  and pose against 0.877 from the dataset's points, mount 0.429 against 0.871**; the nose inside the other mouse on
  15% of touching moments. On CalMS21 most listed contacts come from losing the white mouse on light bedding (and its
  head cable), a finding problem.
- **Names over the whole video** (`pool_chains`): after the exam, stretches joined by certain contacts decide
  together. UDMT: GPU 0 of 117 listed (was 8), names right on all 94 of the person's frames; processor 6 (12 from
  the same training without it); drawn sets safe (no unlisted wrong name; identical mice: the look stays out).
- **A learned splitter of touching mice** (`vole.tracking.split`, trained on DAMM's outlined mice, CC BY): held-out
  touching pairs IoU 0.987 against 0.866. In the tracker it shapes only what is reported (position, outline, pose
  crop); names keep the classical split (deciding names it listed more contacts). UDMT centre while touching 3.5% of
  a length (p95 11.2%) against 4.6% (15.2%), listed and names unchanged; nose on the other mouse 10.2% (was 14.5%).
  Off for a dark and a light mouse together.
- **Nose on the other mouse left out** of the social nose measures, reported as "Nose on the other animal: left out".
- **The installed program carries PyTorch** (processor build; `build/pkgenv`, `build_windows.py --with-torch`):
  setup 360 MB (was 212), install check passed (training step and splitter run in the installed copy).
- Not done: answers carrying over on Review (the look now decides nearly every contact on UDMT); the light mouse on a
  light floor (CalMS21, DAMM infrared and white mice), which needs a learned finder (P6); mount; a second real video of
  look-alike mice.
- **Next:** P6, a learned finder (also the light mouse on light bedding), then release; or rerun CalMS21's judge
  after P6.

**Session 26 (2026-11-30): P5, D3-D5, motifs of the pair, merging syllables** (`docs/PARITY.md` sections 12-13; the
owner chose these; all measured):
- **Merging syllables into actions: checked, not built.** Trees cut after fitting lose agreement with Sturman's raters
  at every cut and weaken the diazepam effect; fitting 10 states sharpens boundaries (0.29, keypoint-MoSeq 0.26) but
  halves agreement with people (AMI 0.024 against 0.047). The 20-state default stays
  (`docs/notes/fewer-syllables-trade-behaviours-for-boundaries.md`).
- **Posture and gait (D5), in the application:** spine bend, stretch, width, time stretched or bunched, and stride
  frequency and length from the sway of the nose and hips during straight walking (no paws). Posture agrees between
  the lab's DeepLabCut points and Vole's (ICC 0.79-0.93, bend while walking 0.67). Stride about 4.3 Hz, rising with
  speed; diazepam slows stride (4.84 to 4.23 Hz) and lengthens it at unchanged speed. Per-animal stride needs about
  10 s of straight walking. In the Behaviours window's group comparison and `posture_gait.csv`.
- **Motifs of the pair, in the application:** a pair as one subject, features of the two together sorted so names do
  not matter. On CalMS21 against an expert: NMI 0.30 (one animal's patterns 0.10), fits agree ARI 0.77, mount 0.87
  F1 joined, 1 false alarm in 40. "Motifs of the pair" in the Behaviours window for two-animal videos.
- **Pose for touching animals (P5): not shipped.** The network also given the tracker's ellipses of this animal and
  the others: jumps to a touching neighbour fell 44% on MARS but 12-14% on two unseen labs (bar: half), and real
  videos showed no gain (`docs/notes/telling-the-pose-model-where-the-neighbour-is.md`). Found on the way: the
  shipped model C puts the nose inside a touching neighbour's outline more often than model B (UDMT 14.5% against
  11.4%; DAMM clips 1.6-6.3% against 0.2-5.0%).
- **Grooming from the picture (D4): not wired in.** Motion inside the animal's cut-out by body region: open-field
  grooming kappa 0.602 to 0.617 (people 0.683), plus maze unchanged
  (`docs/notes/grooming-from-motion-inside-the-body-adds-little.md`).
- **A movement description learned without labels (D3): not in the application.** Pretrained on 505 recordings of
  another lab; moving a rearing classifier from the open field to the plus maze with 20 labelled bouts: kappa 0.13
  to 0.26 (people 0.69); grooming carries over without it (0.81 after 5 bouts, people 0.87)
  (`docs/notes/a-pretrained-movement-description-does-not-carry-rearing.md`).
- **Fixed, found on screens:** the Groups step could not compare motifs of the pair (it counted animals, the motifs
  are per video; now video by video, each animal's own measures averaged over the pair); an effect size's interval
  could read in the trillions when a resample drew equal values that differed by rounding (now no spread).
  Screens: `eval/tools/behaviour_screens_s26.py` (drawn videos).
- **Model B for social tests: checked, not switched.** On labelled pictures of touching mice neither model saw, C is
  level with B (MARS) or better (SLEAP home cage); on UDMT, B's nose is better by eye on about 2% of touching moments.
  C stays the one model (`docs/notes/telling-the-pose-model-where-the-neighbour-is.md`).
- **Next:** release (milestone 7), or P6 (a learned finder).

**Session 25 (2026-11-30): parity loose ends and P4 begun** (`docs/PARITY.md` section 11, all measured):
- **Speed (P-bar 4) met:** model C on the processor alone, 166 frames per second per animal on the owner's
  plus-maze video (bar 30). The packaged build and setup program are rebuilt with model C; install, self-check
  and uninstall passed.
- **A third unseen lab:** SLEAP's `mice_hc` (white mice in a home cage). Vole B: nose 7 px, ears 13, tail base 10
  (mice about 165 px). SuperAnimal fails there: its detector finds 26 of 592 mice, and on Vole's boxes its points
  scatter (80-105 px). P-bar 1 holds on three labs (ears on Parenting excepted); no fourth open lab exists.
- **Benchmark fix:** SuperAnimal's own detector misses were counted as "missed 0" (DeepLabCut's padding); the
  errors were right, the counts were not. It misses 78 of 1,792 mice on Labouesse and 189 of 377 on Parenting.
- **Few labels on a second lab (Parenting):** Vole from model B ahead of SuperAnimal fine-tuned and DeepLabCut at
  10, 25 and 50 frames; SuperAnimal fine-tuned 0.2-0.3 px ahead at 100 and 200.
- **Doubt (P-bar 5), on still pictures:** the model's own peak height ranks large errors with area under ROC
  0.84-0.86 on three labs; flagging 10% of mice catches about half of the large errors. Two guesses are nearly
  as good as eight. Signals over time not testable (no labelled set has its videos).
- **Adapting without labels:** the general model labels a lab's own pictures, keeps what it is sure of, trains
  3 minutes further: head and tail points reach what 10 hand-labelled frames give (Labouesse 3.41 to 3.29 px,
  Parenting 8.33 to 7.18; 10 labels 3.31 and 7.06). It does not learn a lab's own body points.
- **In the application:** Review lists, for a pose run, the 20 moments the model was least sure of the nose or the
  tail base (low peak, point left out, or the two run together), least sure first (`vole.pose.doubt`).
- **In the application:** "Adapt the model to these videos" on the Run step (training add-on and a graphics card;
  not in the packaged build): about 3 minutes, the adapted model becomes the one in use. On BehaviorDEPOT's
  novel-object video against the authors' DeepLabCut: large errors about halved, exploration unchanged (kappa
  0.922 to 0.923). The general model's `.pt` now sits beside its `.onnx` (written by `ship_general.py`).
- **Movement syllables in the Behaviours window** ("Find: Movement syllables", `vole.behaviour.syllable_patterns`):
  at most 20 syllables from the pose points, shown and exported like window patterns. The 20-state default,
  chosen on Sturman and diazepam, replicated on the yohimbine set: vehicle against 6 and 3 mg/kg p = 0.0005 (the
  test's floor), 13-15 of 19 syllables differ, 1 false alarm in 40 random splits of vehicle mice. The sparser
  prior (D-bar 3, boundaries) was not built: the fixed default passed the replication.
- **Fixed:** the Behaviours player drew the tracking for the frame requested rather than the picture on show, so
  after a jump the outline sat beside the mouse.
- **Next:** release (milestone 7: rebuild the packaged build, macOS/Linux need a hosted repository, an FFmpeg build
  without the GPL encoders, code signing) or P5-P6 (pose for touching animals, a learned finder).

**Session 24 (2026-11-25): a plan to match DeepLabCut, SLEAP and keypoint-MoSeq, approved (before release); work begun.**
- Approved with: GPU allowed, downloads and test installs of the other tools allowed, 3-D, rats and live mode out
  of scope, no letters to authors, non-commercial data and weights allowed for this internal tool
  (`docs/notes/licence-boundaries.md`). Progress, measured: `docs/PARITY.md` section 10.
- Built: the benchmark (`eval/tools/parity/`: test sets in one 27-point naming, SuperAnimal, DeepLabCut, SLEAP and
  keypoint-MoSeq in their own environments under `eval/envs/`, not in git), training on many sources with
  pseudo-labels (`train_general.py`, `pseudo.py`), starting a model from another by point name
  (`TrainSettings.init_from`), movement syllables (`vole.behaviour.syllables`, not in the application).
- Measured: on two labs neither saw, Vole's network trained on the open corpus matches or beats SuperAnimal on
  nose, ears and tail base (3.1-3.3 px against 4.2 on Labouesse); the tail end is lost by Vole's two-body-length crop.
  On Sturman, syllables (Vole's or keypoint-MoSeq's) line up with the raters less than Vole's present patterns.
- Measured (session 24, second part): Vole's syllables meet D-bars 1-2 (against people 1.5-2 times keypoint-MoSeq's,
  fits agree as well); D-bar 3 (boundaries) not met, the cause is granularity (31 syllables in use against 13-16).
  Few labels on Labouesse (10-200 frames): Vole from the general model is ahead of SuperAnimal fine-tuned,
  DeepLabCut and SLEAP at every size but one (200 frames, 0.09 px behind), training in about 3 min.
- Tools added: `eval/tools/parity/syllable_boundaries.py` (D-bar 3), `syllables_diazepam.py` (D-bar 4:
  export, vole, kpms, score), `eval/tools/diazepam.py pose` (pose points on the 32 diazepam videos),
  `train_general.py --body-lengths` (crop width, stored on the model card as `crop.body_lengths`).
- Measured (session 24, third part, 2026-11-28): D-bar 4 (diazepam) met for "effect found" and "no false alarms";
  a wider crop brings back the tail end but no measure needs it, so the shipped model keeps two body lengths at
  256 px; the larger "m" network gains under 1 px for 2.4 times the work, so it is not distilled.
- **The application's general pose model is replaced** by model C: Vole's small network trained on 22,509 mice
  from 19 sources (all of TopViewMouse-5K, Labouesse, Parenting, the Chan lab, MARS, the Bohacek lab's
  pseudo-labels), cut to the 11 points labelled in at least 7 sources (nose, head midpoint, neck, ears, centre,
  midsides, hips, tail base; was 5 points). Its card says non-commercial use only and credits every source.
  Nothing is held out, so the card, the pose-model description and the results' nose note give the error a
  model trained the same way (B) measured on two labs it never saw: nose 3.3 and 7.3 px (6.3 and 5.3% of the
  animal's length). Checked on BehaviorDEPOT's novel-object video (a lab neither model saw; against the authors'
  DeepLabCut, no person): exploration kappa 0.925 (old model 0.921), ears closer, nose median 0.23 cm (0.22).
  Self-check passes on the owner's plus-maze video. Installed by `eval/tools/parity/ship_general.py`; the old
  model is kept in `eval/out/parity/models/shipped_3lab_backup/` (not in git). The packaged build is not rebuilt yet.
- Note: the fast tests now take about 12 minutes, not 25 s; nearly all of it is learned identity training in
  the several-animal tests (about 150 s each on the graphics card).
- Earlier the same day, before approval:
- The owner asked for Vole at the level of DeepLabCut and SLEAP in pose and of keypoint-MoSeq in phenotyping, and
  whether a model equivalent to SuperAnimal-TopViewMouse is possible. Plan: `docs/PARITY.md` (pose P0-P7, phenotyping
  D1-D5, bars set before building, decisions for the owner in its section 8). Evidence:
  `docs/research/pose-and-discovery-parity-survey.md`.
- Found: SuperAnimal's method can be rebuilt, its data cannot (2 of its 13 sources are openly licensed, both already
  in Vole). The largest open source is the Bohacek lab's own DeepLabCut output on 700+ CC BY recordings (pseudo-labels).
- **Measured:** trained without the DeepLabCut open-field lab, Vole's network averages 14.1 px on that lab's 1,065
  labelled frames (nose 8.8, tail base 6.1, ears about 20) against SuperAnimal's published 4.88 px with the same lab
  held out (`eval/results/parity/dlc_openfield_zero_shot_without_dlc.json`). The zero-shot gap is real and is data.
- Nothing in the application changed. Waiting on the owner's decisions (plan section 8) before P0.

**Session 23 (2026-11-25): milestone 7 (release) begun, on Windows.**
- **Setup program** (`packaging/setup_vole.py`, built by `build_windows.py` into `dist/Vole-<version>-setup.exe`,
  202 MB): installs for the current user without administrator rights to %LOCALAPPDATA%\Programs\Vole, Start-menu and
  optional desktop shortcut, an entry in Windows' installed apps; installing again replaces the application and keeps
  results and settings. `Vole.exe --uninstall` removes shortcuts, entry and folder (only a copy the setup program made;
  refuses any other folder). Our own small program, not Inno Setup; unsigned, so Windows warns.
- **Checked** (measured, `eval/tools/install_check.py`, `eval/results/install_check/`): installed quietly, the installed
  copy's self-check on Sturman's EPM_6 passed from another folder with Python and uv removed from PATH (378 s, pose
  model included), uninstall removed folder, shortcut and entry and kept the settings. Not a clean machine (no Windows
  Sandbox here); the setup window itself was not clicked through by me.
- Run step: Start now sits above the choice of points (it was below the fold).
- **Removed at the owner's request** after trying them: the in-app help, the first-run guide band and the example
  video ("Try the example video" did not work for the owner; not diagnosed, since all of it was removed). The owner
  judges the application intuitive enough without them, so the design's "in-app help, sample data, a first-run
  walk-through" are dropped from milestone 7, and its proof "a person new to it reaches a plus-maze result unaided"
  now rests on the owner's own test.
**Next:** macOS and Linux need a hosted repository (design section 16, item 3); an FFmpeg build without the GPL
encoders and code signing before any public release (item 4 and section 15); milestone 6's finishing work (item 0).

**Session 22, second part (2026-11-25): first real videos for novel object and T-maze, and a plus maze from a
fourth lab** (BehaviorDEPOT's demos 6, 5 and 3; the reference is their DeepLabCut and BehaviorDEPOT's own
analysis, **not a person**; `docs/notes/behaviordepot-demos-object-tmaze-plus-maze.md`):
- **Novel object:** the shipped general pose model's nose a median 0.22 cm from theirs on a set-up it never saw;
  exploration 40.6 s against 40.3 s, moment kappa 0.92 (the outline's nose alone: 34.0 s, kappa 0.82).
- **T-maze:** first choice the same on 9 of 12 trials (after the fix below; the three others are half-entries near
  the junction that DeepLabCut's single point counts and Vole's 85% rule does not); the arms must be drawn out to
  the far wall's foot (drawn tighter: 6 of 8). Doors the experimenter moves were found as the animal while the
  mouse was out of the maze (about 130 s).
- **Plus maze, on BehaviorDEPOT's own zones:** zone the same on 98.8% of seconds, body centre 0.47 cm from
  their point, open-arm time 265 s against 264 s; closed-arm time 130 s against 157 s because Vole lost a
  mouse resting at closed-arm ends for 43 s. **Fixed the same session:** the ground around the elevated maze
  turning lighter was taken for a hand; faint change crossing the watched band no longer costs the animal's
  position (the frame stays marked, so trial starts still wait). Found 88.7 -> 97.9%, closed-arm time 154 s against
  157 s, open 277 s against 264 s; every other real and drawn check unchanged or slightly better
  (`docs/notes/a-flickering-light-is-not-a-hand.md`). Their stored calibration
  (23 px/cm) was wrong for the video and made Vole find the mouse on 7% of frames until the scale came from
  the mouse.
**Next from here:** doors and slots the experimenter moves (a T-maze run's window should start
after the door); a T-maze arm template that reaches the far wall's foot, or a warning on the Arena step.

**Session 22 (2026-11-25): B6, the independent review of the Behaviour milestone** (fresh context, Opus, medium
effort): **pass with fixes**, acted on. Sound: the time grid from timestamps, Hedges' g and its interval, the
permutation tests (whole animals shuffled), Benjamini-Hochberg, the JSON trees, pair features for the right animal,
CalMS21's official split, licences. Fixed:
- a classifier file that was moved or deleted made the saved session drop **every** behaviour and hand scoring
  (and the next save made it permanent): opened classifier files are now copied into `classifiers/`, and a missing
  one leaves the rest intact and says so on opening;
- two animals of one social video counted as two videos for training and for the held-out check (one animal held
  out while its cage-mate trained): folds are now by recording, training needs two videos, and a video counts as
  learned from if any of its animals was;
- values on videos a classifier learned from went into exports and the group table unmarked: `behaviours.csv` and
  `behaviour_bouts.csv` have `learned_from_this_video`, and the group table notes how many of each group they are;
- the card's held-out kappa chose the smoothing on the videos it was judged on (on random data, 3 videos: 0.01-0.08
  instead of 0): now nested. The Sturman evaluation already chose it without the test video; its numbers stand;
- discovery in the application ignored the analysis window (hand placing the animal included): now each subject's
  window; names given to patterns are cleared when discovery runs again (numbers are arbitrary per fit); features
  are those every subject has;
- training with the behaviour on one video only failed with words that did not say what to do: now asked for on two
  videos before Train is offered;
- words: head dip on the zero maze is now "not known" (checked on plus mazes only), the grooming rule's text and
  citation, the Train button's tooltip;
- behaviour exports now carry a run record (`behaviours_run_record.json`: version, code revision, feature version,
  each rule's settings or classifier fingerprint and card, the videos it learned from, each subject's video
  fingerprint and window, discovery's settings).
Plan bars **not met**, said plainly: on the diazepam open field discovery did **not** find the dose effect (overall
p = 0.055, no pattern after correction; centre time alone reached p = 0.039); keypoint-MoSeq was not run as a
reference; speed was measured for features only (0.13 s for 10 minutes), not for a whole detection or training on
a real study; the Behaviours window was not run scripted on Sturman's videos against the headless numbers; the plan's
data model (track format 3 with behaviour layers and `p:<behaviour>` signals) was not built: behaviours live in the
session and its exports. Still open from before: classifiers transfer poorly between apparatus; no pre-trained
classifier ships (no CC BY labels); patterns cannot be hidden; nobody has used the window by hand.
Harness recorded after the fixes (tracker untouched): the drawn tests miss the same bars as before (2 single, 8 assay). Packaged build rebuilt (193 MB zip) and its self-check passed on the first plus-maze video (118.7 s, pose model included). Tests: all behaviour and application tests pass (the full suite now takes over 10 minutes on this machine: the several-animal tests' set-ups take about 150 s each).
**Next: milestone 7 (release), with milestone 6's finishing work (item 0) beside it.**

**Session 21 (2026-11-24): second review against the owner's notes, approved and built** (`docs/REVIEW-2.md`; its
"Progress" section lists what was built and checked). In short: batch runs survive a sleeping computer and silent
stages, name every stage, restart a video at most twice, leave when the window is gone, share the graphics card
(`docs/notes/batch-runs-must-survive-sleep-and-silence.md`); head and tail swap far less (gap 2b); every list opens a
second before its stretch; pose points are drawn for every animal; Review is the one place to watch (zone filled and
named, speed, differences with a hand scoring, a labelled MP4), Validate the place to measure (the blind check,
scoring by hand, tracking by hand); the Behaviours window has three steps (Behaviours, Watch with patterns on the
video and bouts in context, Groups: what separates two groups against the chance line, at least three animals a
group); DeepLabCut can be run from Vole in the user's own installation (own project or SuperAnimal-TopViewMouse) and
a folder of results imported at once. Unchanged results checked: the owner's plus-maze videos and Sturman's open
fields, identical; after the head-and-tail change, every zone measure of Sturman's 44 videos identical, the drawn
tests miss the same bars as before (2 single, 8 assay), several mice unchanged (DAMM 75-94% found, names right
73-90%; UDMT 8 of 117 contacts listed; none unlisted on either), packaged build's self-check passed. Nobody has used the new screens by hand; DeepLabCut was run only with a stand-in (none installed).
Left: DeepLabCut multi-animal files give the first animal only; compartment tests still watch on Validate (their
Review has no player); patterns cannot be hidden.

**Session 20 (2026-11-21): the application reviewed against a user's feedback and improved** (`docs/UX-REVIEW.md`,
approved by the owner; what was built is in its "Progress" section). In short: earlier work offered on the Videos
step and the table types like a spreadsheet; Group plus columns of the user's own; the tests as a catalogue; a
fit of its own for a video where the maze moved, and a drawn scale line for arm mazes; the Check step as a
gallery of close-ups over all videos; one clear choice of how points are found, and Stop; Review as a numbered
to-do with pose points drawn; a tidy results folder with a READ ME; a player in the Behaviours window with bouts
judged by eye, and pattern clips. Measured for it: counting the plus-maze centre as "not in an arm" raises centre
time by a third to a half on the owner's videos, so "time with the body centre on the centre" is now exported
beside it (definitions bumped: plus maze 2, Y-maze 3, T-maze 2); the pose model runs on the graphics card when
PyTorch and a GPU are there, 88.9 s -> 14.0 s on a 5.5-minute video with identical points
(`docs/notes/pose-model-on-the-graphics-card.md`). Nobody has used the new screens by hand.

**Session 19 (2026-11-20): the owner asked to plan deep phenotyping before milestone 7.** Planned, not built: `docs/PHENOTYPING.md` (a milestone "Behaviour", phases B0-B6, before milestone 7), from a survey of the existing tools, their licences and the open labelled data (`docs/research/deep-phenotyping-survey.md`). Waiting on the owner's approval of the plan and its order. Milestone 7 now follows the Behaviour milestone.

**Approved by the owner the same day; B0 and B1 done (session 19):**
- B0: Sturman et al. (2020)'s own figures read (PMC full text): their rearing classifier (13 DeepLabCut points,
  leave-one-video-out) agreed with the raters on 86 ± 3% of frames; their head-dip rule correlated with people's
  counts at r = 0.92 (5 videos); they did not classify grooming or stretches. Diazepam and CalMS21 not downloaded
  yet (their phases).
- **Tracker signal `body_motion`** (`tracking/classical/motion.py`): share of the body whose picture changed over
  0.2 s, the body's travel removed. Positions unchanged, checked: the owner's three plus-maze videos identical
  (every measure), harness `single` the same 2 bars missed, Sturman's 20 open-field and 24 plus-maze videos against
  DeepLabCut identical to the record. Speed unchanged (6.7x real time on the plus-maze videos).
- **Features** (`vole.behaviour.features`): on a 30-per-second grid from the timestamps, in body lengths and
  seconds, outline, pose and pair tiers, windowed mean/SD/min/max over 0.1-2 s; 0.13 s for a 10-minute video.
- **Rules** (`vole.behaviour.rules`): head dip / rearing against the wall (nose past the floor's edge), grooming
  (slow and round), stretch-attend (Holly et al. 2016). **Against Sturman's three raters**, thresholds chosen
  leaving each video out: per-video seconds of head dips (ICC 0.87-0.96, people 0.82-0.94) and of plus-maze
  grooming (0.98-0.99, people 0.98-0.995) agree as well as people do; moment kappa below people's (0.61 and 0.78
  against 0.76 and 0.87); bout counts too high. Not usable: open-field grooming (kappa 0.33), rearing against the
  wall (seconds ICC 0.39-0.65 against 0.80-0.94), Holly's stretch-attend as published (111 s found against
  24-40 s). `body_motion` does not mark grooming. See `docs/notes/behaviour-rules-against-three-raters.md`.
  Not in the application yet.
- **B2 done: classifiers headless** (`vole.behaviour.classify`): gradient-boosted trees (scikit-learn, BSD, now a
  standard dependency, 27 MB) on windowed features; smoothing (averaging, threshold, gap, minimum bout) and held-out
  agreement from k-fold by video, written into the classifier's card; saved as JSON with the trees as arrays and run
  with NumPy only (ONNX conversion of these trees failed in skl2onnx; a test pins NumPy's answers to
  scikit-learn's); behaviour measures (seconds, %, bouts, mean and longest bout, latency, per minute).
  **Against Sturman's raters, leave-one-video-out, outline features only:** supported rearing in the human range
  (kappa 0.85 against 0.87; seconds ICC 0.87-0.94 against 0.80-0.94; bout counts 0.94-0.95 against 0.92-0.95);
  plus-maze grooming seconds 0.99 against 0.98-0.995; below people: unsupported rearing (0.54 / 0.70), open-field
  grooming (0.58 / 0.68), head dips (0.66 / 0.76), stretches and plus-maze rearing (5 videos too few). Learning
  curve: supported rearing 0.83 from one video; grooming and unsupported still rising at 16. **Transfer between
  apparatus fails** (rearing kappa about 0 either way). See `docs/notes/behaviour-classifiers-need-the-users-own-videos.md`.
- **Pose points help behaviours of the head** (the general model's ears, nose and tail base, leave-one-video-out):
  head dips kappa 0.66 -> 0.77 (people 0.76), supported rearing 0.87 (people 0.87), unsupported rearing 0.61
  (people 0.70; seconds per video ICC 0.90-0.95 against people's 0.91-0.94); grooming unchanged (0.60 / 0.85),
  stretches not better. Same note.
- **B3 done: the Behaviours window** (`app/behaviours_window.py`, opened from Results by "Find behaviours..."; the
  session's side in `app/session_behaviours.py`, the library's in `vole.behaviour.workspace`): add rules (each with
  how it did against people, poor ones marked not recommended), open a classifier file, teach a new behaviour; score
  behaviours by hand (the person ticks which behaviours they watch for: only those get a scoring), train in a
  thread with the held-out agreement in words, suggested stretches where the classifier is least sure, save a
  classifier; per video a strip per behaviour (software, and the person beneath), the measures, and the comparison
  with the person, refused as evidence on videos the classifier learned from. Export writes `behaviours.csv` and
  `behaviour_bouts.csv`; the methods text gains a sentence per behaviour; saved sessions keep everything (trained
  classifiers as files in `classifiers/`). Screens built by a subagent on the tested session layer, looked at in
  both themes (`app_screens.py --maze bh`). One animal in an open arena at first (pairs added in B4). Not tried by a person.
  The window now suggests the pose model, with the measured gain, when the videos have no pose points.
- **B4 done: pairs.** With two animals, pair features are named for "the other" (distance, nose to nose / body /
  tail base, facing, closing speed, the other's speed, its nose to this animal's tail base); each animal of a social
  test is a behaviour subject of its own; exports say the animal and whom a behaviour was directed at, and warn while
  contacts are unchecked. **CalMS21** (CC BY, the dataset's own pose, test mice never seen): investigation F1 0.85,
  mount 0.92, attack 0.66 (published: 0.84, 0.90, 0.75); mean 0.81. See `docs/notes/pair-classifiers-on-calms21.md`.
  Not measured: Vole's own tracking of those videos (28 GB not downloaded); three or four animals have no pair
  features (their own only).
- **B5 done: discovery without labels** (`vole.behaviour.discover`: sticky hidden Markov model over posture and
  movement features, 5 fits from different starts, agreement between fits and patterns that recur, groups compared
  animal by animal with permutation tests, Benjamini-Hochberg and an overall test of transitions; in the Behaviours
  window as an exploratory card, groups from the Videos step, exports `patterns.csv`, `pattern_use.csv`,
  `pattern_bouts.csv`, methods sentence). Measured: on Sturman's open field the patterns match people loosely (NMI
  0.14; supported rearing best, 49% of it at 61% precision; unsupported rearing not at all; fits agree ARI 0.51). On
  the diazepam open field (32 mice): saline against 3 mg/kg overall p = 0.055, no pattern after correction, about as
  strong as the classic measures there (centre time p = 0.039, distance p = 0.078); false alarms 0 of 40 on halves of
  the saline mice. See `docs/notes/discovered-patterns-are-not-named-behaviours.md`. Not saved with the session
  (found again on request). **Next: B6, the independent review of the Behaviour milestone; then milestone 7.**

0. **Milestone 6, finishing** (section above): the review burden is now the problem, worst on real video (70% of
   contacts on UDMT's three mice before the faint-region rule; 44% after it without learned identity, 7% with it
   on a GPU, 16% on the processor alone; five mice 57%). Done in session 18: the reruns on the current tracker,
   DAMM's clips, black and white mice together. Next: five mice: why the look does not learn (more contacts,
   shorter stretches); splitting lying mice by shape; screens of the Check step's new choice (`app_screens.py --maze
   so`); a real 2-4 look-alike mouse video from another lab with a person's names (none open found). More real data: UDMT's 5-mouse videos have the same annotations (beyond the 4 animals Vole follows), and
   idtracker.ai's mouse videos with full ground truth (Google Drive, no licence stated: ask the authors). Pose
   inference on the GPU (ONNX Runtime: the DirectML build stops at 1.24, the CUDA build replaces the normal package;
   to be decided with packaging). Then milestone 7 (release).

**The owner will not provide videos, hand scoring or manual tracking (said 2026-11-18, session 13).** Accuracy
against people comes only from public datasets with a person's scoring, fetched from trusted sources (the
authors' Zenodo, OSF, Figshare, Dryad or GitHub records) under an open licence, without asking first; check
the licence and record it in `docs/research/` and `docs/notes/licence-boundaries.md`. The owner's own sample
videos stay as they are (assumed arm lengths remain assumptions and are labelled so).

1. **Public scored data for what has none**: exploration (novel object, three-chamber), Y-maze
   alternation, zero maze, water maze, Barnes maze, T-maze, place preference (freezing found in session 14:
   BehaviorDEPOT's demo data; its novel-object and T-maze clips are real videos without a person's scoring,
   a first run of those tests on real video, and its four-rater freezing scorings have no video).
   Next with the BehaviorDEPOT clips already downloaded (`eval/data/behaviordepot/`, each with the authors'
   DeepLabCut tracking, nose included): the general pose model's nose on demo 6 (novel object, a fourth lab)
   against their DeepLabCut nose, and Vole's exploration from both; the T-maze on demo 5 (first real T-maze
   video); the plus maze on demo 3 against their DeepLabCut body centre (as `sturman_dlc.py`). Searched in session 12 without
   success for most; search again for each, wider (data papers, benchmark sets such as those in the
   DeepEthogram, SimBA, BehaviorDEPOT and Phobos papers, and their licences). Candidate for freezing and the
   light/dark box: von Ziegler et al. 2024, Zenodo 11235068 (CC BY 4.0, 15.2 GB, DeepLabCut tracking, no
   hand scoring): download when it answers a question.
2. Hand-score proofs on the owner's own videos (plus maze, Y-maze, tail suspension) will not come; their
   AI blind labels stay the reference there, and the reports say so.
3. **Milestone 5, finishing** (see the section above): the general model has three labs (session 15). Further
   openly licensed hand-labelled top-view sets were not found (the large pooled ones are non-commercial); add one
   when found, taking only the points whose meaning matches (nose, tail base), and judge it with the four checks
   of session 15. Milestone 6 (several animals) was built in session 16 (section above). Offered to the owner, not started: draw the pose model's ears and tail base on Review and Validate, and
   mark which frames' nose came from the model.
4. Left over: re-tracking a stretch (the last milestone 2 part with no screen); forced swim on a video with
   several cylinders; speed to 5x on one core (4.6x now; 5.6x with cores free); a setup program; the packaged
   build on a second computer (and rebuilt: not rebuilt in session 12); the snapping of the plus-maze outline
   to the maze's edges (gap 2); screens of Validate for forced swim and freezing; batch-written files name the
   mice by compartment (Export uses the typed names; left, because names in the batch request would make a
   rename analyse the video again).
5. Milestone 1 proofs still missing: agreement with a person's scoring of the plus-maze videos;
   the "on a line" frames of the blind check remain unjudged.
6. ~~The smaller size limit judged against the animal's own size~~ looked at in session 12: it cannot
   help (the own size is learned only from regions that passed the limits); the Check step's length
   warning was added instead.

## Milestone 4 closed (2026-11-18, session 12)

Independent review (fresh context, Sonnet at medium effort): **pass with fixes**. It ran the tests and lint,
recomputed open-field measures with its own code on six scripted paths (entries, latency and distances
equal; centre time equal on 5 of 6, 0.2 s apart on one, not chased), built, saved and reloaded a test
headless and tried to break the builder. Acted on: every wording problem and both builder crashes (table
above). The exceptions to the milestone's proof (design section 13: "each measure tested against a worked
example from its cited definition; Sturman open-field and forced-swim results compared with the human
scoring available"):
- **Open field was never compared with a person**: Sturman's people scored rearing, grooming and jumping,
  not position; the open field was compared with DeepLabCut tracking instead (20 videos). Rearing waits for
  pose mode.
- **No real video** for the zero maze, water maze, Barnes maze, T-maze or place preference; the Results
  step says so for each.
- **Freezing's threshold (0.5) is provisional**, said on screen and in the methods text. *(Session 14: replaced,
  checked on two real videos against a person; see the freezing row.)*
- Many measures (latencies, speeds, distances in a zone, the builder's list) carry a plain definition but no
  citation; the reviewer found nothing wrong in the conventions that are cited.
- Not recomputed independently by the reviewer: zero maze, light/dark hidden-zone rule, water maze, Barnes,
  place preference, T-maze trials, freezing, forced swim (each has worked-example tests).

## Session 15 (2026-11-19): the general pose model grown to three labs

- **New data:** the Chan lab's open-field labels (Zenodo 4556331, CC BY 4.0; 1,627 frames, 46 recordings,
  tethered mice). Not usable for a shipped model: SuperAnimal-TopViewMouse-5K (non-commercial), MARS (CC BY-NC).
- **Labs disagree on where "the ears" are** (behind the nose by 0.08 to 0.33 of the length, and the Chan lab's
  near the shoulders); a model trained on all of the Chan lab's points put the ears at the shoulders when the
  mouse dipped its head over a plus maze's open arm (11-15% of frames off by a tenth of the length, against
  3.5%), with 2,000 or 4,000 steps. Rejected. Trained instead on the Chan lab's nose and tail base only
  (`eval/tools/pose_general.py --chan-points`, the default), 4,000 steps: **shipped**.
- **Measured, new model against the two-lab one** (reference: a person where said, otherwise another program;
  errors as a share of the nose-to-tail-base length):
  - Held-out Chan recordings, **against the person's labels**: nose median 2.3% (2.5%), 90th percentile 13%
    (26%); sure of the nose in 100% of frames (95%).
  - Held-out DeepLabCut and Labouesse mice: 3.66 px and 3.22 px (3.86, 3.33).
  - `movement` plus maze (SLEAP): nose median 2.5% (2.1%), 90th percentile 4.4% (4.1%), off by a tenth 0.6%
    (0.9%); between the ears 3.2% of frames off by a tenth (3.5%); tail base better in the worst frames.
  - BehaviorDEPOT novel object: nose median 2.7% (2.7%), 90th percentile 3.9% (4.2%). T-maze with an implant:
    nose 90th percentile 10.5% (13.1%), sure of it in 97% of frames (92%).
  - Sturman open field (DeepLabCut, 5 videos): within 0.01 cm on every video.
  - The owner's three plus-maze videos: sure of the nose in 87-89% of found frames (82-86%).
  - Files: `eval/results/pose/` (`*_3lab_nt*`, `transfer_bdepot.json`, `transfer_movement_epm.json`; the rejected
    models' files are marked `rejected`). New tools: `pose_on_labels.py`, `pose_transfer_bdepot.py`,
    `pose_transfer_movement.py`.
- **Packaged build rebuilt** (161 MB zip) with the new model; its self-check ran the owner's first plus-maze
  video with the general model in 96 s and wrote all files. Not tried on a second computer. Tests pass (the general model's
  4.6 px bar is now applied to the DeepLabCut set it was set on). No person has scored exploration on a real video.

## Session 14 (2026-11-18): what was checked and what was not

Checked: a wider search for scored data (Zenodo's API, the Phobos and BehaviorDEPOT data statements;
`docs/research/exploration-and-sleap-data-search.md`); freezing against one person's frame-by-frame scoring on
BehaviorDEPOT's two demo videos (`eval/tools/bd_freezing.py`, recorded in `eval/results/bd_freezing/`); the
new lagged signal in the compartment tracker (a worked test on a drawn video), the freezing words, methods
text and tests; all fast tests, the `samples` tests and the lint. The compartment tracker's other two
signals are computed as before (the same code), so tail suspension and forced swim do not change; not
re-run on their videos, except forced swim: re-tracked, it gave its recorded result exactly; with the 0.2 s
lag it was worse (90.7% of seconds against 92.6%), so it keeps consecutive frames. Freezing's screens made
again (`app_screens.py --maze fz`) and the Assay and Results steps looked at (light). Not checked: freezing by
more than one person or on more than two set-ups; tail suspension with the lag.

## Session 13 (2026-11-18): what was checked and what was not

Checked: all fast tests and the lint after every step (about 70 new tests); the accuracy harness `single` (2 bars
missed) and `assay` (8), the same as the previous record (no tracker code changed; recorded in
`eval/results/history.jsonl`); real files for import (Sturman's DeepLabCut CSV, `movement`'s SLEAP file) and a run
repeated from its record; pose training on two public label sets and the model on Sturman's open field; the fast
tracker on a fourth lab's plus maze against SLEAP; screens of every new step looked at (light and dark); the
packaged build rebuilt and its self-check passed with the general pose model; an independent review (pass with
fixes, acted on). Not checked: anything by a person; any exploration measure on a real video; the packaged build on
a second computer; the `samples` tests.

## Session 12 (2026-11-18): what was checked and what was not

Checked: all fast tests and the `samples` tests, the lint, the new tests, the Validate screens for tail
suspension on the owner's first video (light and dark, looked at), the length estimate on the owner's
plus-maze and Y-maze videos and the four OpenBehavior boxes. No tracking code changed (the length estimate
only reads what the Check step already computes), so the harness and real-video tracker checks were not
rerun. Not checked: anything by a person; the packaged build; the Validate screens for forced swim and
freezing.

## Session 11 (2026-11-17): what was checked and what was not

The owner asked for a way to check the tracking and the zone on every frame of a video, to compare a hand
scoring with the software through the whole video, and to have the hand scoring exported. Done first, ahead of
the steps below, because it is what lets a lab trust the numbers on its own videos (design section 6.4,
"side-by-side comparison on one timeline"). Checked: all fast tests, the lint, the new tests (timeline against
the comparison's own disagreement, export columns and files, the page driven by keys), and the screens of the
plus-maze and Y-maze passes on the owner's videos, looked at. Not checked: by a person; the packaged build. No
tracker code changed, so the harness and real-video tracker checks were not rerun.

Then, at the owner's word ("do all of them"), the rest of milestone 4 was built: place preference,
the Barnes maze path measures, the T-maze, freezing and the test builder (see the table). An independent
fresh-context review of those commits found nine problems, all acted on in `a5c49a5`: the run's jobs used an
arena without the video's drug-paired side (the per-video files lacked the paired measures until export);
the builder's 2 cm default entry depth miscounted small object zones (now 0, and the words say both halves
of the rule and what happens where zones overlap); T-maze trials sorted T10 before T2 and dropped failed
trials silently (natural order, gaps kept, a second score only for complete sessions, as d'Isa et al. 2021);
"left" meant the picture's left even when the T was turned (now the animal's left coming up the start arm);
freezing over the whole video stopped its minutes at 10 (now 30, and the words say so); a measure named
"unknown time" overwrote Vole's own; the share-of-body rule was not kept in test files; Barnes wording on time
in the tunnel. **Left open from the review:** a test file does not carry the drawn zones (another lab redraws
them; nothing checks that a zone lies inside the floor); the builder offers no zone groups, per-animal roles,
hidden zones, layers or immobility measures; the T-maze's 60 s sample-run limit is not applied.

Also checked at the end of the session: the assay harness recorded (`5c837c6`: the place-preference and
T-maze scenarios pass every bar; 8 bars unmet: the 6 known before and the 2 Barnes ones); the packaged build
rebuilt (123 MB zip, 316 MB unpacked) and its self-check on the first plus-maze video (104 s) gives exactly the
same 15 measures as the same check run from the source code. Against session 7's packaged build, 10 of the 15
differ (open-arm time 16.3 -> 18.4 s, centre time 75.0 -> 73.7 s): the tracker fixes of sessions 8-10, each
checked then against the plus-maze results. Then from the leftovers (step 4): the zone strip on Review, cancel
for Check tracking, reusing the tracking when only the measures' settings change, and the group/treatment
mismatch said while typing. Last, the one-hour video and speed (the Memory and Speed rows).

Earlier in the session, carrying on with step 2 below, **conditioned place preference** was added (see the table). Its
convention was looked up first: sources agree on time in the drug-paired compartment, scored either as
paired minus unpaired in the test or as test minus pre-test (Cunningham et al. 2006, Nat Protoc,
doi:10.1038/nprot.2006.279; protocol pages read on the web, not the paper's full text). Checked: worked
examples, the app tests, the full fast suite, the lint, the drawn 15-minute video in the harness, and the
screens of every step (`app_screens.py --maze pp`). Found on the way: moving the outline for the
sensitivity table dropped the new per-animal roles (fixed, tested). Not checked: a real video, a person.

## Session 10 (2026-11-17): what was checked and what was not

The agreed first step: the light/dark box's false spot. Not the resting-animal ghost, as guessed: the
cloth's folds changed at about 270 s and the tracker, following the nearest region, stayed on the
changed spot after the mouse walked over it. A takeover rule fixed it (table above). Checked after the
change: all fast tests, the lint, harness `single` and `assay` (recorded, identical apart from timing),
the real-frame nose test, the owner's plus-maze and Y-maze videos, Sturman's open field and plus maze
against DeepLabCut, all identical. Then the "last 4 minutes" measures for forced swim and tail
suspension, compared with the four people on Sturman's swim videos; the forced swim pass of the
application on Sturman's FST_1 (`app_screens.py --maze fst`), Results looked at: both rows there (45.5 s,
18.9%), and the methods text now says the last 4 minutes are reported. Not checked: the packaged build,
anything by a person.

Then the water maze, headless and in the application (screens built by a subagent from the session layer and
its tests, then checked by me: tests, lint, the screens looked at, one wording fixed), two drawn 60 s trials in
the harness, and the flickering-light fix those showed was needed, with every tracker check rerun (unchanged).
Not checked: the water maze on a real video; the packaged build.

## Session 9 (2026-11-16): what was checked and what was not

A short session (the weekly allowance was at 89% at the start), analysis only, no product code changed.
Checked by me, on the stored tracks of Sturman's 24 plus-maze videos: why Vole has fewer open-arm
entries than DeepLabCut (gap 18: mostly where each puts the body centre on a stretched mouse; 75% of
the disputed seconds are rater-labelled head dips and stretches), and how much moving the arena
outline 0.3 cm moves the numbers there (gap 2: more than the tracker difference). Scripts in
`eval/tools/epm_open_arm_gap/`.

On 2026-11-17, with the owner's yes, the light/dark box on its first real video (OpenBehavior, CC BY 4.0):
four boxes analysed one at a time, 160 random moments labelled blind from crops before the tracker
ran; 96.6% of the clearly placed ones agree; one box's false spot found and described, not fixed.

Then forced swim in the application (step 1b): a test choice using the compartment pages, the per-test words made data in `app/assays.py` (`placed`, `still`, `arena_words`, `defaults_words`), and two bugs fixed that it exposed: choosing a test now sets that test's own immobility rule (forced swim would otherwise have used tail suspension's 3.5), and a video with a single compartment is measured per mouse like several (before, it had no per-mouse record, so the Results row "Mouse found" was empty and the methods text described zones; this also affected a one-mouse tail-suspension video). Checked: all fast tests (5 new), the sample-video tests, lint, and every step on Sturman's FST_1 in both themes (`app_screens.py --maze fst`), pictures looked at. Not checked: the harness (tracker and measures unchanged), several cylinders in one video, the packaged build.

## Session 8 (2026-11-16): what was checked and what was not

Checked by me: the three new tests through every step of the application on drawn videos, pictures
looked at in both themes (fixed: the heat map drew the open field's cut line; the light/dark Results
warned "not found in 17%" for time under the lid that was accounted for; the Results notes assumed
arms); the tracker on three new full-length drawn videos; forced swim against four people on the
10 labelled Sturman videos; all fast tests and the lint; the harness (`single` and `assay`,
recorded): 2 and 4 bars not met on the old scenarios, the same ones as in sessions 6-7; the open
field, zero maze and covered light/dark box meet every bar but the zero maze's 95th-percentile
body-centre error (10.02% of a body length against 10%).

Then the tracker changed (the band watched for hands: only what crosses it counts, 1.5 body lengths
wide, an animal leaning out is not a hand; `docs/notes/reflections-tripped-the-hand-detector.md`).
Checked after the last change: harness `single` and `assay` (recorded) with every accuracy number
identical to before; the real-frame nose test identical (162 numbers); the owner's plus-maze videos
identical tracks except the test start, now ~0.7 s earlier on two videos (the hand leaving through
the picture's corner, far from the maze), which moved MIR369's open-arm time 16.3 -> 18.4 s and
MIR372's centre time by 0.7 s. The owner's Y-maze videos rerun: MIR369 unchanged, MIR370 by
hundredths of a second; MIR372 starts 0.2 s earlier with the mouse in arm A (looked at: correct, no
hand in view), its first second is no longer lost, so the A-to-B entry the old run missed is counted:
43 arm entries instead of 42, alternation 56.1% instead of 57.5%. Tail suspension not rerun (its own
tracker, unchanged).

Not checked: any of the new tests on a real video; forced swim in the application (it is not
there); the packaged build (not rebuilt); the real-frame nose test and the plus-maze videos (no
tracker code changed); anything by a person on the owner's videos.

## What the session 7 review found (2026-11-16, closes milestone 3)

Verdict: pass with fixes. The reviewer (fresh context, Sonnet at medium effort) ran the tests and
lint, wrote its own scripts on the drawn two-mouse video, and found no wrong-mouse or timing bug;
mouse-to-result pairing survives renaming and reopening; wording never claims a person checked
immobility; the milestone 3 hand-score proof is honestly the AI-label fallback.

Acted on (all tested): the batch database kept mouse 1 only; a group list of the wrong length
became one group; tail-suspension records could not be run again; one start for all mice could
overwrite each mouse's own (not reachable from the screens; now refused).

Not acted on, written down above: batch-written files name the mice by compartment.

## Session 7 (2026-11-16): what was checked and what was not

Checked by me: the harness (`single` and `assay`, recorded; every number as in session 6: 2 and
4 bars not met, the same ones); the packaged build rebuilt (122 MB zip, 316 MB unpacked) and its
self-check on the first plus-maze video (71 s with the harness running alongside; every measure
equal to the stored results); all fast tests, the `samples` tests and the lint after the fixes.
The new assays only against hand-worked answers.

Not checked: the new assays on any video; the real-frame nose test and the plus-maze videos were
not rerun because no tracker code changed; anything by a person.

## What the session 6 review found (2026-11-15)

Verdict: pass with fixes. The reviewer (fresh context, Sonnet at medium effort) ran the lint and
all tests, recomputed the edit distances of all six Y-maze rules from the stored labels (51, 19,
20, 19, 18, 13, as stated) and the alternation percentages, and read the batch code for races
and the screens.

Acted on: a finished analysis whose files had been deleted was "reused" and then failed every
time (now analysed again; reproduced by the reviewer, test added); a video moved to another
folder failed with advice to use a button that does not exist (now followed; test added); the
exported definitions of the Y-maze entry measures still described the body-centre rule (now
rule-neutral); work saved under the old Y-maze default reopened silently with the old rule (it
keeps it and now says so; test added); the camera check followed whichever video was on show
and compared everything again on every flip (now the first video, fixed).

Not acted on, written down above: stall detection by progress only; 60 s before work of a
crashed window is taken up; starting a batch cancels other waiting work in the same folder; the
on-screen Y-maze caveat does not say the rule was chosen on the same three videos (the note
does).

## Session 6 (2026-11-15): what was checked and what was not

Checked by me: the Y-maze rule comparison on fresh tracks; all fast tests (after every step),
the `samples` tests (10 passed), the lint; the batch runner in worker processes (pause, resume,
reuse, a crashed window's leftovers, crashing and hanging workers); the new screens from
screenshots of a real plus-maze run in both themes; the tail-suspension signal pictures and a
sample of the blind strips by eye before labelling.

Not checked: the harness was not run (the maze tracker did not change; tracks only gained an
optional signal); the packaged build was not rebuilt; the batch with many videos or a one-hour
video; anything by a person.

## What the session 4 review found (2026-11-15)

Verdict: pass with fixes. The reviewer (fresh context, Sonnet at medium effort) ran the tests
and the lint, recomputed the Y-maze entries with its own numpy code from the raw track files
of the three real videos (identical order of entries, entries, alternations and alternation on
all three; time per arm differed by 1-6 s only because its code did not bridge short gaps as
the documented rule does), checked the four conventions against their definitions, checked
every session 4 number in this file against the stored results (all matched), and read the
Y-maze screenshots.

Acted on:
- The Results screen showed the alternation with no caveat. It now says that arm entries and
  alternation depend strongly on the entry rule and have not been checked against a person.
- "Bar 98%" stood next to per-video agreements of which one (97.6%) was under it; this file now
  says the bar is met pooled only.
- The "per entry" alternation gave 0% from a single entry; it is now not defined below three
  entries, like the other three conventions.
- "10 tests" was 9.
- "The order of arm entries is not affected by the lost frames" had no evidence. It now has:
  with the frames recovered, the order is identical (session 5).
- The methods text now states which alternation formula is the headline and that the others
  are exported.

Not acted on: the screenshots of a scripted self-comparison ("you 64.1%, software 64.1%") are
test output, not a validation, and are not shipped; distances on the owner's Y-maze videos
rest on unconfirmed 50 cm arms (35 cm would make them 32% shorter), which is in this file but
not on screen (the scale is the user's own entry in the application).

## What the session 5 review found (2026-11-15)

Verdict: pass with fixes. The reviewer (fresh context, Sonnet at medium effort) ran the tests
and the lint, recomputed every total of the close-up check from the stored report (all equal),
confirmed the plus-maze results unchanged and harness `single` unchanged, and read the tracker
change, the batch layer and the time limit for failure modes.

Acted on:
- The note overstated what the close-up check shows: the alternation differs from the labels by
  8 to 32 points (not "up to 19"), and 85% of the body is not distinguishable from the depths.
  Its limits are now written down (strips come from the tracker's crossings; the entrance line
  comes from the same fit; "?" strips are left out).
- The batch could take a run from a slow but live worker (it reported only during tracking): a
  keep-alive thread now reports every 20 s, a run is taken back after 5 minutes of silence, and
  a worker checks the run is still its own before writing files. Each analysis writes into its
  own folder, so a later analysis with other settings never overwrites an earlier one's files.
  The group table now uses each video's newest analysis only (a failed newer one leaves the
  row empty instead of showing older numbers). 2 tests added.
- The application's time limit for a silent worker is 10 minutes, not 5: learning the empty
  arena, measuring and saving send nothing, and have not been timed on a one-hour video. (A
  keep-alive thread was tried and withdrawn: it would keep a worker stuck in the decoder alive.)
- The tracker's new size rule had no test: 3 unit tests added. Its risk is written down: a hand
  placed wholly inside the arena must now be 3x the animal's measured size to be refused, and
  the settings preview still uses the expected size.

Not acted on: the harness runs after the tracker change were recorded, but before the commit,
so `history.jsonl` labels them "7c1670f (uncommitted changes)"; they were not run again.

## Session 5 (2026-11-15): what was checked and what was not

Checked by me: the cause of the arm-end loss on the tracker's own scan of the lost frames; after
the change, harness `single` and `assay` (recorded; same bars missed as before), the real-frame
nose test (unchanged), the plus-maze videos (all 84 stored numbers identical), the Y-maze videos
(found 100%, order of entries identical under all rules), 12 recovered frames by eye; all fast
tests and the lint. The close-up sheets by eye (a sample) before labelling.

Also checked: the Y-maze screens regenerated and the Results caveat seen on screen; the
`samples` tests (10 passed); the packaged build rebuilt (127 MB zip) and its self-check on the
first plus-maze video (all 15 measures equal to the earlier build's, 53.6 s). A worker that
sends nothing for 5 minutes is now stopped and reported (tested with a worker that hangs).

Saving and reopening the application's work (`vole.app.saved_session`): 4 tests, the Videos
step looked at in a screenshot. Batch layer (`vole.batch`) added late in the session: 7 tests, one real two-worker run on the
Y-maze videos, the camera check on all nine sample videos.

Not checked: the packaged build on a second computer; speed on an idle machine; no review of
session 5's work (the next session should start with one, smaller than last time: the tracker
change, `vole.batch` and the close-up check).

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

## Session 4 (2026-11-14): what was checked and what was not

Checked by me: all fast tests and the lint after every delegated piece (all passing at the
end); the new screens from screenshots (hand-tracking window, Review with the list, the
agreement card, Y-maze Assay, Arena and Results); the harness, recorded (`single`: 2 bars not
met; `assay`: 4 not met, of which 2 are the new 8-minute Y-maze, the others as before); the
real Y-maze numbers on the application's Results screen against the command-line run (equal).
The tracker was not changed in this session, so the real-frame nose test was not rerun.

Not checked: no independent review; the `samples` tests were run by the builder (10 passed),
not again by me after the last small change; the packaged build was not rebuilt; speed was
not measured on an idle machine (the Y-maze videos ran at 3.0-3.7x real time with other work
running).

One thing I got wrong and corrected: I took the loss of the animal at the arm ends for an
outline that stopped short of the leaning end wall, lengthened the outline, and the loss did
not change (96.0% found before and after).

## Waiting on the owner (from `docs/DESIGN.md` section 16)

Not coming (the owner said so on 2026-11-18): the lab's own videos, hand scoring, manual tracking,
the two-minute check by hand, and how the lab scores Y-maze alternation. Public scored data replaces them
where it exists (see "Next steps"). Real maze sizes are not coming either: distances on the owner's videos
stay on assumed sizes (30 cm plus-maze arms, 50 cm Y-maze arms) and say so.

3. A hosted repository (private is fine). Until then only Windows is tested.
4. Licence: proceeding with BSD-3-Clause unless told otherwise; own FFmpeg build before any
   public release is recommended but not decided.
5. Scope: assuming mice and rats, recorded video only.

## How this session worked, for whoever continues

- Session 4 cost: the whole five-hour allowance in about an hour and a half of wall time, and
  18 points of the weekly allowance of the main model. Three Sonnet builders/labellers at a
  time plus one Opus builder (313k tokens for the Y-maze screens) use the five-hour allowance
  fast; the main session costs about 0.2 points of the weekly allowance per tool call once
  its context is large. Next time: start the independent review early instead of leaving it
  for the end, and keep the main session's context small.
- Blind labelling from contact sheets works for "where is the animal" (three Sonnet labellers,
  480 pictures each, about 2 minutes and 120k tokens each) but one picture per second is too
  coarse for the order of arm entries.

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
