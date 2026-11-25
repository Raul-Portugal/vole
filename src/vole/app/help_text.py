"""The words of the in-app help and of the first-run guide (no Qt here, so tests can read them).

``TOPICS`` are the help window's pages, in order: (key, title, HTML body). ``STEP_TOPIC`` names the
page that belongs to each step of the guided flow, so Help opens on the step the user is on.
``GUIDE`` is the one or two sentences the guide shows above each step while it is switched on, and
``EXAMPLE_GUIDE`` replaces some of them while the example video is the one being analysed.

Numbers in the help say what they were measured against. Keep them in step with docs/STATUS.md.
"""

from __future__ import annotations

from vole.example import ARM_LENGTH_CM

STEP_KEYS = ("videos", "assay", "arena", "check", "run", "review", "validate", "results")

_START = """
<p>Vole measures what a rodent does in a recorded test: where it went, how long it stayed, how often it
entered each zone, how far it moved, when it was still. You go through eight steps, listed on the left.
A step opens once the steps above it are done; a tick shows a finished step. You can go back to any
finished step and change it; the steps after it are then redone.</p>
<ol>
<li><b>Videos</b>: add the videos of one test, and type which animal and group each is.</li>
<li><b>Assay</b>: choose the test (plus maze, open field, Y-maze, swim, …) and how it is scored.</li>
<li><b>Arena</b>: drag an outline onto the maze in the picture and type its real size.</li>
<li><b>Check tracking</b>: say what the animal looks like, then look at a few frames where Vole found it.</li>
<li><b>Run</b>: analyse every video. You can keep working, stop, or close Vole: nothing is lost.</li>
<li><b>Review</b>: confirm when each test starts and look over the places Vole marked.</li>
<li><b>Validate</b> (optional): measure how accurate the tracking is on your own videos.</li>
<li><b>Results</b>: the numbers, pictures, and Export for Excel, Prism or R.</li>
</ol>
<p><b>To try Vole without your own videos</b>, click <i>Try the example video</i> on the Videos step. It is
a 5.5-minute plus-maze recording shared by Sturman et al. (2020). The guide (the coloured band above each
step) says what to do at each step; switch it on or off at the bottom left.</p>
<p>Your work is saved as you go, in the results folder (normally <i>vole_results</i> beside your
videos). <i>Open saved work…</i> on the Videos step carries on where you stopped.</p>
"""

_VIDEOS = """
<p>Add the videos of one test: <i>Add videos…</i>, <i>Add a folder…</i>, or drop files onto the window.
All videos analysed together should be filmed from the same camera position, so one outline fits them all
(a video where the maze moved can have its own fit on the Arena step).</p>
<p>The table types like a spreadsheet: type the animal and group in each row, paste a column from Excel,
or select cells and fill down. <i>Add a column…</i> adds your own descriptions (sex, genotype, dose).
<i>Means per</i> chooses which column the group table on Results averages over.</p>
<p>Videos Vole can read: MP4, AVI, MOV, MKV and most others a video player opens. Time is taken from
each frame's own time stamp, so videos whose frame rate varies are measured correctly.</p>
"""

_ASSAY = """
<p>Choose the test. Each test's measures and its defaults follow published protocols, cited on the step
and in the exported definitions. The common choices:</p>
<ul>
<li><b>Duration</b>: how long the analysis window lasts after the test starts (the start is found on
Review).</li>
<li><b>Entry rule</b> (mazes with arms): when an arm entry counts: the body centre a set depth into the
arm, or most of the body in the arm. Each test marks the rule recommended for it. Entries can differ
several-fold between rules, so report the one you used (the methods text does it for you).</li>
</ul>
<p>A test that is not listed can be built without programming: <i>Build a test…</i> lets you draw zones
and choose measures, and saves the test as a file to share with colleagues.</p>
"""

_ARENA = """
<p>Fit the outline to the floor of the maze in the picture. The step itself says how to drag each
handle. Then type the maze's real size, so distances and speeds are in centimetres; for a maze of arms
you can instead draw a line of known length on the picture.</p>
<p>The outline is the floor exactly. Place the edges of the centre with care: they decide when an entry
counts. If an arm's end is hard to see, make the arm a little too long rather than too short.</p>
<p><i>Save fit…</i> keeps the outline for later sessions; <i>Load fit…</i> uses one again. When you have
several videos, Vole compares each with the one you fitted and says if the camera or maze moved.</p>
"""

_CHECK = """
<p>Tell Vole what the animal looks like (darker or lighter than the floor; several animals; its length in
centimetres), then click <i>Check</i>. Vole finds the animal on frames spread over every video (some
chosen at random, some where it was unsure) and shows close-ups. Look at them: the marked outline should sit on the animal, not on a shadow, the hand or the
bedding. A note on a tile (a hand in view, for example) asks you to look at that close-up; if the
outline is still on the animal, it is not a problem.</p>
<p>If the animal is missed or something else is found, change the description and check again. If the
typed length is far from the animal's own, the step says so.</p>
"""

_RUN = """
<p>Click <i>Start</i>. Each video is analysed on its own, several at once if the computer can, so a
problem with one does not stop the others. You can keep using Vole meanwhile, click <i>Stop</i>, or close
the window: finished videos are kept, and the videos not yet analysed are analysed when you continue.
A computer that goes to sleep does not lose finished work either.</p>
<p><b>How points are found</b>: the outline alone (fast, no training, enough for tests of position), or a
pose model for tests that need the nose (object exploration, sniffing). Vole ships a general mouse model
for top-view videos; you can also train your own, import DeepLabCut or SLEAP results, or run your own
DeepLabCut installation from here.</p>
"""

_REVIEW = """
<p>For each video, confirm when the test starts: Vole proposes the moment the hand has left and the animal
is on the maze; <i>Start here</i> moves it to the frame on show. The analysis window runs from there for
the duration chosen on Assay.</p>
<p>The timeline shows the zone the animal was in. Red and yellow marks show where Vole was unsure or lost
the animal: step through them with <i>Next</i> and look. Where the tracking is wrong you can move the
body centre, mark the animal as not visible, or follow a stretch by hand. Corrections are kept as a
list beside the tracking, which is never overwritten, and they are listed in the run record.</p>
<p><i>Save a labelled video…</i> writes a video with the zone and path drawn on it, for showing.</p>
"""

_VALIDATE = """
<p>Optional, and the only way to know how accurate the tracking is on <b>your</b> videos. Click the middle
of the animal's body on about twenty frames shown without any tracking (about two minutes); Vole then reports
how far its body centre was from yours. You can also score a video by hand with the keyboard and compare
the times and entries with Vole's.</p>
<p>Twenty frames are a sample: the step's words never claim more than a sample supports. Watching the
video on Review cannot give this number.</p>
"""

_RESULTS = """
<p>The measures for each video, with the path and where the animal spent its time. Point at a measure to
see exactly how it is defined. <i>Export results</i> writes everything to the results folder:</p>
<ul>
<li>the measures, one row per video, ready for Excel, Prism or R; their definitions and citations;</li>
<li>a folder per video (<i>videos/</i>) with the track, the pictures and its <b>run record</b>: the
settings, Vole's version and the video's fingerprint, so the analysis can be repeated exactly;</li>
<li>a methods paragraph to adapt for your paper, and <i>READ ME.txt</i> saying what each file is.</li>
</ul>
<p>The group table gives mean, SD and n per group. <i>Find behaviours…</i> opens the Behaviours window
(rearing, grooming, head dips, behaviours you teach, and patterns found without labels).</p>
"""

_ACCURACY = """
<p>What has been measured, and against what. Synthetic tests are not listed here: only real videos.</p>
<ul>
<li><b>Plus maze and open field</b> (Sturman et al. 2020, 24 and 20 videos): body centre a median
0.4-0.5 cm from the DeepLabCut tracking their lab trained on those videos; open-field centre time within
3.8 s on average. Against a tracker, not a person.</li>
<li><b>Forced swim</b> (Sturman, 10 videos scored by four people): immobility agrees with the people's
majority on 92.6% of seconds; each person agrees with the other three on 89.2%.</li>
<li><b>Freezing</b> (BehaviorDEPOT, two videos scored by a person): 85-88% of seconds agree.</li>
<li><b>Tail suspension, Y-maze</b> (sample videos): against blind labelling by software reviewers, not a
person: immobility 85-90% of 4-second moments.</li>
<li><b>Behaviours</b> (Sturman's three raters): supported rearing and plus-maze grooming as close to the
raters as they are to each other when you train on your own videos; classifiers trained on another
apparatus do not transfer.</li>
<li><b>Several mice</b>: every contact after which names may have been exchanged is listed for review;
on real videos none was missed, but many contacts are listed.</li>
</ul>
<p>Not yet checked against a person: Y-maze alternation, the zero maze, water and Barnes mazes, place
preference, object exploration. Use Validate to measure your own videos.</p>
"""

_FILES = """
<p>By default the results go to <i>vole_results</i> beside your first video; the Run step can choose
another folder. Inside it: <i>READ ME.txt</i>, the measures, <i>videos/</i> (a folder per video),
<i>behaviours/</i> (when behaviours were found), <i>vole_files/</i> (Vole's own bookkeeping: leave it),
and <i>vole_session.json</i>, your saved work.</p>
<p>The example video is copied to <i>Documents\\Vole example</i>, so its results are yours and stay when
Vole is updated or removed.</p>
"""

_TROUBLE = """
<ul>
<li><b>The animal is not found, or a shadow is found instead</b>: on Check tracking, say whether the animal
is darker or lighter than the floor and type its length; check again. Bright reflections and a hand in the
picture are usually ignored; a camera that moves during the test is not.</li>
<li><b>Entries look too many or too few</b>: look at the centre edges of the outline on Arena, and at the
entry rule on Assay.</li>
<li><b>The start of the test is wrong</b>: on Review, go to the right frame and click <i>Start here</i>.</li>
<li><b>A video could not be analysed</b>: its tile on Results says why. Other videos are not affected.</li>
<li><b>Windows says the program is from an unknown publisher</b>: Vole is not signed yet. Choose <i>More
info</i>, then <i>Run anyway</i>.</li>
</ul>
"""

_ABOUT = """
<p><b>Vole</b> is open and free (BSD-3-Clause licence). It uses Qt for Python (PySide6, LGPL-3.0), OpenCV,
NumPy, SciPy, scikit-learn, ONNX Runtime and FFmpeg through PyAV. This test build's FFmpeg also
contains two video encoders under the GPL, which Vole never uses; a release build will leave them out.</p>
<p>The general mouse pose model was trained on openly licensed labels (CC BY 4.0): the DeepLabCut
open-field labels (Mathis et al. 2018), Labouesse et al. (2022) and the Chan lab open-field labels.</p>
<p>The example video: Sturman O, von Ziegler L, et al. (2020), Neuropsychopharmacology 45, 1942-1952;
videos on Zenodo (record 3608658), CC BY 4.0.</p>
"""

TOPICS: list[tuple[str, str, str]] = [
    ("start", "Getting started", _START),
    ("videos", "1  Videos", _VIDEOS),
    ("assay", "2  Assay", _ASSAY),
    ("arena", "3  Arena", _ARENA),
    ("check", "4  Check tracking", _CHECK),
    ("run", "5  Run", _RUN),
    ("review", "6  Review", _REVIEW),
    ("validate", "7  Validate", _VALIDATE),
    ("results", "8  Results", _RESULTS),
    ("accuracy", "How accurate is it?", _ACCURACY),
    ("files", "Where the results go", _FILES),
    ("trouble", "When something goes wrong", _TROUBLE),
    ("about", "About and credits", _ABOUT),
]
STEP_TOPIC = dict(enumerate(STEP_KEYS))

GUIDE = {
    "videos": "Add the videos of one test (or try the example video). Typing each animal and group is "
              "optional but makes the results easier to read. Then click Continue.",
    "assay": "Choose your test in the catalogue. The defaults follow the cited protocols; change them only if "
             "your lab scores differently. Then Continue.",
    "arena": "Drag the outline onto the floor of the maze and type its real size, then Continue.",
    "check": "Click Check and look at the close-ups: the outline should sit on the animal. If not, change "
             "the description on the left and check again. Then Continue.",
    "run": "Leave \"Outline only\" chosen unless your test needs the nose, and click Start (top "
           "right of the Videos card). Every video is analysed; wait for the tiles to finish, then Continue.",
    "review": "For each video, card 1 on the right: is this when the test starts? If not, go to the right "
              "frame and click Start here. Card 2: look at the red and yellow marks on the timeline. Then "
              "Continue.",
    "validate": "Optional: click the middle of the animal's body on about twenty pictures to measure the "
                "tracking's accuracy. You can also continue without checking.",
    "results": "Click a video's tile to see its numbers below (scroll down). Export results writes them, "
               "with the pictures and the methods text, to the results folder.",
}
EXAMPLE_GUIDE = {
    "videos": "The example video is in the list. Click Continue.",
    "assay": "Choose Elevated plus maze and keep the defaults, then click Continue.",
    "arena": "Move the outline onto the maze: drag the + to the middle of the maze, each round dot to the "
             "tip of an arm, the small square to set the arms' width, and the ring if the maze is tilted. The "
             "open arms run left and right. Type "
             f"{ARM_LENGTH_CM:g} cm as the real arm length (right, scroll down; an assumption: the real size was "
             "not published, so distances are approximate). Continue.",
    "check": "The mouse is darker than the maze. Click Check, look at the close-ups, then Continue.",
    "run": "Leave \"Outline only\" chosen and click Start (top right of the Videos card). The example takes about a "
           "minute. Then Continue.",
    "review": "Card 1 on the right: Vole found when the hand left the mouse on the maze. Play a few seconds "
              "around the start to see it is right (if not, go to the right frame and click Start here), then "
              "Continue.",
    "results": "Click the tile to see the numbers below: time in the open arms and open-arm entries are the "
               "plus maze's main measures. Distances rest on the assumed arm length. Export results saves "
               "everything.",
}


def topic(key: str) -> tuple[str, str, str]:
    return next(t for t in TOPICS if t[0] == key)


def guide_words(step: int, example: bool = False) -> str:
    """What the guide says above a step (the example's own words while the example is analysed)."""
    key = STEP_KEYS[step]
    if example and key in EXAMPLE_GUIDE:
        return EXAMPLE_GUIDE[key]
    return GUIDE[key]
