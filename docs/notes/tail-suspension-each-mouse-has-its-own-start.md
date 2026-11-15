Summary: In the owner's tail-suspension videos the four mice are hung one after another, so each compartment has its own test start and none has a full 6 minutes of video; immobility is measured from how much of each mouse's dark outline changes between frames.

What the videos show (`20261012/tst/`, 3 videos, about 6 min 5 s each, side view): four compartments between dark wooden walls at about x = 186, 399, 617, 835 and 1044 px (the third video's camera sits 5 px further left), cream background, black mice on red tape, the animal IDs burned in below the compartments (y > 620). At 2 s all four are empty; by 30 s two mice hang; the experimenter stands at the right edge, outside the compartments.

Consequences:
- The window of each mouse starts when that mouse has been present for 5 s without a break (`attrs["trial_starts_s"]`, one per animal; `compute_assay` uses the animal's own start). A video-wide trial start would be wrong for three of the four.
- With about 365 s of video and mice hung over the first tens of seconds, no mouse has a full 360 s window; the result carries a warning saying how much is missing. Scoring the last 4 of 6 minutes, which many labs do, is not yet offered.
- "Brightness" for finding the mouse is the largest of the red, green and blue values: the red tape is then as bright as the background and is not taken for the animal; a plain grey conversion makes the tape dark.
- The empty compartment is learned as a high percentile of each pixel over 60 frames spread over the video. A mouse that hangs still in one place for most of the video could darken it (the resting-animal problem of the maze tracker); not seen yet, check if a mouse is immobile for most of its window.

Known limit of the movement measure: a passive pendulum swing moves the whole outline and counts as movement; scorers by hand do not count it (Can et al. 2012). The blind check measures how much this matters.

Speed: about 11 ms per frame for four compartments at 1280x720 after comparing whole-number brightness with a precomputed limit (22 ms before; the masks are identical), so about 2 minutes per 6-minute video on one core.
