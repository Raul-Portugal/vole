Summary: on three of BehaviorDEPOT's demo videos (another lab, their DeepLabCut as the reference, no person) Vole's exploration of an object matches theirs (kappa 0.92), plus-maze zones match theirs on 99% of seconds, and the T-maze's choices on 9 of 12 trials, but a T-maze needs its arms drawn out to where the mouse appears at the far wall, and doors the experimenter moves are found as the animal.

Session 22 (2026-11-25). Data: Gabriel et al. (2022) eLife, BehaviorDEPOT, GPL-3.0, evaluation only
(`eval/data/behaviordepot/`; demo 3's tracking and `demo3_analyzed` fetched from their GitHub `demo`
folder this session). Tools `eval/tools/bd_object.py`, `bd_tmaze.py`, `bd_epm.py`; results in
`eval/results/bd_object/`, `bd_tmaze/`, `bd_epm/`. The reference everywhere is another tool (their
DeepLabCut, and for the plus maze BehaviorDEPOT's own zone of every frame), never a person.

**Novel object (demo 6; 10 min, 1080p, one object; a fourth lab for the general pose model).** The
general model's nose is a median 0.22 cm from their DeepLabCut nose (90% within 0.34 cm; 0.24 cm when
near the object); the outline's nose 0.36 cm. Exploration by Vole's rule: 40.6 s from the model, 40.3 s
from DeepLabCut, moment kappa 0.92; from the outline alone 34.0 s, kappa 0.82. With BehaviorDEPOT's
0.25 s shortest bout: 38.6 s and 38 bouts against 36.4 s and 39. Scale not published (the paper could
not be fetched: robot checks on PMC and eLife): taken from the mouse (9 cm nose to tail base, 90th
percentile), and ±15% moves exploration by about 2 s on both sides alike. **Lesson:** exploration can be
measured with the shipped general model on a set-up it never saw; the outline nose undercounts.

**T-maze (demo 5; 7.4 min, a tethered mouse, twelve runs, lifted to a home cage in the picture between
runs).** Trials taken from DeepLabCut's runs in the maze; the goal arm entered first:
* drawn with the arms' edges where the floor meets the junction, Vole agreed on 6 of 8 trials and gave no
  choice on 4: from above, a mouse at the far wall of an arm with tall walls shows partly over the wall,
  so 85% of its outline was never inside the arm. Drawn out to the far wall's foot (127 px instead of
  110): **9 of 11**, one trial without a choice (the mouse against the far wall again), and the two
  disagreements are half-entries near the junction that DeepLabCut's body-centre point counts and Vole's
  85% rule does not, which is the rule's purpose. Latency to choose agrees within 0.3 s on 4 of the 9
  agreeing trials; on the other 5 Vole's entry comes 1-6 s later (85% of the body in the arm, which the
  mouse reaches late when it runs to the far wall).
* **Things the experimenter moves are found as the animal.** Half of Vole's "found" frames (3814 of
  7109, about 130 s) were on a dark slot under the start-box door, which opens and closes; a sliding door
  put into an arm was taken for the mouse too. Both happen while the mouse is out of the maze, so a video
  with the mouse lifted out between runs gets positions that are not the mouse. One trial per video, as
  Vole's T-maze expects, avoids most of it; a door inside the window does not.

**Plus maze (demo 3; 8.3 min, 60 fps, a tethered mouse, the maze turned 45 degrees and seen at an
angle).** Vole's arena was BehaviorDEPOT's own five zone outlines.
* Their stored calibration (23 px/cm, the value their wiki gives for demo 2) makes the arms 12-15 cm long;
  with it Vole expected a mouse three times the size it is and found it on 6.6% of frames (as in
  `animal-length-sets-the-size-limits.md`). Scale from the mouse (9.25 px/cm): found on 88.7%.
* Their zone of a frame is reproduced on 99.1% of frames by the middle of DeepLabCut's ears and tail
  base (the nose alone 71%, the tail base 78%): that is the point their rule reads.
* Vole's body centre is a median 0.47 cm from that point (95% within 1.2 cm); the zone is the same on
  98.8% of the seconds both know. Before the fix below, Vole lost the mouse for 43 s (DeepLabCut 1 s), mostly
  resting at a closed arm's end in plain view: the ground around the elevated maze turning lighter was taken
  for something reaching in. **Fixed the same day** (`a-flickering-light-is-not-a-hand.md`): found 97.9%, 5 s not
  accounted for; open-arm time 277 s against their 264 s, closed 154 s against 157 s, centre 60 s against 50 s
  (body centre, no entry rule, as theirs). The fix also gave the T-maze's trial without a choice its choice
  (now 9 of 12, the three others the half-entries above) and the novel object's mouse 99.97% found.
* Entries: theirs 46 open / 36 closed count every crossing frame by frame; their DeepLabCut point through
  Vole's rule (gaps up to 0.5 s bridged) gives 25 / 22, Vole 17 / 18. Entries depend on the counting
  convention far more than on the tracking (`entry-rule-changes-entries-fourfold.md`).
