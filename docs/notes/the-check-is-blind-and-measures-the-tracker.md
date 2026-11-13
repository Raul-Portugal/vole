Summary: In the two-minute check the user clicks the animal on frames shown without the tracker's mark and without zone lines; random frames and the tracker's own doubtful frames are reported separately; the design's "or confirms" was dropped on purpose.

**Decided 2026-11-13 (milestone 2).** `docs/DESIGN.md` section 6.4 said the user "clicks where the animal really is, or confirms". Confirming a mark that is already on screen invites agreement with it, which would make the tracker look better than it is and could not be defended to a reviewer. So the check shows the bare frame, cropped to the arena, and the user clicks the middle of the body (or says "no animal in view" or "can't tell"). The marks are compared afterwards, and only then shown together.

**How the frames are chosen (`vole.validation.choose_check_frames`).**
- 20 frames at random: the analysis window is cut into 20 equal stretches of *time* and one frame is drawn from each, so the sample covers the test evenly and dropped frames do not skew it. Their error is the fair estimate.
- Up to 10 frames from separate stretches the tracker marked doubtful or not found. Reported separately: they answer "do the tracker's doubts point at real trouble?", and mixing them in would bias the estimate upwards.
- The seed comes from the video's fingerprint, so a video's first check is always on the same frames. The frames are drawn again for the new window if the trial start is moved before the first answer. "Check again" draws *different* frames (the attempt number is added to the seed and recorded in the summary): the milestone 2 reviewer pointed out that a second check on pictures the user has already seen is not a fresh sample.
- During the check nothing tells the user which kind of frame they are looking at.

**What the result can and cannot support.**
- Twenty random frames show the typical error. A fault in 10% of the video escapes all twenty about one time in eight (0.9^20 = 0.12), so the screen and the methods text say that the check cannot rule out rare or local failures (reviewer's finding; the first wording, "nothing stands in the way of using the results", was withdrawn).
- A person's click is uncertain by a millimetre or two, so an error of that size is agreement.
- Twenty frames give a median and a largest value; a 95th percentile from twenty is little more than the second-largest value and is not put in the sentences.
- Zone agreement compares the plain zone of the click with the plain zone of the tracked point (no entry-depth rule on either side), and disagreements where the click is within 1 cm of a zone line are counted apart: those are the "on a line" frames a blind labeller cannot judge either.
- The summary is computed against the tracker's own output even if the user has corrected the track since.
- The clicks are stored with the result (`<video>_check.json`, and in the run record). They are the first human-marked positions on the owner's own frames, which is what the two-floor body-centre gap and the arena-fit sensitivity need (`two-coloured-floors-shift-the-body-centre.md`, `arena-fit-moves-plus-maze-numbers.md`).
