Summary: before saying one behaviour classifier beats another, give every tool the same tidying of its output and the same knowledge of the arena; either one alone was worth more than the choice of tool.

Session 38 (2026-12-23), the comparison of `docs/BH-COMPARE.md` (Vole, JABS 0.53.0, SimBA 5.6.1 on Sturman's 25 videos and
CalMS21; numbers in `eval/results/bh_compare/`, page made by `eval/tools/bh_compare/report.py`).

**Tidying.** Vole chooses a threshold, a smoothing and a shortest bout from the training videos by itself. JABS and SimBA hand
over a probability per frame and leave that to the user. Compared as they come, JABS's free rearing is at kappa 0.17 and
its open-field grooming at 0.14; with the same tidying as Vole's, 0.44 and 0.49. `score.py` therefore writes both rows for every tool.
It needs every tool's probabilities, not only its yes/no answers: save them from the start.

**The arena.** Vole's features include the distance to the arena's edge, because the arena is always drawn first. Taking them away
(`vole_run.py --no-arena`) drops rearing against the wall from 0.87 to 0.69 and head dips from 0.77 to 0.48: the whole of
Vole's lead over JABS on those two. A tool that is not given the arena is not worse at learning. JABS takes a square
arena's four corners as a static object of the pose file (`static_objects/corners`, x then y; `jabs_run.py prepare --set
corners`, `run curve --corners`); SimBA has regions drawn on the video (not tried). With the corners JABS's wall rearing went from 0.72 to 0.87 and its
free rearing from 0.45 to 0.52 (Vole on the same split 0.89 and 0.51).

**How the tidying is chosen.** Kappa is undefined in a video without the behaviour when nothing is marked, and 0 as soon as one frame is.
Choosing by the mean kappa per video therefore rewards marking nothing when the behaviour is rare. On CalMS21 (attack in 5 of
19 test videos) that alone held JABS at 0.67 on attack instead of 0.78, and made a lead for Vole that was not real. Choose by
the measure reported, over the videos joined. `vole.behaviour.classify.choose_smoothing` still has this weakness
(`choosing-the-tidying-for-rare-behaviours.md`).

**Say how sure.** Draw the videos again and give the range (`differences.py`). The people's band must be the averages of the pairs of
people, not the lowest and highest single video: that band was so wide that a kappa of 0.14 fell inside it.

**Home ground.** Vole's measures were developed on Sturman's videos. Each result is on a video left out of the teaching, but the
choice of measures is not. CalMS21 is the more neutral test, and there Vole and JABS are level.

**Point layouts.** SimBA computes posture measures only for its built-in layouts. A layout of one's own gave rearing against the wall
0.42, its built-in eight points 0.62.

**Practical**
- JABS's full feature table for CalMS21 does not fit in 16 GB. Two thirds of the features never vary there (they need points the
  dataset lacks); leaving those out (`--varying`) gave the same accuracy on the plus maze.
- Vole's trees gain little from more threads: several processes with one thread each finish sooner.
- A stopped `jabs-init` can leave a worker behind that keeps files open: look for it before starting again, and never reuse a
  half-written feature folder.
- With five plus-maze videos, a tenth of kappa on stretches or rears is noise.
