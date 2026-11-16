On Sturman's plus maze, Vole's fewer open-arm entries than DeepLabCut come mostly from where each puts the "body centre" on a stretched mouse, not from tracking errors; no tracker change was made.

Session 9 (2026-11-16), gap 18. On Sturman et al.'s 24 plus-maze videos Vole had 1.4 fewer open-arm
entries (of 16.5) and 6.3 s less open-arm time (of 116 s) than DeepLabCut's tracking, scored with the
same zones and rule (body centre 2 cm into the arm). Scripts: `eval/tools/epm_open_arm_gap/`; output:
`eval/results/sturman_dlc/open_arm_gap.txt`. All measured.

- Vole's body centre (the outline's centroid, tail excluded, as EthoVision's centre point) sits behind
  DeepLabCut's "bodycentre" (a point people placed on the mid-back when training it), along the body:
  0.35 cm towards the tail on open arms, 0.08 cm on closed arms, 0.14 cm in the centre. The mouse is
  more stretched on open arms (DeepLabCut nose-to-tail-base 8.6 cm against 7.0 cm in closed arms),
  and a stretched mouse's thin neck and head pull the area centroid less than they pull the mid-back
  point. Mice on open arms face outward more often, so "towards the tail" is "inward" there (0.48 cm
  inward when facing out, 0.12 cm outward when facing in). Also 0.2 cm behind along the direction of
  travel in every zone (probably part of a frame of timing between the two; not pursued).
- Moving DeepLabCut's point 4% of its body length towards the tail base closes half the entry gap
  (1.38 -> 0.62) and a quarter of the time gap (6.3 -> 4.7 s).
- On the 5 videos three of Sturman's raters labelled, 75% of the time DeepLabCut calls "open arm" and
  Vole does not falls in a labelled head dip or stretch, against 53% of all open-arm time; protected
  stretches (hind paws still in the protected part) are 25% of it against 6%. So the disputed seconds
  are mostly a mouse stretching or dipping its head from the centre: under a four-paws entry rule
  neither tracker's count is the "right" one, and Vole's lower count is the closer of the two to it.

What this means: the gap is a convention (which point of the body decides the zone), like the
Y-maze entry rule. The plus maze's headline rule stays body centre 2 cm in (the published default);
the outline (body-share) rule is the way to state "most of the body in the arm". Do not "fix" the
centroid towards DeepLabCut's point: neither point is the truth, and EthoVision-style centroids are
what labs compare with (not tried, so its effect on the 0.4-0.5 cm agreement is unknown). If a lab scores with all four
paws, offer the body-share rule, and check it against a person's scoring when one exists.
