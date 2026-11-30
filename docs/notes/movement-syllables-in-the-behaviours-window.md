Movement syllables with at most 20 states, chosen on Sturman and diazepam, found the yohimbine effect on a set they were not chosen on, without false alarms; they are in the Behaviours window as a second kind of pattern.

What is in the application (`vole.behaviour.syllable_patterns`, Behaviours window "Find: Movement syllables"):
keypoint-MoSeq's model as rebuilt in `vole.behaviour.syllables`, at most 20 syllables, five fits, from every pose
point except the tracker's body centre and the tail beyond its base, over each video's analysis window. The result
is a `DiscoverResult`, so the table, clips, lanes, group comparison, methods paragraph and exports work as for
window patterns; each syllable is described by the window patterns' plain features averaged over its moments.
Files: `syllables.csv`, `syllable_use.csv`, `syllable_bouts.csv`. Needs pose points on every video (refused in
words otherwise). Six 10-minute videos: about 8 minutes on this laptop's processor.

Measured (docs/PARITY.md section 11; `eval/tools/parity/syllables_yohimbine.py`,
`eval/results/parity/syllables_yohimbine.json`): the Bohacek lab's yohimbine open field, 32 mice, the lab's own
DeepLabCut points, first 10 minutes, same protocol as diazepam. Vehicle against 6 and 3 mg/kg and all four groups:
p = 0.0005 (the floor of 2,000 shuffles), 13-16 of 19 syllables differ; random halves of the vehicle mice: 1 of 40
below 0.05. Fits agree (adjusted Rand 0.53-0.61), median syllable 0.43 s.

Things that went wrong:
- The Behaviours player drew the tracking for the frame it had asked the decoder for, over whatever picture had
  arrived, so after a jump to a bout (or while playing) the outline sat beside the mouse. It now draws, and names
  bouts, for the picture on show (`BehaviourPlayer.shown`). Review already did this. Any new player must too.
- Adding a video to a session clears its results: a script that builds a study must add every video first and
  then give each its tracks.
