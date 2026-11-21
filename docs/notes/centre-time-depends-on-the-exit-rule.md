The entry depth also decides when an animal has left an arm for the centre, so centre time depends on it; entries do not. Both centre times are exported.

- `assign_zones` is symmetric: a change of zone needs the body centre `entry_depth_cm` past the edge of the
  zone being left. Coming back from an arm, an animal stays "in the arm" until 2 cm onto the centre square.
- Measured on the owner's stored plus-maze tracks (session 20): counting the centre as "wherever the animal
  is in no arm" (arm left as soon as the body centre leaves it) raises centre time by a third to a half
  (MIR369 75.0 -> 108.4 s, MIR370 47.0 -> 68.8 s, MIR372 35.7 -> 46.8 s), taken from both arm types; open
  and closed entries barely change (4/13 -> 3/14, 4/8 -> 4/8, 1/6 -> 0/8).
- On the Y-maze the same idea with the 85%-of-the-body rule is harmful: a mouse backing a little out of an
  arm leaves and re-enters it, same-arm returns go from 2-4 to 12-30 per video and alternation falls from
  57-72% to 27-33%. So the default stays.
- Since then the plus maze (definition version 2), Y-maze (3) and T-maze (2) also export "Time with the body
  centre on the centre" (`time_on`: frame by frame, no entry rule), the convention of software that scores by
  the centre point alone. A worked example in `tests/measures/test_measures.py` (2.0 s by the rule, 3.0 s on
  the square).
- No person's scoring of zone times exists for these videos, so which convention is closer to a rater is
  not known.
