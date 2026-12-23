Summary: a classifier's smoothing chosen by the mean kappa per video is pulled wrong by videos without the behaviour; one kappa over the videos joined finds more attacks but missed one of its three bars, so it is on the branch `tidying-rule`, not in Vole.

Session 38 (2026-12-23), from the independent review of the behaviour comparison. `vole.behaviour.classify.choose_smoothing` takes the
combination of threshold, smoothing, shortest bout and joined gaps with the best mean kappa per held-out video. In a video where the person
never scored the behaviour, kappa is undefined if nothing is marked (left out of the mean) and 0 as soon as one frame is marked. So strict
combinations win for reasons that have nothing to do with the videos that hold the behaviour. CalMS21: attack is in 18 of the 70
training videos.

**Written before measuring.** One candidate: Cohen's kappa of all held-out moments joined over the videos. It is kept only if all hold:

1. CalMS21 training videos, each judged with a smoothing chosen without its fold: F1 of attack over all videos joined at least 0.02
   higher; investigation and mount no more than 0.005 lower.
2. CalMS21 test videos, once: attack F1 not lower, the average of the three not lower (0.765 and 0.846 now).
3. Sturman (every video holds every behaviour, so nothing should be gained): mean kappa with the three people no more than 0.01 lower
   for any open-field behaviour, 0.02 for any plus-maze one (five videos), 0.005 for the average of the seven.

Other rules are measured for information only, not to choose from.

**Measured (2026-12-23, `eval/tools/tidying_rule.py`, `eval/results/tidying_rule/summary.json`).**

| Bar | Now | Joined kappa | Held? |
|---|---|---|---|
| 1. Attack F1, 70 training videos, nested | 0.711 | 0.722 (+0.011; 95% range over videos -0.022 to 0.042) | **No** (+0.02 asked) |
| 1. Investigation, mount, the same | 0.857, 0.850 | 0.854, 0.852 | Yes |
| 2. Attack F1, 19 test videos | 0.765 | 0.805 (range of the gain 0.009 to 0.063) | Yes |
| 2. Average of the three, test | 0.846 | 0.859 | Yes |
| 3. Sturman, average kappa of seven | 0.576 | 0.579 (free rearing +0.015, stretches +0.022, plus-maze rearing -0.014, others within 0.005) | Yes |

What it trades: in the training videos it finds 350 s of the 468 s of attack instead of 299 s, and marks 152 s wrongly instead of 75 s (38 s
instead of 8 s in the 52 videos without attack, 3.8 hours). Kappa is better in 13 of the 18 videos with attack, worse in 3. On the
test videos 154 of 258 bouts are found instead of 138. So the old rule buys few false attacks with missed ones; F1 calls that nearly even.
It explains part of the missed short attacks, not most.

**Decided by the bars, and confirmed by the owner the same day: the old rule stays.** The bars were not moved afterwards. The change with its tests is on the local branch `tidying-rule`
(two drawn cases show the old rule too strict and too loose; the card there gives the mean kappa over the videos that hold the
behaviour and the seconds marked in the others). Taking it needs the owner's word, the full tests, and VALIDATION 17a and 16 measured again.
The plus-maze and open-field figures here use the other videos' models as the choice's basis, not the full training route.
