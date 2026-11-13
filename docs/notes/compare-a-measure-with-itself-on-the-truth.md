Summary: To test whether tracking error changes a measure, compare the measure on the tracker's output with the same measure on the true track, not with a raw quantity.

**What happened (2026-11-13).** The harness first judged "distance travelled" by the raw path of the tracked centre against the raw true path. Raw paths always fail: sub-pixel tremble adds 20–50 cm per minute to a resting animal. Switching to the filtered distance measure against the *raw* true path failed the other way, by 6–11%: in the synthetic videos a resting animal's centre drifts as its head moves, and the measure, by design, does not count that as travel. A perfect tracker also failed the "extra distance while resting" bar for the same reason, which is how the flaw was found (the harness has a test that a perfect tracker passes every bar).

**Fix.** `_distance_measure()` in `evaluation/harness.py` computes the measure on both tracks and compares them. The raw true path is still reported beside it.

**How to apply.**
- Every acceptance bar on a *measure* compares like with like: the measure from tracking against the measure from truth.
- Keep the "perfect tracker passes every bar" test. Any new bar must pass it.
- "Distance travelled" has no physical ground truth; it is defined by its smoothing window and minimum step. Always state both.
