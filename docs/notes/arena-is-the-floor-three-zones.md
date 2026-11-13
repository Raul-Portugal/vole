Summary: The user's arena is the floor exactly; the tracker adds its own lean-over tolerance and a watched band, and learns the background only from frames with nothing foreign in view.

**What happened (2026-11-13).** The harness first handed the tracker an arena mask padded by 0.6 body lengths. Three problems followed, all hidden by that padding:

1. A sleeve crossing the dark surround was brighter than it. The rule that protects a resting dark animal ("use the brighter group of samples") then kept the sleeve as background, and its footprint was detected as an animal for the rest of the video.
2. A hand is only about twice a mouse's area at working size, so size alone does not exclude it; and where the arm crossed a wall of similar grey it was not visibly connected to the hand.
3. An animal leaning over an open edge must not be mistaken for something reaching in.

**What works.**
- Three zones, built once per video (`SearchArea` in `segment.py`): the *floor* (the user's polygons), a *tolerance* band of half a body length where the animal's silhouette is still accepted, and a *watched* band of one more body length where any change counts, darker or brighter.
- Something is "reaching in" when the body-thick change in the watched band exceeds 0.4 animal areas, for the frame as a whole, without requiring it to be connected to anything on the floor. Thin things (tail, cable) are filtered out first.
- The background is learned twice. A first estimate (each pixel's most common value) finds the sampled frames with something reaching in; the final estimate leaves those frames out.
- The resting-animal rule applies only inside floor plus tolerance.

**How to apply.** Test contexts must give the tracker what a user gives: the floor, exactly. Any padding belongs in the tracker, named and explained.
