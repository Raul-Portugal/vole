Summary: An implant cable is still mistaken for the tail in about 29% of frames of the cable scenario; three per-frame rules were tried and withdrawn.

**State (2026-11-13).** In the synthetic `tether` scenario the body centre is right (0.4 mm) but head and tail are exchanged in 29% of frames. The owner's sample videos have no cables, so this does not affect current results.

**Why it is hard.** At working size a thin cable breaks into a fragment about as long as a tail, attached a few pixels behind the nose. In one frame it looks like a tail at the wrong end.

**Tried and withdrawn.**
- "A tail attaches within 0.75 half-widths of a body end": the cable attaches about as close to the nose end.
- "A tail leaves along the body's direction": real tails curl, and real tails that failed the rule were then treated as cables, which pointed the head the wrong way in 2–12% of frames in other scenarios and on real frames.
- Treating every thin piece that is not a tail as a cable: same harm.

**What remains in the code.** A thin piece counts as a cable only when it clearly leaves the watched area or is longer than 1.5 body lengths; then the end it is attached to is taken as the head, with moderate confidence.

**Idea not yet tried.** Over the whole video, a cable's far end stays at one fixed point (the commutator) while a tail's far end moves with the animal. Collect the direction of every thin piece per frame, look for a common point they converge on, and reclassify. A checkbox "the animal wears a head cable" would make this cheap and safe.
