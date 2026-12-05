Summary: Mice asleep in one heap for a whole hour file become part of the "empty cage" the tracker learns from that file, so they are never found; the cure is the same cage's empty picture from neighbouring hours, used only where this file is darker than both those hours and the floor, plus reporting a still heap as a heap instead of splitting it into four made-up positions.

Found 2026-12-05 (session 34, `docs/HOMECAGE.md` H0-H2) on drawn home-cage hours (`eval/tools/homecage_find.py`):
- The background is a typical picture of frames spread over the file. A heap that never moves is in every one of
  them, so it is learned as floor: 0% found in a daytime hour. The same happened, in short, with the resting animal
  of `resting-animal-and-the-learned-background.md`; in a home cage it is the normal day, not an exception.
- The other hours of the same cage see the floor where the heap is now, but they also see old nests, moved bedding
  and the heap in other places. Taking their picture wholesale brings an old nest back as a dark "mouse". So the
  repair (`tracking/classical/absorbed.py`) changes a pixel only where this file's empty cage is darker than both the
  other hours' empty cage and the typical floor, in patches of at least a third of a mouse.
- A single file with no neighbouring hours cannot be repaired this way (the drawn cage-change hour: its first-five-
  minute heap stays absorbed). In real use every hour has neighbours; the first hour of a study does not.
- A heap of four is one shape; splitting it four ways by size gives guesses, not mice. Stillness tells a sleeping
  heap from awake mice bunched at the food: the heap's middle stays within 0.05 body lengths on 80% of the frames
  30 s either side (awake bunches: 0% called heaps; sleeping heaps: 95%). A 5 s window and 0.3 body lengths called
  awake mice at the food a heap. Set on drawn mice only: check on real infrared video before trusting.
- A cage change inside a file needs its own empty cage for each side, and the change is a moment when names may
  have been exchanged (all mice out of the cage): list it for review. Without that, 9 name changes went unlisted.
- **A mouse not seen yet is counted in a heap only if the heap was there from the start of the file.** At first any mouse never seen in the file was counted in any heap. A heap that formed later then took a mouse that had been out of sight all along (in the shelter, say), and the mouse's sleep and zone were credited to the heap. Mice asleep together when the recording starts are the case the rule is for. A mouse that has been seen is counted only if it was last seen near the heap. Found by the independent review (H8); `tests/test_heaps.py`.
