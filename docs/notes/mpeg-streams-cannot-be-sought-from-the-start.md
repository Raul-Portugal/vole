Summary: `.ts` and `.mts` files start at a time other than 0 and seek badly, so the reader opens them again and reads from the first frame; pixel shape and rotation are in the index and must be used.

- Seeking to the first frame of an MPEG stream can land after it: the first stretch was unreadable and the message blamed a
  damaged file. `video/reader.py` (`_seek`, `_reopen`) reads forward from the beginning instead. Drawn `.mpg` files already read correctly; the third review
  reported them failing too, which could not be reproduced.
- One damaged packet is passed over; it does not end the reading.
- `VideoIndex.pixel_aspect` other than 1 (DVD, analogue capture) is said on the Videos step; distances are not corrected.
- Phone videos stored turned: Vole's frames are the stored ones, another tool's points may be on the turned picture.
  `pose.importers.table_for_video` turns them back.
