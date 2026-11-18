Summary: a DeepLabCut or SLEAP results row is that tool's frame count, not Vole's frame; time always comes from Vole's own reading of the video, and a frame without a confident body centre counts as not found with all its points dropped.

- Neither tool stores time. `vole.pose.importers.table_to_tracks` puts row `r` on Vole frame
  `r + frame_offset` and takes the time from `VideoIndex.time_s`.
- On Sturman et al.'s videos DeepLabCut's rows sat 0-3 frames after Vole's frames (open field: 1 on 15
  of 20 videos; plus maze: 0 on 23 of 24, 3 on one), probably because their reader (OpenCV) counted
  frames differently. `suggest_frame_offset` finds it against the fast tracker's body centre. The
  application should run it on import and say what it found.
- DeepLabCut's `.h5` files keep their column names as Python pickles; Vole never unpickles another
  program's file, so DeepLabCut is imported from its `.csv` (the message says how to get one). A SLEAP
  `.slp` project must first be exported as an analysis `.h5`.
- Names: `centre` in Sturman's files is the arena's centre, not the mouse's. Only unambiguous names
  (`bodycentre`, `thorax`, `spine2`, `snout`, `tailbase`...) are guessed; otherwise the user is asked
  which point is the body centre (every zone measure reads it).
- Vole's rule "a frame marked not found carries no position" holds for imports too: where the body
  centre is below the likelihood cut-off (0.6, DeepLabCut's default) the nose and other points of that
  frame are dropped, and the import notes say how many animal-frames that was.
- Real SLEAP file (session 13): `movement`'s test data (gin.g-node.org/neuroinformatics/movement-test-data,
  CC BY 4.0; shared by N. Sirmpilatze, Sainsbury Wellcome Centre), a mouse on an elevated plus maze, analysis
  `.h5` and video in `eval/data/movement_sleap/` (checksums as published): 18,485 rows on the video's 18,485
  frames, found in 97.3%. Its `centre` is the mouse's centre, Sturman's is the arena's: the reason ambiguous
  names are asked, not guessed.
