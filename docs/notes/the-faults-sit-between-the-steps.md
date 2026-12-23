Summary: the accuracy harness cannot see faults in the state kept between the application's steps; every critical fault of the third review was of that kind, so any change to `app/session.py`, `app/saved_session.py` or the run step needs the end-to-end test.

- Videos are keyed by their full path, never by file name; what is shown or written uses one unique label per video.
- A result belongs to the settings its run was *started* with. A result that comes back after the arena, scale or animal
  length changed is refused, not re-measured.
- Opening saved work sets everything, including what the file does not hold (back to its default). What cannot be opened
  (a video away) is kept and written back untouched.
- Setting a control from code sends its signal: block it, or the page clears results as if the user had clicked.
- Numbers typed with either decimal sign must read the same (`37.5` = `37,5`).
- An animal is its typed name: the same name in two videos is one animal in group tables, comparisons and pairs.
- Undefined is empty, not 0: zeros enter group means.
- `tests/app/test_study_end_to_end.py` walks one study through all of it in about 12 s. Extend it when a new step is added.
