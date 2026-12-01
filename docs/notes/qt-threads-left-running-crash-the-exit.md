Summary: a Qt thread still running (a viewer's frame decoder, the pool's idle threads) when Python exits crashes the process after every test has passed; stop them, then delete the windows and shut Qt down.

Found when the public repository's continuous testing reported a failure on a run of 806 passing tests (2026-12-01):
the process died at exit (Windows access violation, exit 139 or 127 locally, 1 on GitHub's PowerShell), only when
`tests/app` had run, and only now and then for small groups (`test_batch_screens.py` with `test_videos_page.py`).

- The interface tests make pages with `FrameDecoder`s that no one stops (113 of them in `tests/app`). Ending the
  process with `os._exit` does not help: Qt's DLLs still detach and crash on the running threads.
- Deleting the windows in the `qapp` fixture's teardown crashed too, while the decoders still ran.
- What works (`tests/app/conftest.py`): `vole.app.threads.stop_background_threads()` (every decoder made is kept in
  a weak set and stopped; the global `QThreadPool` waited for), then close and delete the top-level windows, run the
  deferred deletes, `app.shutdown()`. The application calls the same function on `aboutToQuit`.
- Check a test run's exit status, not only its summary line: with output to a file, a crash at exit also loses
  the buffered summary.
