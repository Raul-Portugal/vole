"""Command line for the accuracy harness: ``vole-eval run --suite smoke --tracker naive``."""

from __future__ import annotations

import argparse
import sys

from .harness import format_report, run_suite


def _trackers() -> dict:
    from .baseline import naive_tracker

    trackers = {"naive": naive_tracker}
    try:  # the real tracker arrives in milestone 1
        from vole.tracking.classical.tracker import track_video

        trackers["classical"] = track_video
    except ImportError:
        pass
    return trackers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vole-eval", description="Measure tracking accuracy and speed.")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run a tracker over test scenarios and score it")
    run.add_argument("--suite", default="smoke", choices=["smoke", "single", "assay", "social", "social-tune", "all"])
    run.add_argument("--tracker", default=None, help="which tracker (default: the best available)")
    run.add_argument("--no-record", action="store_true", help="do not append to the history file")
    args = parser.parse_args(argv)

    trackers = _trackers()
    name = args.tracker or ("classical" if "classical" in trackers else "naive")
    if name not in trackers:
        parser.error(f"unknown tracker {name!r}; available: {', '.join(trackers)}")
    report = run_suite(args.suite, trackers[name], name, record=not args.no_record)
    print(format_report(report))
    return 1 if report["bars_failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
