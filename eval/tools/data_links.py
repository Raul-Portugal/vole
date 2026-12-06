"""Where the bulky evaluation folders live, and the links that keep their old paths working.

``eval/data`` (downloaded datasets), ``eval/out`` (outputs of checks and experiments) and ``eval/envs`` (other
tools' environments) live on the data disk, under ``$VOLE_DATA/repo/`` (default ``D:/vole-data/repo/``). Each old
path is a Windows directory junction to its folder there, so every tool, test and document keeps its path
(``docs/DISK-PLAN.md``, ``docs/notes/bulky-folders-live-on-the-data-disk.md``).

    uv run python eval/tools/data_links.py status      # where each link points, and whether the disk is there
    uv run python eval/tools/data_links.py link        # remake the links (e.g. the disk got another letter)
    uv run python eval/tools/data_links.py link --root E:/vole-data

``link`` replaces only links; it never touches a real folder or anything on the data disk.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LINKS = {"eval/data": "eval-data", "eval/out": "eval-out", "eval/envs": "eval-envs"}


def default_root() -> Path:
    return Path(os.environ.get("VOLE_DATA", "D:/vole-data"))


def describe(path: Path) -> str:
    if path.is_junction() or path.is_symlink():
        target = os.readlink(path)
        if target.startswith("\\\\?\\"):
            target = target[4:]
        there = "disk connected" if Path(target).is_dir() else "TARGET MISSING (is the data disk connected?)"
        return f"link -> {target}  ({there})"
    if path.is_dir():
        return "a real folder on this disk (not linked)"
    return "missing"


def status(_args) -> int:
    for rel in LINKS:
        print(f"{rel:10s} {describe(REPO / rel)}")
    return 0


def link(args) -> int:
    root = Path(args.root) if args.root else default_root()
    bad = 0
    for rel, name in LINKS.items():
        path, target = REPO / rel, root / "repo" / name
        if not target.is_dir():
            print(f"{rel}: {target} does not exist; left as it is")
            bad += 1
            continue
        if path.is_junction() or path.is_symlink():
            os.rmdir(path)  # removes the link only, never what it points to
        elif path.exists():
            print(f"{rel}: is a real folder or file; left as it is (move it by hand first)")
            bad += 1
            continue
        subprocess.run(["cmd", "/c", "mklink", "/J", str(path), str(target)], check=True,
                       stdout=subprocess.DEVNULL)
        print(f"{rel:10s} {describe(path)}")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status").set_defaults(func=status)
    p = sub.add_parser("link")
    p.add_argument("--root", help="the data folder (default $VOLE_DATA or D:/vole-data)")
    p.set_defaults(func=link)
    args = ap.parse_args()
    if sys.platform != "win32":
        print("the links are Windows junctions; on other systems use symbolic links by hand")
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
