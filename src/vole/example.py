"""The example video shipped with Vole, for a first try without one's own videos.

A five-and-a-half-minute plus-maze recording from Sturman et al. (2020), cut from the start of their
video EPM_6 without re-encoding (the packets are copied). The videos are CC BY 4.0, so the example
carries its credit (``CREDIT``) in a text file beside it.

Where it lives: packaged copies carry it in ``vole_example/``; a development checkout makes it once
with ``python -m vole.example make`` (from ``eval/data/sturman/EPM_6.mp4``, Zenodo 3608658), into
``src/vole/example_data/`` (not in git: videos never are).

``copy_example(folder)`` puts a copy where the user can write, so the results folder that the
analysis makes beside the video is theirs and survives uninstalling or updating Vole.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

NAME = "plus_maze_example.mp4"
CREDITS_NAME = "ABOUT THIS VIDEO.txt"
SOURCE = Path("eval/data/sturman/EPM_6.mp4")
SECONDS = 330.0  # the hand placing the mouse (about 25 s) and then five minutes of test

# what the user needs to know to analyse it; the arm length is not published with the videos
ARM_LENGTH_CM = 30.0
ANIMAL = "EPM_6"

CREDIT = (
    "Elevated plus maze example video\n"
    "================================\n\n"
    "The first 5.5 minutes of video EPM_6 from:\n"
    "  Sturman O, von Ziegler L, Schlappi C, Akyol F, Privitera M, Slominski D, Grimm C, Thieren L,\n"
    "  Zerbi V, Grewe B, Bohacek J (2020). Deep learning-based behavioral analysis reaches human\n"
    "  accuracy and is capable of outperforming commercial solutions.\n"
    "  Neuropsychopharmacology 45, 1942-1952. doi:10.1038/s41386-020-0776-y\n"
    "Videos: Zenodo record 3608658 (https://zenodo.org/records/3608658), licence CC BY 4.0\n"
    "(https://creativecommons.org/licenses/by/4.0/). Cut without re-encoding; nothing else changed.\n\n"
    "What you need to analyse it\n"
    "---------------------------\n"
    "- Test: elevated plus maze. The open arms run left and right in the picture.\n"
    "- The hand places the mouse on the maze in the first half minute; Vole finds when the test starts.\n"
    f"- Arm length: not published with the videos. Vole's example uses {ARM_LENGTH_CM:g} cm, an assumption,\n"
    "  so distances and speeds from it are approximate. Times and entries do not depend on it.\n\n"
    "How Vole did on the whole 10-minute video (measured, against the DeepLabCut tracking that\n"
    "Sturman's lab trained on these videos, not against a person): body centres a median 0.3 cm apart;\n"
    "open-arm time 118.8 s against 115.8 s; closed-arm entries 10 against 10.\n"
)


def bundled_dir() -> Path:
    """Where this copy of Vole keeps the example (it may not be there)."""
    frozen = getattr(sys, "_MEIPASS", None)
    if frozen:
        return Path(frozen) / "vole_example"
    return Path(__file__).resolve().parent / "example_data"


def example_path() -> Path | None:
    """The example video, or None when this copy of Vole has none."""
    p = bundled_dir() / NAME
    return p if p.is_file() else None


def default_folder() -> Path:
    """Documents\\Vole example (or the home folder's, where there is no Documents folder)."""
    docs = Path.home() / "Documents"
    return (docs if docs.is_dir() else Path.home()) / "Vole example"


def copy_example(folder: str | Path | None = None) -> Path:
    """Copy the example video and its credit into ``folder`` (made if needed); return the video's
    new path. A copy already there is kept, so earlier results beside it stay with it."""
    src = example_path()
    if src is None:
        raise FileNotFoundError("This copy of Vole has no example video.")
    dst_dir = Path(folder) if folder is not None else default_folder()
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / NAME
    if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
        shutil.copyfile(src, dst)
    (dst_dir / CREDITS_NAME).write_text(CREDIT, encoding="utf-8")
    return dst


def make(source: str | Path = SOURCE, out_dir: str | Path | None = None, seconds: float = SECONDS) -> Path:
    """Cut the first ``seconds`` of ``source`` into the example, copying packets (no encoder is used)."""
    import av

    out_dir = Path(out_dir) if out_dir is not None else bundled_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / NAME
    tmp = out.with_suffix(".part.mp4")
    with av.open(str(source)) as src, av.open(str(tmp), "w") as dst:
        vin = src.streams.video[0]
        vout = dst.add_stream_from_template(vin)
        for packet in src.demux(vin):
            if packet.dts is None:
                continue
            # stop at the first keyframe past the end: everything before it may be needed to decode
            # the frames before the end (a few frames past the end come along)
            if packet.is_keyframe and packet.pts is not None and float(packet.pts * vin.time_base) >= seconds:
                break
            packet.stream = vout
            dst.mux(packet)
    tmp.replace(out)
    (out_dir / CREDITS_NAME).write_text(CREDIT, encoding="utf-8")
    return out


if __name__ == "__main__":
    if sys.argv[1:2] == ["make"]:
        print(make(*sys.argv[2:3]))
    else:
        print(__doc__)
