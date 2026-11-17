"""Draw the tracker's worst frames for one scenario, truth in green and result in red.

    uv run python eval/tools/debug_sheet.py SCENARIO OUT.jpg [--n 12] [--even]

``--even`` shows evenly spaced frames instead of the worst ones.
Truth: green circle = nose, green dot = body centre, blue circle = tail base.
Result: red cross = nose, red dot = centre, yellow cross = tail base, magenta = outline.
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np

from vole.evaluation.harness import context_for, prepare_case
from vole.synth import assay_scenarios, standard_scenarios
from vole.tracking.classical.tracker import track_video
from vole.tracks import FrameState
from vole.video import VideoReader

ZOOM = 3


def at(p) -> tuple[int, int]:
    """Picture coordinates to zoomed-tile coordinates."""
    return int(round((p[0] + 0.5) * ZOOM)), int(round((p[1] + 0.5) * ZOOM))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--even", action="store_true")
    args = ap.parse_args()

    result = prepare_case({**standard_scenarios(), **assay_scenarios()}[args.scenario])
    pred = track_video(result.video_path, context_for(result))
    truth = result.truth
    tc, pc = truth.point("body_centre"), pred.point("body_centre")
    err = np.hypot(*(pc - tc).T)
    ghost = np.isfinite(pc[:, 0]) & ~np.isfinite(tc[:, 0])
    missed = ~np.isfinite(pc[:, 0]) & np.isfinite(tc[:, 0])
    head_err = np.abs(np.degrees(np.arctan2(np.sin(pred.orientation[:, 0] - truth.orientation[:, 0]),
                                            np.cos(pred.orientation[:, 0] - truth.orientation[:, 0]))))
    score = np.nan_to_num(err, nan=0.0) + 1000.0 * ghost + 500.0 * missed + np.nan_to_num(head_err, nan=0.0) * 0.5
    if args.even:
        picks = np.linspace(0, truth.n_frames - 1, args.n).astype(int)
    else:
        order = np.argsort(-score)
        picks = []
        for i in order:  # spread the picks: skip frames next to one already chosen
            if all(abs(int(i) - p) > 8 for p in picks):
                picks.append(int(i))
            if len(picks) == args.n:
                break
        picks = np.array(sorted(picks))
    print(f"{args.scenario}: ghosts={int(ghost.sum())} missed={int(missed.sum())} "
          f"median centre error={np.nanmedian(err):.2f}px flips={(head_err > 90).sum()} "
          f"doubtful={(pred.state[:, 0] == FrameState.DOUBTFUL).sum()} "
          f"trial_start={pred.attrs.get('trial_start_s')}")

    tiles = []
    with VideoReader(result.video_path) as reader:
        for i in picks:
            img = cv2.cvtColor(reader.read(int(i)), cv2.COLOR_GRAY2BGR)
            big = cv2.resize(img, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)

            if np.isfinite(tc[i, 0]):
                cv2.circle(big, at(truth.point("nose")[i]), 7, (0, 255, 0), 1)
                cv2.circle(big, at(tc[i]), 2, (0, 255, 0), -1)
                cv2.circle(big, at(truth.point("tail_base")[i]), 7, (255, 128, 0), 1)
            if np.isfinite(pc[i, 0]):
                poly = pred.outlines.get(int(i))
                if len(poly):
                    cv2.polylines(big, [np.array([at(p) for p in poly], np.int32)], True, (255, 0, 255), 1)
                cv2.drawMarker(big, at(pred.point("nose")[i]), (0, 0, 255), cv2.MARKER_CROSS, 12, 2)
                cv2.circle(big, at(pc[i]), 2, (0, 0, 255), -1)
                cv2.drawMarker(big, at(pred.point("tail_base")[i]), (0, 255, 255), cv2.MARKER_TILTED_CROSS, 12, 2)
            c = pc[i] if np.isfinite(pc[i, 0]) else (tc[i] if np.isfinite(tc[i, 0]) else (img.shape[1] / 2, img.shape[0] / 2))
            half = 150
            cx, cy = at(c)
            x0 = int(np.clip(cx - half, 0, big.shape[1] - 2 * half))
            y0 = int(np.clip(cy - half, 0, big.shape[0] - 2 * half))
            tile = big[y0 : y0 + 2 * half, x0 : x0 + 2 * half].copy()
            state = FrameState(int(pred.state[i, 0])).name.lower()
            cv2.putText(tile, f"f{i} {state} c={pred.frame_confidence[i, 0]:.2f}", (4, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
            tiles.append(tile)
    cols = 4
    tiles = tiles[: len(tiles) - len(tiles) % cols] or tiles
    rows = [np.hstack(tiles[k : k + cols]) for k in range(0, len(tiles), cols)]
    cv2.imwrite(args.out, np.vstack(rows))


if __name__ == "__main__":
    main()
