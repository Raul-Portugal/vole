"""Learned identity on the drawn videos of several animals: what the learned look said at each contact and
whether it was right.

    uv run --extra train python eval/tools/identity_check.py [--set ident|social] [--group tune|test]
        [--only NAME] [--identity auto|off] [--reuse]

``ident`` videos have mice that differ a little (size, two faint marks each); ``social`` videos have
identical drawn mice, on which the learned look must not decide wrongly. Writes
eval/out/identity_check/<set>_<group>.json and prints one line per video.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "eval" / "tools"))

from social_contacts import judge  # noqa: E402

from vole.evaluation.harness import context_for, prepare_case  # noqa: E402
from vole.evaluation.identity import identity_metrics  # noqa: E402
from vole.synth import identity_scenarios, social_scenarios  # noqa: E402
from vole.tracking.classical.multi import track_video_multi  # noqa: E402
from vole.tracks import load_tracks, save_tracks  # noqa: E402


def verdict_right(c: dict) -> bool | None:
    """Was the learned look's verdict right? (pairs, or when it equals the names chosen)"""
    if not c.get("identity_exchange") or c["right"] is None:
        return None
    if c["identity_exchange"] == c["exchange"]:
        return c["right"]
    if len(c["animals"]) == 2:
        return not c["right"]
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="ident", choices=["ident", "social"])
    ap.add_argument("--group", default="tune")
    ap.add_argument("--only", default="")
    ap.add_argument("--identity", default="auto")
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()
    out_dir = REPO / "eval" / "out" / "identity_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    scen = (identity_scenarios if args.set == "ident" else social_scenarios)(args.group)
    videos = []
    for name, sc in scen.items():
        if args.only and args.only not in name:
            continue
        res = prepare_case(sc)
        path = out_dir / f"{name}_{args.identity}.nc"
        t0 = time.perf_counter()
        if args.reuse and path.exists():
            tr = load_tracks(path)
        else:
            tr = track_video_multi(res.video_path, context_for(res, n_animals=len(sc.animals)),
                                   learned_identity=args.identity)
            save_tracks(tr, path)
        elapsed = time.perf_counter() - t0
        body_px = sc.animals[0].length_cm * res.px_per_cm
        contacts = judge(tr, res.truth, body_px)
        for c in contacts:
            c["verdict_right"] = verdict_right(c)
        idm = identity_metrics(tr, res.truth, body_px)
        rec = tr.attrs.get("learned_identity", {})
        v = [c for c in contacts if c["verdict_right"] is not None]
        sure = [c for c in v if c["identity_sure"] >= 0.99]
        row = {
            "video": name, "seconds": round(elapsed, 1), "learned_identity": rec,
            "contacts": len(contacts), "listed": sum(c["listed"] for c in contacts),
            "decided_by_identity": sum(c["decided_by"] == "identity" for c in contacts),
            "wrong_after_contact": sum(c["right"] is False for c in contacts),
            "wrong_unlisted": sum(c["right"] is False and not c["listed"] for c in contacts),
            "verdicts": len(v), "verdicts_right": sum(c["verdict_right"] for c in v),
            "sure_verdicts": len(sure), "sure_right": sum(c["verdict_right"] for c in sure),
            "identity_accuracy": idm["identity_accuracy"], "name_changes": idm["name_changes"],
            "unlisted_name_changes": idm["unlisted_name_changes"],
            "contact_rows": contacts,
        }
        videos.append(row)
        print(f"{name:30s} {elapsed:6.0f}s used={rec.get('used')} sil={rec.get('fragment_silhouette', float('nan')):.2f} "
              f"train={rec.get('seconds', 0)}s/{rec.get('batches', 0)} on {rec.get('device', '-')} | contacts "
              f"{row['contacts']} listed {row['listed']} by-id {row['decided_by_identity']} wrong {row['wrong_after_contact']} "
              f"wrong-unlisted {row['wrong_unlisted']} | verdicts {row['verdicts_right']}/{row['verdicts']} "
              f"sure {row['sure_right']}/{row['sure_verdicts']} | acc {row['identity_accuracy']:.3f} "
              f"changes {row['name_changes']} unlisted {row['unlisted_name_changes']} | {rec.get('why', '')}",
              flush=True)
    (out_dir / f"{args.set}_{args.group}_{args.identity}.json").write_text(json.dumps(videos, indent=1, default=str))


if __name__ == "__main__":
    main()
