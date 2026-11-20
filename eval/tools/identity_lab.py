"""Try ways of learning identity on pictures saved from one tracking run, without tracking again, and judge
each against the person's names (UDMT three mice).

    VOLE_IDENTITY_DUMP=eval/out/udmt/dump.npz uv run --extra train python eval/tools/udmt_real.py --identity auto --tag _diag
    uv run --extra train python eval/tools/identity_lab.py eval/out/udmt/dump.npz eval/out/udmt/auto_diag/tracks.nc \
        [--network light|wide|deep] [--batches N] [--seed S]

For each stretch (fragment) the group learned, its vote share, and the person's identity on the annotated frames
inside it: share of frames right, by vote share; the exam numbers the tracker would see.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "eval" / "tools"))

from udmt_real import BODY_PX, NEAR_S, ground_truth  # noqa: E402

from vole.identity import assign_identities, build_fragments  # noqa: E402
from vole.identity.fragments import chain_exam, contact_verdict, picture_probabilities  # noqa: E402
from vole.identity.learn import LearnSettings, learn_embeddings  # noqa: E402
from vole.tracks import load_tracks  # noqa: E402


def person_ids(tracks) -> tuple[list[int], np.ndarray]:  # noqa: ANN001
    """The person's identity of each final name at each annotated frame (-1 unknown), as udmt_real judges."""
    gt = ground_truth()
    frames = sorted(f for f in gt if f < tracks.n_frames)
    ids = sorted({i for f in frames for i in gt[f]})
    who = np.full((len(frames), tracks.n_individuals), -1)
    for r, f in enumerate(frames):
        pos = tracks.position[f, :, 0]
        boxes = np.array([gt[f][i] for i in ids])
        d = np.hypot(*(pos[:, None, :] - boxes[None]).transpose(2, 0, 1))
        d = np.where(np.isfinite(d), d, 1e9)
        t = tracks.time_s[f]
        touching = {k for c in tracks.attrs["contacts"] if c["start_s"] - NEAR_S <= t <= c["stop_s"] + NEAR_S
                    for k in c["animals"]}
        rows, cols = linear_sum_assignment(d)
        for a, b in zip(rows, cols, strict=True):
            if d[a, b] <= 0.6 * BODY_PX and a not in touching:
                who[r, a] = ids[b]
    return frames, who


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("tracks")
    ap.add_argument("--network", default="light")
    ap.add_argument("--batches", type=int, default=4000)
    ap.add_argument("--pairs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    d = np.load(args.dump)
    tracks = load_tracks(args.tracks)
    n = d["perm"].shape[1]
    contacts = [(float(s), float(e), [int(a) for a in an if a >= 0])
                for s, e, an in zip(d["c_start"], d["c_stop"], d["c_animals"], strict=True)]
    certain = [c for c, k in zip(contacts, d["c_certain"], strict=True) if k]
    frags = build_fragments(d["label"], d["t"], contacts)
    st = LearnSettings(network=args.network, max_batches=args.batches, pairs_per_batch=args.pairs, seed=args.seed,
                       max_seconds=3600)
    res = learn_embeddings(d["pics"], frags, n, st)
    ident = assign_identities(res.embeddings, frags, n, seed=args.seed)
    # vote share per fragment
    use = frags.of >= 0
    prob = picture_probabilities(res.embeddings[use].astype(np.float64), ident.centres)
    votes = np.zeros((len(frags), n))
    np.add.at(votes, (frags.of[use], np.argmax(prob, 1)), 1.0)
    share = votes.max(1) / np.maximum(votes.sum(1), 1)
    # distance margin: median over a fragment's pictures of (distance to the second nearest centre - to its own)
    # / spread of pictures around their centre
    emb = res.embeddings.astype(np.float64)
    dist = np.sqrt(((emb[:, None, :] - ident.centres[None]) ** 2).sum(-1))
    own_d = dist[np.arange(len(emb)), np.argmin(dist, 1)]
    spread = float(np.median(own_d[use]))
    margin = np.zeros(len(frags))
    for f in range(len(frags)):
        g = int(ident.fragment_group[f])
        if g < 0:
            continue
        dd = dist[frags.of == f]
        others = np.delete(dd, g, axis=1).min(1)
        margin[f] = float(np.median(others - dd[:, g])) / spread
    # against the person
    frames, who = person_ids(tracks)
    perm, time_s = d["perm"], d["time_s"]
    rows = []
    for f in range(len(frags)):
        for r, fr in enumerate(frames):
            t = time_s[fr]
            if frags.start_s[f] <= t <= frags.stop_s[f]:
                a = int(np.flatnonzero(perm[fr] == frags.label[f])[0])
                if who[r, a] >= 0 and ident.fragment_group[f] >= 0:
                    rows.append((f, int(ident.fragment_group[f]), int(who[r, a])))
    gs = sorted({g for _, g, _ in rows})
    ids = sorted({i for _, _, i in rows})
    cnt = np.array([[sum(1 for _, g2, i2 in rows if g2 == g and i2 == i) for i in ids] for g in gs])
    gr, ic = linear_sum_assignment(-cnt)
    m = {gs[x]: ids[y] for x, y in zip(gr, ic, strict=True)}
    ok = np.array([m.get(g) == i for _, g, i in rows])
    sh = np.array([share[f] for f, _, _ in rows])
    sz = np.array([frags.size[f] for f, _, _ in rows])
    agree = checked = 0
    for s, e, w in certain:
        v, _ = contact_verdict(frags, ident, s, e, w, contacts)
        if v is not None:
            checked += 1
            agree += v == w
    far_agree, far = chain_exam(frags, ident, certain, contacts)
    print(f"network={args.network} batches={res.batches} ({res.stopped}) {res.seconds:.0f}s sil={ident.silhouette:.3f} "
          f"| frames right {ok.mean():.3f} of {len(ok)} | exam neighbours {agree}/{checked}, far {far_agree}/{far}")
    for lo in (0.0, 0.7, 0.8, 0.9, 0.95):
        sel = sh >= lo
        print(f"  vote share >= {lo:.2f}: {ok[sel].mean() if sel.any() else float('nan'):.3f} right of {sel.sum()} frames")
    for lo in (10, 30, 100):
        sel = sz >= lo
        print(f"  pictures >= {lo}: {ok[sel].mean() if sel.any() else float('nan'):.3f} right of {sel.sum()} frames")
    mg = np.array([margin[f] for f, _, _ in rows])
    for lo in (0, 1, 2, 3, 4, 6):
        sel = mg >= lo
        print(f"  distance margin >= {lo}: {ok[sel].mean() if sel.any() else float('nan'):.3f} right of {sel.sum()} frames")
    judged = sorted({f for f, _, _ in rows})
    right_f = [f for f in judged if all(o for (f2, _, _), o in zip(rows, ok, strict=True) if f2 == f)]
    print("  margins of right fragments, quantiles 5/10/25/50%:",
          np.round(np.percentile([margin[f] for f in right_f], [5, 10, 25, 50]), 2).tolist(),
          "all fragments:", np.round(np.percentile(margin[ident.fragment_group >= 0], [5, 10, 25, 50]), 2).tolist())
    wrong = sorted({f for (f, g, i), o in zip(rows, ok, strict=True) if not o})
    print("  wrong fragments:", [(int(frags.label[f]), round(float(frags.start_s[f]), 1), round(float(frags.stop_s[f]), 1),
                                  int(frags.size[f]), round(float(share[f]), 2), round(float(margin[f]), 2)) for f in wrong])


if __name__ == "__main__":
    main()
