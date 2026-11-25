"""Fit keypoint-MoSeq on DeepLabCut-format pose CSVs. Run with eval/envs/kpms/Scripts/python.exe.

Workflow follows the keypoint-MoSeq docs: setup project, format keypoints, PCA to 90% variance, optional kappa scan
(target median syllable duration), AR-HMM fit then full model, seeds ranked by expected marginal likelihood, results.
Outputs in --out: <recording>.csv (frame,syllable; syllables reindexed by frequency, -1 = no label), summary.json,
and the keypoint-MoSeq project folder `kpms_project/`.
"""
import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd


def read_dlc(path, bodyparts):
    df = pd.read_csv(path, header=[0, 1, 2], index_col=0)
    bps = df.columns.get_level_values(1)
    co = df.columns.get_level_values(2)
    xy, cf = [], []
    for b in bodyparts:
        sel = bps == b
        if not sel.any():
            raise SystemExit(f"{path}: no bodypart {b}")
        xy.append(np.stack([df.loc[:, sel & (co == "x")].to_numpy()[:, 0],
                            df.loc[:, sel & (co == "y")].to_numpy()[:, 0]], -1))
        c = df.loc[:, sel & (co == "likelihood")]
        cf.append(c.to_numpy()[:, 0] if c.shape[1] else np.ones(len(df)))
    return np.stack(xy, 1).astype(np.float32), np.stack(cf, 1).astype(np.float32)


def run_lengths(z):
    z = np.asarray(z)
    z = z[z >= 0]
    if len(z) == 0:
        return np.array([])
    ch = np.flatnonzero(np.diff(z)) + 1
    b = np.r_[0, ch, len(z)]
    return np.diff(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+", required=True, help="directory(ies) or CSV files")
    ap.add_argument("--bodyparts", required=True, help="comma list, in body order (also the skeleton chain)")
    ap.add_argument("--anterior", default=None, help="heading front bodyparts (default: first bodypart)")
    ap.add_argument("--posterior", default=None, help="heading back bodyparts (default: tailbase if present, else last)")
    ap.add_argument("--fps", type=float, required=True)
    ap.add_argument("--kappa", type=float, default=None, help="kappa of the full model (AR-HMM stage uses 100x)")
    ap.add_argument("--ar-kappa", type=float, default=None,
                    help="kappa of the AR-HMM stage (default 100x --kappa); the docs tune kappa on the AR-HMM and lower "
                         "it 10-100x for the full model, which keeps syllables longer at the same kappa")
    ap.add_argument("--target-duration-s", type=float, default=None, help="scan kappa to reach this median duration")
    ap.add_argument("--scan-kappas", default="1e3,1e4,1e5,1e6,1e7,1e8,1e9")
    ap.add_argument("--scan-iters", type=int, default=25)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--ar-iters", type=int, default=50)
    ap.add_argument("--full-iters", type=int, default=200)
    ap.add_argument("--num-states", type=int, default=None, help="max syllables (default 100)")
    ap.add_argument("--jitter", type=float, default=1e-3, help="keypoint-MoSeq's jitter (docs: raise it for NaNs)")
    ap.add_argument("--parallel-message-passing", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.kappa is None and a.target_duration_s is None:
        a.kappa = 1e6

    from importlib.metadata import version

    import jax
    import keypoint_moseq as kpms

    files = []
    for p in a.input:
        files += sorted(glob.glob(os.path.join(p, "*.csv"))) if os.path.isdir(p) else [p]
    bp = [b.strip() for b in a.bodyparts.split(",")]
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    proj = out / "kpms_project"
    ant = a.anterior.split(",") if a.anterior else [bp[0]]
    post = a.posterior.split(",") if a.posterior else ["tailbase" if "tailbase" in bp else bp[-1]]
    kpms.setup_project(str(proj), overwrite=True, bodyparts=bp, use_bodyparts=bp,
                       skeleton=[[bp[i], bp[i + 1]] for i in range(len(bp) - 1)],
                       anterior_bodyparts=ant, posterior_bodyparts=post, fps=a.fps, verbose=False)

    def config():
        return kpms.load_config(str(proj))

    coords, confs, names = {}, {}, []
    for f in files:
        n = Path(f).stem
        coords[n], confs[n] = read_dlc(f, bp)
        names.append(n)
    print(f"{len(files)} recordings, {sum(len(v) for v in coords.values())} frames, jax {jax.devices()}",
          flush=True)

    data, metadata = kpms.format_data(coords, confs, **config())
    pca = kpms.fit_pca(**data, **config())
    kpms.save_pca(pca, str(proj))
    cs = np.cumsum(pca.explained_variance_ratio_)
    latent = int(min(10, np.searchsorted(cs, 0.9) + 1))  # docs: 90% of the variance or 10, whichever is lower
    kpms.update_config(str(proj), latent_dim=latent)
    if a.num_states:
        kpms.update_config(str(proj), num_states=a.num_states)
    print(f"PCA: {latent} components explain {cs[latent - 1]:.3f} of variance", flush=True)

    def new_model(seed, kappa):
        m = kpms.init_model(data, pca=pca, seed=jax.random.PRNGKey(seed), **config())
        return kpms.update_hypparams(m, kappa=kappa)

    def median_dur_s(model):
        z = np.asarray(model["states"]["z"])
        runs = np.concatenate([run_lengths(r) for r in z]) if z.ndim == 2 else run_lengths(z)
        return float(np.median(runs)) / a.fps if len(runs) else float("nan")

    scan = []
    kappa = a.kappa
    t_scan = 0.0
    if a.target_duration_s is not None:
        t0 = time.time()
        for k in [float(x) for x in a.scan_kappas.split(",")]:
            m = new_model(0, k)
            m, _ = kpms.fit_model(m, data, metadata, str(proj), f"scan_{k:g}", ar_only=True,
                                  num_iters=a.scan_iters, generate_progress_plots=False, verbose=False)
            d = median_dur_s(m)
            scan.append({"kappa": k, "median_duration_s": d})
            print(f"scan kappa {k:g}: median duration {d:.3f}s", flush=True)
        t_scan = time.time() - t0
        ks = np.array([s["kappa"] for s in scan])
        ds = np.array([s["median_duration_s"] for s in scan])
        kappa = float(ks[np.argmin(np.abs(np.log(ds) - np.log(a.target_duration_s)))])
        order = np.argsort(ds)
        if ds.min() <= a.target_duration_s <= ds.max():
            kappa = float(10 ** np.interp(np.log(a.target_duration_s), np.log(ds[order]), np.log10(ks[order])))
        print(f"chosen kappa {kappa:g}", flush=True)

    fits = []
    for seed in range(a.seeds):
        name = f"seed{seed}"
        t0 = time.time()
        m = new_model(seed, a.ar_kappa or kappa * 100)  # AR-HMM stage: larger kappa, as in the docs
        m, _ = kpms.fit_model(m, data, metadata, str(proj), name, ar_only=True, num_iters=a.ar_iters,
                              generate_progress_plots=False, verbose=False)
        t_ar = time.time() - t0
        m, _d, _md, it = kpms.load_checkpoint(str(proj), name)
        m = kpms.update_hypparams(m, kappa=kappa)
        t0 = time.time()
        pmp = {"auto": None, "on": True, "off": False}[a.parallel_message_passing]
        target = it + a.full_iters
        restarts = 0
        while True:  # the full model sometimes stops on NaNs: go back to the last saved state with a new key
            m, _ = kpms.fit_model(m, data, metadata, str(proj), name, ar_only=False, start_iter=it,
                                  num_iters=target, generate_progress_plots=False, verbose=False,
                                  jitter=a.jitter, parallel_message_passing=pmp, save_every_n_iters=5)
            m2, _d, _md, it2 = kpms.load_checkpoint(str(proj), name)
            if it2 >= target or restarts >= 10:
                break
            restarts += 1
            print(f"seed {seed}: NaNs; resuming from iteration {it2} with a new random key ({restarts})", flush=True)
            m2["seed"] = jax.random.PRNGKey(10_000 * (seed + 1) + restarts)
            m, it = m2, it2
        t_full = time.time() - t0
        kpms.reindex_syllables_in_checkpoint(str(proj), name)
        fits.append({"model": name, "seed": seed, "ar_time_s": t_ar, "full_time_s": t_full, "nan_restarts": restarts,
                     "full_iters_done": int(it2 - (target - a.full_iters)),
                     "time_per_ar_iter_s": t_ar / max(a.ar_iters, 1),
                     "time_per_full_iter_s": t_full / max(a.full_iters, 1)})
        print(f"seed {seed}: AR {t_ar:.1f}s ({t_ar / max(a.ar_iters, 1):.2f}s/it), full {t_full:.1f}s "
              f"({t_full / max(a.full_iters, 1):.2f}s/it)", flush=True)

    best = 0
    if a.seeds > 1:
        scores, se = kpms.expected_marginal_likelihoods(str(proj), [f["model"] for f in fits])
        best = int(np.argmax(scores))
        for f, s, e in zip(fits, scores, se, strict=True):
            f["eml"] = float(s)
            f["eml_se"] = float(e)
        print("EML:", [round(float(s), 3) for s in scores], "best", fits[best]["model"], flush=True)
    if a.seeds > 1:  # every fit's syllables too, for agreement between fits
        for f in fits:
            mk, _d2, md2, _it2 = kpms.load_checkpoint(str(proj), f["model"])
            rk = kpms.extract_results(mk, md2, str(proj), f["model"], save_results=True, overwrite=True)
            for n in names:
                z = np.asarray(rk[n]["syllable"]).astype(int)
                T = len(coords[n])
                if len(z) < T:
                    z = np.r_[-np.ones(T - len(z), int), z]
                pd.DataFrame({"frame": np.arange(T), "syllable": z}).to_csv(out / f"{n}__{f['model']}.csv", index=False)
    bname = fits[best]["model"]
    model, _d, metadata3, it = kpms.load_checkpoint(str(proj), bname)
    results = kpms.extract_results(model, metadata3, str(proj), bname, save_results=True, overwrite=True)

    allz, durs = [], []
    for n in names:
        z = np.asarray(results[n]["syllable"]).astype(int)
        T = len(coords[n])
        if len(z) < T:  # results exclude the first nlags frames; mark them unlabelled
            z = np.r_[-np.ones(T - len(z), int), z]
        pd.DataFrame({"frame": np.arange(T), "syllable": z}).to_csv(out / f"{n}.csv", index=False)
        allz.append(z)
        durs.append(run_lengths(z))
    zall = np.concatenate(allz)
    zall = zall[zall >= 0]
    freq = np.bincount(zall) / max(len(zall), 1)
    dur = np.concatenate(durs) / a.fps
    summary = {
        "tool": "keypoint-moseq", "version": version("keypoint-moseq"), "jax": jax.__version__,
        "jax_backend": jax.default_backend(), "recordings": names, "bodyparts": bp, "fps": a.fps,
        "latent_dim": latent, "pca_variance": float(cs[latent - 1]), "kappa": kappa, "ar_kappa": a.ar_kappa or kappa * 100, "kappa_scan": scan,
        "kappa_scan_time_s": t_scan, "target_duration_s": a.target_duration_s, "seeds": a.seeds,
        "ar_iters": a.ar_iters, "full_iters": a.full_iters, "best_model": bname, "fits": fits,
        "n_syllables_above_0.5pct": int((freq > 0.005).sum()), "n_syllables_used": int((freq > 0).sum()),
        "median_duration_s": float(np.median(dur)) if len(dur) else None,
        "fitting_time_s": float(sum(f["ar_time_s"] + f["full_time_s"] for f in fits) + t_scan),
    }
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("fits", "kappa_scan")}, indent=1))


if __name__ == "__main__":
    main()
