"""The behaviour comparison report: eval/out/bh_compare/report.html (docs/BH-COMPARE.md, step C6).

    uv run python eval/tools/bh_compare/report.py [--out PATH]

Reads the scored files in ``eval/results/bh_compare/`` (``score.py TOOL``, ``score_rules.py``), the discovery scores in
``eval/results/parity/`` (``deepof_sturman.json``, ``kpms_sturman.json``, ``syllables_diazepam.json``), the published
numbers (``published.json``) and the words in ``eval/results/bh_compare/report_text.json`` (written after reading the
numbers; ``[[tool/key/key/...]]`` in them is replaced by that number of ``TOOL.json``, two decimals, so no number is
copied by hand; ``[[file:NAME/...]]`` reads ``eval/results/NAME.json``). Ethogram strips are computed here from the predictions and the people's majority. Charts are drawn in the
page from the embedded numbers (no outside scripts), each with a table view. A tool whose file is missing shows "–".
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from vole.behaviour.bouts import moment_kappa  # noqa: E402

PARITY = common.REPO / "eval" / "results" / "parity"
TIDIED = common.OUT / "tidied"  # score.py: every tool's flags after the same tidying
# Fixed colour slot per tool (validated palette, light and dark): the slot follows the tool in every chart.
TOOLS = {
    "vole": {"name": "Vole", "what": "classifier, from the shared points", "slot": 1},
    "jabs": {"name": "JABS", "what": "classifier, from the shared points", "slot": 2},
    "simba": {"name": "SimBA", "what": "classifier, its features for your own point layout", "slot": 3},
    "simba_bp8": {"name": "SimBA (8-point)", "what": "classifier, its built-in mouse layout's posture features", "slot": 4},
    "vole_chain": {"name": "Vole, whole chain", "what": "classifier, Vole's own tracker and pose model", "slot": 5},
    "deepof": {"name": "DeepOF", "what": "rules and unsupervised patterns", "slot": 6},
    "kpms": {"name": "keypoint-MoSeq", "what": "unsupervised syllables", "slot": 7},
}
LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef"]
CLASSIFIERS = ["vole", "jabs", "simba", "simba_bp8", "vole_chain"]
WORDS = {"Supported": "Rearing against the wall", "Unsupported": "Rearing free", "Grooming": "Grooming",
         "Head Dip": "Head dips", "Stretch": "Stretch-attend", "Rearing": "Rearing"}
TEST_WORDS = {"oft": "Open field", "epm": "Plus maze"}


def rd(p: Path) -> dict | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def esc(s: object) -> str:
    return html.escape(str(s))


def dec(x: float, digits: int = 2) -> str:
    """A stored figure (three decimals) shown with fewer: halves go up, 0.865 to 0.87, as the validation report writes them."""
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP))


def filled(words: dict) -> dict:
    """The words with every ``[[path]]`` replaced by its number; a path that leads nowhere stops the report."""
    files: dict = {}

    def number(m: re.Match) -> str:
        where, digits = (m.group(1).split("|") + ["2"])[:2]
        name, *keys = where.split("/") if not where.startswith("file:") else where[5:].split("::")[0:1] + where.split("::")[1].split("/")
        path = common.REPO / "eval" / "results" / f"{name}.json" if where.startswith("file:") else common.RESULTS / f"{name}.json"
        if path not in files:
            files[path] = json.loads(path.read_text(encoding="utf-8"))
        x = files[path]
        for k in keys:
            x = x[int(k)] if isinstance(x, list) else x[k]
        return dec(x, int(digits))

    return json.loads(re.sub(r"\[\[([^\]]+)\]\]", number, json.dumps(words)))


def arena_tables() -> str:
    """Vole with and without the arena (each video left out in turn), and, on the learning curve's 16-video split, the tools
    that were given the arena beside JABS without it. JABS takes the four corners of a square floor: open field only."""
    a, b, j, c = (rd(common.RESULTS / f"{n}.json") for n in ("vole", "vole_noarena", "jabs", "jabs_corners"))
    if not (a and b and j and c):
        return ""

    def table(heads: list[str], rows: list[list[str]]) -> str:
        head = "".join(f"<th class='num'>{h}</th>" for h in heads)
        body = "".join(f"<tr><th>{r[0]}</th>" + "".join(f"<td class='num'>{v}</td>" for v in r[1:]) + "</tr>" for r in rows)
        return (f"<div class='card scroll'><table><thead><tr><th>Kappa, same tidying</th>{head}</tr></thead>"
                f"<tbody>{body}</tbody></table></div>")

    def loo(d: dict, t: str, beh: str, who: str = "kappa_software") -> str:
        return dec(d[f"lovo_{t}_tidied"][beh][who]["mean"])

    def split(d: dict, beh: str) -> str:
        return dec(d["curve_oft_tidied"]["summary"][beh]["16"]["kappa"])

    one = [[f"{TEST_WORDS[t]}: {WORDS[beh].lower()}", loo(a, t, beh), loo(b, t, beh), loo(j, t, beh), loo(a, t, beh, "kappa_people")]
           for t in ("oft", "epm") for beh in common.TARGETS[t]]
    two = [[f"Open field: {WORDS[beh].lower()}", split(a, beh), split(c, beh), split(j, beh), loo(a, "oft", beh, "kappa_people")]
           for beh in common.TARGETS["oft"]]
    return ("<p class='sub'>Each video judged by a tool taught on all the others.</p>"
            + table(["Vole, with the arena", "Vole, without", "JABS, without", "People"], one)
            + "<p class='sub'>Open field, both given the arena: each video judged by a tool taught on 16 others, the same 16 for both.</p>"
            + table(["Vole, with the arena", "JABS, with the corners", "JABS, without", "People"], two))


def people_band(g: str) -> dict:
    """The three pairs of people's average agreement: lowest, highest, mean (``differences.py``). ``g``: test|behaviour."""
    return json.loads((common.RESULTS / "differences.json").read_text(encoding="utf-8"))["people_pairs"][g]


def differences_table() -> str:
    """Vole minus the other tool, the same tidying, with the 95% range over videos."""
    d = rd(common.RESULTS / "differences.json")
    if not d:
        return ""

    def cell(x: dict) -> str:
        num = lambda v: dec(v).replace("-0.00", "0.00").replace("-", "−")  # noqa: E731
        won = f", {x['first_better_in']} of {x['videos']} videos" if "videos" in x else ""
        text = f"{num(x['difference'])} ({num(x['low'])} to {num(x['high'])}{won})"
        return f"<td class='num'>{'<b>' + text + '</b>' if x['low'] > 0 or x['high'] < 0 else text}</td>"

    rows = ""
    for t in ("oft", "epm"):
        for b in common.TARGETS[t]:
            cells = "".join(cell(d["left_out"][p][f"{t}|{b}"]) for p in ("vole-jabs", "vole_noarena-jabs", "vole-simba_bp8"))
            rows += f"<tr><th>{TEST_WORDS[t]}: {WORDS[b].lower()}</th>{cells}</tr>"
    return ("<table><thead><tr><th>Difference in kappa (95% range, videos where Vole is better)</th><th class='num'>Vole − JABS</th>"
            "<th class='num'>Vole without the arena − JABS</th><th class='num'>Vole − SimBA (8-point)</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>")


def sturman(scored: dict, suffix: str = "") -> dict:
    """kappa (mean, min, max over people), bout F1, seconds ICC per tool, test and behaviour; people's band."""
    out: dict = {"people": {}, "tools": {}}
    for test in ("oft", "epm"):
        for b in common.TARGETS[test]:
            g = f"{test}|{b}"
            for k, res in scored.items():
                t = ((res or {}).get(f"lovo_{test}{suffix}") or {}).get(b)
                if not t:
                    continue
                out["people"].setdefault(g, people_band(g))
                out["tools"].setdefault(k, {})[g] = {
                    "kappa": t["kappa_software"], "bout_f1": t["bout_f1_software"]["mean"],
                    "bout_f1_people": t["bout_f1_people"]["mean"],
                    "icc": float(np.mean(t["seconds"]["software_icc"])), "icc_people": float(np.mean(t["seconds"]["people_icc"])),
                    "seconds": t["mean_seconds"]["software"],
                    "seconds_people": float(np.mean([v for p, v in t["mean_seconds"].items() if p != "software"])),
                    "videos": t.get("videos_predicted")}
    return out


def transfer(scored: dict) -> dict:
    out: dict = {"people": {}, "tools": {}}
    for a, b, beh in common.TRANSFER:
        g = f"{a}->{b}|{beh}"
        for k, res in scored.items():
            t = (((res or {}).get("transfer") or {}).get(f"{a}->{b}") or {}).get(beh)
            if t:
                out["people"].setdefault(g, people_band(f"{b}|{beh}"))
                out["tools"].setdefault(k, {})[g] = t["kappa_software"]["mean"]
    return out


def curves(scored: dict, suffix: str = "") -> dict:
    out = {}
    for k, res in scored.items():
        c = (res or {}).get(f"curve_oft{suffix}")
        if c:
            out[k] = {b: {n: v["kappa"] for n, v in c["summary"][b].items()} for b in c["summary"]}
    return out


def calms(scored: dict, published: dict) -> dict:
    rows = {}
    for k, res in scored.items():
        for way in ("calms21_tidied", "calms21"):
            c = (res or {}).get(way)
            if c:
                rows[f"{k}|{way}"] = ({b: c[b]["frame_f1"] for b in common.CALMS_BEHAVIOURS}
                                      | {"macro": c["macro_frame_f1"]})
    return {"tools": rows, "published": published["calms21_task1"]["methods"]}


def strips(tools: list[str], window_s: float = 120.0) -> list[dict]:
    """Per Sturman behaviour: the video where the classifiers' kappas spread most, and in it the window where
    they disagree most with the people's majority, every tool with the same tidying. Runs in seconds, for drawing."""
    out = []
    for test in ("oft", "epm"):
        man = json.loads((common.INPUTS / "manifest.json").read_text())["tests"][test]
        for b in common.TARGETS[test]:
            key = b.replace(" ", "_")
            best = None
            for vid in man:
                inp = dict(np.load(common.INPUTS / f"sturman_{test}_{vid}.npz"))
                lab, ok = inp[f"label_{key}"].astype(bool), inp["labelled"].astype(bool)
                preds, ks = {}, {}
                for k in tools:
                    p = TIDIED / k / f"lovo_{test}" / f"{vid}.npz"
                    if p.exists():
                        with np.load(p) as z:
                            preds[k] = z[key].astype(bool)
                        ks[k] = moment_kappa(lab, preds[k], ok)
                fin = [v for v in ks.values() if np.isfinite(v)]
                if len(fin) < 2 or lab[ok].sum() == 0:
                    continue
                spread = max(fin) - min(fin)
                if best is None or spread > best[0]:
                    best = (spread, vid, inp, lab, ok, preds, ks)
            if best is None:
                continue
            _, vid, inp, lab, ok, preds, ks = best
            t = inp["time_s"]
            dt = float(np.median(np.diff(t)))
            w = max(1, int(round(window_s / dt)))
            dis = np.mean([(p != lab) & ok for p in preds.values()], axis=0)
            cs = np.concatenate([[0], np.cumsum(dis)])
            s = int(np.argmax(cs[w:] - cs[:-w])) if len(dis) > w else 0
            sl = slice(s, s + w)
            t0 = float(t[sl][0])

            def runs(f: np.ndarray, tt: np.ndarray = t[sl], t0: float = t0, dt: float = dt) -> list[list[float]]:
                f = np.asarray(f, bool)
                d = np.diff(np.concatenate([[0], f.astype(int), [0]]))
                st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
                return [[round(float(tt[a] - t0), 2), round(float(tt[e - 1] - t0 + dt), 2)] for a, e in zip(st, en, strict=True)]

            out.append({"test": test, "behaviour": b, "video": vid, "start_s": round(t0, 1), "length_s": window_s,
                        "unscored": runs(~ok[sl]), "people": runs(lab[sl] & ok[sl]),
                        "tools": {k: runs(p[sl]) for k, p in preds.items()},
                        "kappa": {k: (round(float(v), 3) if np.isfinite(v) else None) for k, v in ks.items()}})
    return out


def discovery() -> dict:
    rows = {}
    for k, f in (("deepof", "deepof_sturman.json"), ("kpms", "kpms_sturman.json")):
        d = rd(PARITY / f)
        if d:
            nmi = list(d["nmi_by_fit"].values())
            ami = list(d.get("ami_by_fit", {}).values())
            rows[k] = {"nmi": [min(nmi), max(nmi)], "ami": [min(ami), max(ami)] if ami else None,
                       "patterns": list(d.get("patterns_by_fit", {}).values()),
                       "ari": (d.get("ari_between_fits") or {}).get("mean"), "fits": len(nmi)}
            if k == "kpms" and d.get("vole_discovery_recorded"):
                v = d["vole_discovery_recorded"]
                rows["vole"] = {"nmi": [v["nmi"], v["nmi"]], "ami": None, "patterns": None, "how": "window patterns",
                                "ari": v["stability"].get("agreement_between_runs_ari_mean"), "fits": v["stability"].get("runs")}
    s = rd(PARITY / "vole_syllables_sturman_k20.json")
    if s:
        nmi, ami = list(s["nmi_by_fit"].values()), list(s["ami_by_fit"].values())
        rows["vole_syllables"] = {"key": "vole", "how": "movement syllables, at most 20", "nmi": [min(nmi), max(nmi)], "ami": [min(ami), max(ami)],
                                  "patterns": list(s["patterns_by_fit"].values()), "ari": None, "fits": len(nmi)}
    dz = rd(PARITY / "syllables_diazepam.json") or {}
    drug = {}
    for k, name, label in (("vole", "syllables_diazepam_k20", "Vole, movement syllables, at most 20 (its default)"),
                           ("vole", "syllables_diazepam_k10", "Vole, movement syllables, at most 10"),
                           ("deepof", "deepof_diazepam", "DeepOF (10 patterns, its default)"),
                           ("kpms", "kpms_diazepam", "keypoint-MoSeq")):
        r = dz.get("results", {}).get(name)
        if not r:
            continue
        fits = list(r["fits"].values())
        drug[name] = {"key": k, "label": label, "fits": len(fits), "patterns": [f["syllables"] for f in fits],
                   "p_saline_3mg": [f["saline_vs_3mg"]["overall_p"] for f in fits],
                   "q_patterns": [f["saline_vs_3mg"]["syllables_q_below_0.05"] for f in fits],
                   "p_all_doses": [f["all_four_doses"]["overall_p"] for f in fits],
                   "false_alarms": [f["shuffled_saline_only"]["overall_p_below_0.05"] for f in fits],
                   "trials": fits[0]["shuffled_saline_only"]["trials"]}
    w = dz.get("vole_window_patterns_recorded")
    if w:
        drug["vole_window_patterns"] = {"key": "vole", "label": "Vole, window patterns", "fits": 1, "patterns": ["–"],
            "p_saline_3mg": [w["saline_vs_3mg_overall_p"]], "q_patterns": ["–"], "p_all_doses": [w["all_four_doses_overall_p"]],
            "false_alarms": [w["shuffled_saline_only"]["overall_p_below_0.05"]], "trials": w["shuffled_saline_only"]["trials"]}
    return {"sturman": rows, "diazepam": drug}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(common.OUT / "report.html"))
    a = ap.parse_args()
    scored = {k: rd(common.RESULTS / f"{k}.json") for k in CLASSIFIERS}
    scored = {k: v for k, v in scored.items() if v}
    keys = [k for k in CLASSIFIERS if k in scored]
    published = rd(common.RESULTS / "published.json")
    rules = rd(common.RESULTS / "rules.json") or {}
    words = filled(rd(common.RESULTS / "report_text.json") or {})
    groups = [f"{t}|{b}" for t in ("oft", "epm") for b in common.TARGETS[t]]
    data = {
        "keys": keys, "meta": TOOLS, "groups": groups,
        "groupWords": {g: f"{TEST_WORDS[g.split('|')[0]]}: {WORDS[g.split('|')[1]]}" for g in groups},
        "sturman": sturman(scored, "_tidied"), "sturmanRaw": sturman(scored), "transfer": transfer(scored), "curves": curves(scored, "_tidied"), "curvesRaw": curves(scored),
        "calms": calms(scored, published), "strips": strips(keys), "discovery": discovery(),
        "rules": {k: v for k, v in rules.items() if k != "mapping"},
    }
    para = lambda key: "\n".join(f"<p>{p}</p>" for p in words.get(key, []))  # noqa: E731 - trusted text, written by us
    items = lambda key: "\n".join(f"<li>{p}</li>" for p in words.get(key, []))  # noqa: E731
    needs = "".join(f"<tr><th class='tool'><span class='key' style='--c:var(--s{TOOLS[k]['slot']})'></span>{esc(TOOLS[k]['name'])}</th>"
                    + "".join(f"<td>{c}</td>" for c in cells) + "</tr>" for k, cells in words.get("needs", {}).items())
    page = TEMPLATE
    for k, v in {
        "{{TITLE}}": words.get("title", "Behaviour from points: Vole, JABS, SimBA, DeepOF and keypoint-MoSeq"),
        "{{SUMMARY}}": para("summary"), "{{FINDINGS}}": items("findings"), "{{CAVEATS}}": items("caveats"),
        "{{METHODS}}": para("methods"), "{{Q1}}": para("q1"), "{{CURVE}}": para("curve"), "{{TRANSFER}}": para("transfer"),
        "{{CALMS}}": para("calms"), "{{Q2}}": para("q2"), "{{Q3}}": para("q3"), "{{STRIPS}}": para("strips"),
        "{{NEEDS}}": needs, "{{ARENA}}": para("arena"), "{{ARENA_TABLE}}": arena_tables(), "{{DIFFERENCES}}": differences_table(), "{{SURE}}": para("sure"),
        "{{SETTINGS}}": "".join("<tr><th>" + r[0] + "</th>" + "".join(f"<td>{c}</td>" for c in r[1:]) + "</tr>" for r in words.get("settings", [])),
        "{{DATA}}": json.dumps(data, default=float).replace("</", "<\\/"),
        "{{CSS_LIGHT}}": "".join(f"--s{i + 1}:{c};" for i, c in enumerate(LIGHT)),
        "{{CSS_DARK}}": "".join(f"--s{i + 1}:{c};" for i, c in enumerate(DARK)),
    }.items():
        page = page.replace(k, v)
    Path(a.out).write_text(page, encoding="utf-8")
    print("wrote", a.out, "tools", keys)
    return 0


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{TITLE}}</title>
<style>
.viz-root{color-scheme:light;--surface:#ffffff;--page:#f9f9f9;--ink:#191919;--ink2:#666666;--grid:#e7e7e7;--axis:#c2c2c2;--band:rgba(0,0,0,.07);--border:rgba(11,11,11,.10);{{CSS_LIGHT}}}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface:#191919;--page:#0b0b0b;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--band:rgba(255,255,255,.09);--border:rgba(255,255,255,.10);{{CSS_DARK}}}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
.viz-root{background:var(--page)}
main{max-width:1180px;margin:0 auto;padding:40px 28px 80px}
header h1{font-size:28px;line-height:1.25;margin:0 0 8px;font-weight:650;letter-spacing:-.01em}
header .meta{color:var(--ink2);font-size:13.5px}
h2{font-size:20px;margin:48px 0 6px;font-weight:650}
h3{font-size:15.5px;margin:26px 0 6px;font-weight:600}
p,li{max-width:80ch}
.lead{font-size:16.5px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:18px 20px;margin:16px 0}
.sub{color:var(--ink2);font-size:12.5px;font-weight:400}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{padding:7px 10px;border-bottom:1px solid var(--grid);text-align:left;vertical-align:top}
thead th{font-size:12px;color:var(--ink2);font-weight:600;border-bottom:1px solid var(--axis);vertical-align:bottom}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
tr.ref th,tr.ref td{color:var(--ink2)}
.scroll{overflow-x:auto}
.key{display:inline-block;width:10px;height:10px;border-radius:2px;background:var(--c);margin-right:7px;vertical-align:baseline}
.tool{font-weight:600;white-space:nowrap}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:12.5px;color:var(--ink2);margin:4px 0 10px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px}
.legend i.band{background:var(--band);border-top:2px solid var(--ink2);height:10px;width:16px;border-radius:0}
.chart{position:relative}
.chart svg{display:block;width:100%;height:auto;overflow:visible}
.chart text{fill:var(--ink2);font-size:11.5px}
.chart .gl{stroke:var(--grid);stroke-width:1}
.chart .ax{stroke:var(--axis);stroke-width:1}
.chart .band{fill:var(--band)}
.chart .pm{stroke:var(--ink2);stroke-width:2}
.chart .bar:hover,.chart .bar:focus{filter:brightness(1.12);outline:none}
.tip{position:absolute;pointer-events:none;background:var(--surface);border:1px solid var(--border);border-radius:8px;
 padding:8px 10px;font-size:12.5px;box-shadow:0 4px 18px rgba(0,0,0,.12);display:none;min-width:150px;z-index:5}
.tip b{font-size:14px;color:var(--ink)}.tip .r{display:flex;align-items:center;gap:7px;color:var(--ink2);white-space:nowrap}
.tip .r i{display:inline-block;width:12px;height:3px}
details{margin-top:8px;font-size:13px}summary{cursor:pointer;color:var(--ink2)}
.grid3{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px}
.callout{border-left:3px solid var(--s1);padding:2px 0 2px 14px}
footer{margin-top:56px;color:var(--ink2);font-size:12.5px}
a{color:var(--s1)}
</style></head>
<body class="viz-root"><main>
<header><h1>{{TITLE}}</h1>
<div class="meta">Sturman et al. (2020): 20 open-field and 5 plus-maze videos, three people's scoring · CalMS21: 89 videos of two mice, one person's scoring · diazepam: 32 mice at four doses · December 2026</div></header>

<section><h2>Outcome</h2><div class="lead">{{SUMMARY}}</div>
<h3>Findings</h3><ul>{{FINDINGS}}</ul></section>

<section><h2>1. Classifiers taught with a person's labels</h2>{{Q1}}
<div class="legend" id="lg1"></div>
<div class="card"><h3>Every tool with the same tidying: agreement with the people, video left out (Cohen's kappa)</h3>
<p class="sub">Kappa is agreement moment by moment beyond what chance would give: 1 is perfect, 0 is chance. Grey band: how well the three people agree with each other, from the least to the most alike pair, averaged over the videos; line in it: their average. In both charts only Vole knows where the arena is.</p>
<div class="chart" id="c_kappa"></div>
<h3>Each tool as it comes</h3><p class="sub">The answers each tool's own route gives. Vole's include a tidying it chooses by itself from the training videos; JABS's and SimBA's do not.</p>
<div class="chart" id="c_kappa_raw"></div><details><summary>Show as table, with bout agreement and seconds</summary><div class="scroll" id="t_kappa"></div></details></div>
<h3>How sure the differences are</h3>{{SURE}}
<div class="card scroll">{{DIFFERENCES}}</div>
<h3>How much knowing the arena helps</h3>{{ARENA}}
{{ARENA_TABLE}}
<h3>How many videos must be labelled</h3>{{CURVE}}
<p class="sub">Solid: the same tidying for every tool. Dashed: as the tool comes. SimBA is shown with your own point layout only; its better 8-point layout was not run with fewer videos.</p><div class="grid3" id="c_curve"></div><details class="card"><summary>Show the learning curves as a table</summary><div class="scroll" id="t_curve"></div></details>
<h3>Taught on one apparatus, used on the other</h3>{{TRANSFER}}
<div class="card"><div class="chart" id="c_transfer"></div><details><summary>Show as table</summary><div class="scroll" id="t_transfer"></div></details></div>
<h3>Two mice together: CalMS21</h3>{{CALMS}}
<div class="card scroll" id="t_calms"></div>
</section>

<section><h2>Where they disagree: one stretch of video per behaviour</h2>{{STRIPS}}
<div id="strips"></div></section>

<section><h2>2. Ready-made rules, no labels</h2>{{Q2}}
<div class="card scroll" id="t_rules"></div></section>

<section><h2>3. Patterns found without labels</h2>{{Q3}}
<div class="card scroll" id="t_disc"></div>
<div class="card scroll" id="t_drug"></div></section>

<section><h2>4. What each tool needs</h2>
<div class="card scroll"><table><thead><tr><th>Tool</th><th>Install</th><th>What it needs from you</th><th>Time on these data</th><th>Licence</th></tr></thead><tbody>{{NEEDS}}</tbody></table></div></section>

<section><h2>Method</h2>{{METHODS}}
<h3>How each classifier was set up</h3>
<div class="card scroll"><table><thead><tr><th></th><th>Vole</th><th>JABS</th><th>SimBA</th></tr></thead><tbody>{{SETTINGS}}</tbody></table></div>
<h3>Limits of this comparison</h3><ul>{{CAVEATS}}</ul></section>
<footer>Made with Vole's comparison tools (<code>eval/tools/bh_compare/</code>). Numbers in <code>eval/results/bh_compare/</code> and <code>eval/results/parity/</code>.</footer>
</main>
<div class="tip" id="tip"></div>
<script>
const D={{DATA}};
const TEST={oft:'Open field',epm:'Plus maze'};
const col=k=>`var(--s${D.meta[k].slot})`;
const name=k=>D.meta[k].name;
const NS='http://www.w3.org/2000/svg';
const el=(t,a={},p)=>{const e=document.createElementNS(NS,t);for(const[k,v]of Object.entries(a))e.setAttribute(k,v);if(p)p.appendChild(e);return e;};
const tip=document.getElementById('tip');
function showTip(evt,value,lines){tip.replaceChildren();const b=document.createElement('b');b.textContent=value;tip.appendChild(b);
 for(const[txt,colour]of lines){const r=document.createElement('div');r.className='r';if(colour){const i=document.createElement('i');i.style.background=colour;r.appendChild(i);}
  const s=document.createElement('span');s.textContent=txt;r.appendChild(s);tip.appendChild(r);}place(evt);}
function place(evt){tip.style.display='block';const x=evt.pageX+14,y=evt.pageY+14;tip.style.left=Math.min(x,window.scrollX+innerWidth-tip.offsetWidth-10)+'px';tip.style.top=y+'px';}
function hideTip(){tip.style.display='none';}
function hover(node,fn){node.addEventListener('pointermove',e=>fn(e));node.addEventListener('pointerleave',hideTip);
 node.addEventListener('focus',()=>{const b=node.getBoundingClientRect();fn({pageX:b.right+scrollX,pageY:b.top+scrollY});});node.addEventListener('blur',hideTip);}
function legend(id,keys,band){const L=document.getElementById(id);for(const k of keys){const s=document.createElement('span');const i=document.createElement('i');i.style.background=col(k);s.appendChild(i);
 s.appendChild(document.createTextNode(name(k)));L.appendChild(s);}
 if(band){const s=document.createElement('span');const i=document.createElement('i');i.className='band';s.appendChild(i);s.appendChild(document.createTextNode('People with each other'));L.appendChild(s);}}
const f2=v=>v==null||!isFinite(v)?'–':(Math.round(v*100+1e-6)/100).toFixed(2);
function mkTable(host,head,rows){const t=document.createElement('table');const h=t.createTHead().insertRow();
 head.forEach((c,i)=>{const x=document.createElement('th');x.textContent=c;if(i)x.className='num';h.appendChild(x);});
 const b=t.createTBody();for(const r of rows){const tr=b.insertRow();if(r.ref)tr.className='ref';r.cells.forEach((c,i)=>{const td=i?tr.insertCell():document.createElement('th');if(!i)tr.appendChild(td);
  if(i)td.className='num';if(!i&&r.key){const s=document.createElement('span');s.className='key';s.style.setProperty('--c',col(r.key));td.appendChild(s);}td.appendChild(document.createTextNode(c));});}
 (typeof host==='string'?document.getElementById(host):host).appendChild(t);}
// grouped bars with an optional band per group (people's min..max, line at mean)
function grouped(id,groups,words,keys,val,band,ymax=1,ymin=0){
 const host=document.getElementById(id);const W=1100,H=300,ml=40,mr=8,mt=10,mb=46;
 const svg=el('svg',{viewBox:`0 0 ${W} ${H}`,role:'img'},host);const y=v=>mt+(H-mt-mb)*(1-(Math.max(ymin,v)-ymin)/(ymax-ymin));
 for(let v=ymin;v<=ymax+1e-9;v+=0.25){el('line',{x1:ml,x2:W-mr,y1:y(v),y2:y(v),class:Math.abs(v)<1e-9?'ax':'gl'},svg);const t=el('text',{x:ml-6,y:y(v)+4,'text-anchor':'end'},svg);t.textContent=v.toFixed(2);}
 const gw=(W-ml-mr)/groups.length,bw=Math.min(22,(gw-22)/keys.length-2);
 groups.forEach((g,gi)=>{const x0=ml+gi*gw+(gw-(bw+2)*keys.length)/2,x1=x0+(bw+2)*keys.length;
  const bd=band&&band(g);if(bd){el('rect',{x:x0-6,width:x1-x0+10,y:y(bd.max),height:Math.max(1,y(bd.min)-y(bd.max)),class:'band'},svg);
   el('line',{x1:x0-6,x2:x1+4,y1:y(bd.mean),y2:y(bd.mean),class:'pm'},svg);}
  keys.forEach((k,ki)=>{const v=val(k,g);if(v==null)return;const x=x0+ki*(bw+2),h=Math.max(0,y(0)-y(v)),r=Math.min(4,h);
   const p=el('path',{d:`M${x},${y(0)}V${y(0)-h+r}q0,-${r} ${r},-${r}h${bw-2*r}q${r},0 ${r},${r}V${y(0)}Z`,fill:col(k),class:'bar',tabindex:0},svg);
   hover(p,e=>showTip(e,f2(v),[[name(k),col(k)],[words[g],null]].concat(bd?[[`people ${f2(bd.mean)} (${f2(bd.min)}–${f2(bd.max)})`,null]]:[])));});
  const parts=words[g].split(': ');parts.forEach((s,i)=>{const t=el('text',{x:ml+gi*gw+gw/2,y:H-28+i*14,'text-anchor':'middle'},svg);t.textContent=s;});});}
// Q1
legend('lg1',D.keys,true);
const S=D.sturman,SR=D.sturmanRaw;
grouped('c_kappa_raw',D.groups,D.groupWords,D.keys,(k,g)=>(SR.tools[k]||{})[g]?SR.tools[k][g].kappa.mean:null,g=>SR.people[g]);
grouped('c_kappa',D.groups,D.groupWords,D.keys,(k,g)=>(S.tools[k]||{})[g]?S.tools[k][g].kappa.mean:null,g=>S.people[g]);
mkTable('t_kappa',['','Kappa','People','Bout F1','People','Seconds per video agree (ICC)','People','Seconds / video','People'],
 D.groups.flatMap(g=>D.keys.flatMap(k=>[[S,'same tidying'],[SR,'as it comes']].filter(([s])=>(s.tools[k]||{})[g]).map(([s,how])=>{const t=s.tools[k][g];
  return{key:k,cells:[D.groupWords[g]+' · '+name(k)+', '+how,f2(t.kappa.mean),f2(S.people[g].mean),f2(t.bout_f1),f2(t.bout_f1_people),f2(t.icc),f2(t.icc_people),t.seconds.toFixed(1),t.seconds_people.toFixed(1)]};}))));
// learning curves: small multiples, one per open-field behaviour
(function(){const host=document.getElementById('c_curve');const ks=Object.keys(D.curves);if(!ks.length){host.textContent='Not run yet.';return;}
 const ns=[1,2,4,8,16];const rows=[];
 for(const b of ['Supported','Unsupported','Grooming']){const card=document.createElement('div');card.className='card';const h=document.createElement('h3');h.textContent=D.groupWords['oft|'+b].split(': ')[1];card.appendChild(h);
  const lg=document.createElement('div');lg.className='legend';card.appendChild(lg);ks.forEach(k=>{const s=document.createElement('span');const i=document.createElement('i');i.style.background=col(k);s.appendChild(i);s.appendChild(document.createTextNode(name(k)));lg.appendChild(s);});
  const c=document.createElement('div');c.className='chart';card.appendChild(c);host.appendChild(card);
  const W=360,H=220,ml=36,mr=10,mt=8,mb=30;const svg=el('svg',{viewBox:`0 0 ${W} ${H}`,role:'img'},c);
  const x=n=>ml+(W-ml-mr)*Math.log2(n)/4,y=v=>mt+(H-mt-mb)*(1-Math.max(0,v));
  for(let v=0;v<=1;v+=0.25){el('line',{x1:ml,x2:W-mr,y1:y(v),y2:y(v),class:v?'gl':'ax'},svg);const t=el('text',{x:ml-5,y:y(v)+4,'text-anchor':'end'},svg);t.textContent=v.toFixed(2);}
  for(const n of ns){const t=el('text',{x:x(n),y:H-12,'text-anchor':'middle'},svg);t.textContent=n;}
  const pb=S.people['oft|'+b];if(pb){el('rect',{x:ml,width:W-ml-mr,y:y(pb.max),height:y(pb.min)-y(pb.max),class:'band'},svg);el('line',{x1:ml,x2:W-mr,y1:y(pb.mean),y2:y(pb.mean),class:'pm'},svg);}
  for(const k of ks){const c3=(D.curvesRaw[k]||{})[b]||{};const raw=ns.filter(n=>c3[n]!=null).map(n=>[x(n),y(c3[n])]);
   if(raw.length)el('path',{d:'M'+raw.map(p=>p.join(',')).join('L'),fill:'none',stroke:col(k),'stroke-width':1.5,'stroke-dasharray':'4 4'},svg);
   rows.push({key:k,cells:[name(k)+' · '+h.textContent+', as it comes'].concat(ns.map(n=>f2(c3[n])))});
   const c2=D.curves[k][b]||{};const pts=ns.filter(n=>c2[n]!=null).map(n=>[x(n),y(c2[n])]);
   if(pts.length)el('path',{d:'M'+pts.map(p=>p.join(',')).join('L'),fill:'none',stroke:col(k),'stroke-width':2,'stroke-linejoin':'round'},svg);
   for(const p of pts)el('circle',{cx:p[0],cy:p[1],r:4,fill:col(k),stroke:'var(--surface)','stroke-width':2},svg);
   rows.push({key:k,cells:[name(k)+' · '+h.textContent].concat(ns.map(n=>f2(c2[n])))});}
  const cross=el('line',{y1:mt,y2:H-mb,class:'ax',style:'display:none'},svg);const hit=el('rect',{x:ml,y:mt,width:W-ml-mr,height:H-mt-mb,fill:'transparent'},svg);
  hit.addEventListener('pointermove',e=>{const bb=svg.getBoundingClientRect();const px=(e.clientX-bb.left)/bb.width*W;const n=ns.reduce((a,c)=>Math.abs(x(c)-px)<Math.abs(x(a)-px)?c:a);
   cross.setAttribute('x1',x(n));cross.setAttribute('x2',x(n));cross.style.display='';
   showTip(e,`${n} video${n>1?'s':''} labelled`,ks.map(k=>[`${f2((D.curves[k][b]||{})[n])}  ${name(k)}`,col(k)]).concat(pb?[[`people ${f2(pb.mean)}`,null]]:[]));});
  hit.addEventListener('pointerleave',()=>{cross.style.display='none';hideTip();});}
 mkTable('t_curve',['','1','2','4','8','16'],rows);})();
// transfer
(function(){const T=D.transfer;const gs=Object.keys(T.people);if(!gs.length){document.getElementById('c_transfer').textContent='Not run yet.';return;}
 const w={};for(const g of gs){const[d,b]=g.split('|');const[a,c]=d.split('->');w[g]=`${TEST[a]} → ${TEST[c]}: ${b}`;}
 const ks=D.keys.filter(k=>T.tools[k]);grouped('c_transfer',gs,w,ks,(k,g)=>(T.tools[k]||{})[g]??null,g=>T.people[g]);
 mkTable('t_transfer',['','Kappa','People'],gs.flatMap(g=>ks.filter(k=>T.tools[k][g]!=null).map(k=>({key:k,cells:[w[g]+' · '+name(k),f2(T.tools[k][g]),f2(T.people[g].mean)]}))));})();
// CalMS21
(function(){const C=D.calms;const rows=Object.entries(C.tools).map(([kw,r])=>({key:kw.split('|')[0],cells:[name(kw.split('|')[0])+(kw.endsWith('_tidied')?', same tidying':', as it comes'),f2(r.attack),f2(r.investigation),f2(r.mount),f2(r.macro)]}));
 for(const[m,r]of Object.entries(C.published))rows.push({ref:true,cells:[m+' (published)',f2(r.attack),f2(r.investigation),f2(r.mount),f2(r.macro)]});
 mkTable('t_calms',['Frame F1 on the test set','Attack','Investigation','Mount','Average'],rows);})();
// strips
(function(){const host=document.getElementById('strips');
 for(const s of D.strips){const card=document.createElement('div');card.className='card';const h=document.createElement('h3');
  h.textContent=`${TEST[s.test]}: ${D.groupWords[s.test+'|'+s.behaviour].split(': ')[1]} · ${s.video}, from ${Math.floor(s.start_s/60)}:${String(Math.round(s.start_s%60)).padStart(2,'0')}`;card.appendChild(h);
  const c=document.createElement('div');c.className='chart';card.appendChild(c);host.appendChild(card);
  const ks=Object.keys(s.tools);const rows=[['People (2 of 3)',s.people,'var(--ink)',null]].concat(ks.map(k=>[name(k),s.tools[k],col(k),s.kappa[k]]));
  const W=900,rh=20,ml=190,mr=10,mt=4,H=mt+rows.length*(rh+6)+22;const svg=el('svg',{viewBox:`0 0 ${W} ${H}`,role:'img'},c);const x=t=>ml+(W-ml-mr)*t/s.length_s;
  for(const u of s.unscored)el('rect',{x:x(u[0]),width:Math.max(1,x(u[1])-x(u[0])),y:mt,height:rows.length*(rh+6),class:'band'},svg);
  rows.forEach(([nm,runs,colour,kap],i)=>{const yy=mt+i*(rh+6);const t=el('text',{x:ml-8,y:yy+rh-6,'text-anchor':'end',style:'font-size:13px'},svg);t.textContent=nm+(kap!=null?`  κ ${f2(kap)}`:'');
   el('line',{x1:ml,x2:W-mr,y1:yy+rh/2,y2:yy+rh/2,class:'gl'},svg);
   for(const r of runs){const rc=el('rect',{x:x(r[0]),width:Math.max(1.5,x(r[1])-x(r[0])),y:yy,height:rh,rx:2,fill:colour,class:'bar',tabindex:0},svg);
    hover(rc,e=>showTip(e,`${(r[1]-r[0]).toFixed(1)} s`,[[nm,colour],[`${(s.start_s+r[0]).toFixed(1)}–${(s.start_s+r[1]).toFixed(1)} s in the video`,null]]));}});
  for(let t=0;t<=s.length_s;t+=20){const tt=el('text',{x:x(t),y:H-6,'text-anchor':'middle',style:'font-size:12px'},svg);tt.textContent=t+' s';}
  const p=document.createElement('p');p.className='sub';p.textContent='Kappa beside each name is for the whole video; every tool with the same tidying. Shaded: not scored by the people. Rows are 0.04 s frames.';card.appendChild(p);}})();
// rules
(function(){const R=D.rules;const rows=[];const map={oft_Supported:'Open field: rearing against the wall',oft_Grooming:'Open field: grooming','epm_Head Dip':'Plus maze: head dips',epm_Stretch:'Plus maze: stretch-attend',epm_Grooming:'Plus maze: grooming'};
 for(const[k,res]of Object.entries(R)){const key=k==='vole_points'?'vole':k;for(const[g,v]of Object.entries(res)){
  if(g.startsWith('calms21'))rows.push({key,cells:['CalMS21: investigation'+(g.includes('likelihood')?' (likelihoods set to 1)':'')+' · '+name(key)+(k==='vole_points'?' (points)':''),'F1 '+f2(v.investigation.frame_f1),'–']});
  else rows.push({key,cells:[(map[g]||g)+' · '+name(key)+(k==='vole_points'?' (points)':''),'κ '+f2(v.kappa_software.mean),'κ '+f2(v.kappa_people.mean)]});}}
 mkTable('t_rules',['','Rule','People'],rows);})();
// discovery
(function(){const Q=D.discovery;const rng=a=>a==null?'–':(a[0]===a[1]?f2(a[0]):f2(a[0])+'–'+f2(a[1]));
 mkTable('t_disc',['Sturman open field, 20 videos','Patterns','Overlap with the people\'s labels, 0 to 1 (NMI)','The same, chance taken out (AMI)','Two fits agree with each other, 0 to 1 (ARI)'],
  Object.entries(Q.sturman).map(([k,r])=>({key:r.key||k,cells:[name(r.key||k)+(r.how?', '+r.how:'')+` (${r.fits} fit${r.fits>1?'s':''})`,r.patterns?[...new Set(r.patterns)].join(', '):'–',rng(r.nmi),rng(r.ami),f2(r.ari)]})));
 mkTable('t_drug',['Diazepam, 10 min per mouse','Patterns','Saline vs 3 mg/kg (p)','Patterns that differ (q < 0.05)','All four doses (p)','False alarms, saline split in two'],
  Object.values(Q.diazepam).map(r=>({key:r.key,cells:[r.label+` (${r.fits} fit${r.fits>1?'s':''})`,r.patterns.join(', '),r.p_saline_3mg.map(f=>f.toFixed(3)).join(', '),r.q_patterns.join(', '),r.p_all_doses.map(f=>f.toFixed(3)).join(', '),r.false_alarms.map(f=>f+' of '+r.trials).join(', ')]})));})();
</script></body></html>
"""

if __name__ == "__main__":
    raise SystemExit(main())
