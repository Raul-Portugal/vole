"""The comparison report: FOLDER/output/report.html, with pictures in FOLDER/output/report_assets/.

    uv run python eval/tools/si_compare/report.py FOLDER

Reads ``eval/results/si_compare/comparison.json`` (``analyse.py``), the tools' timing files and the words in
``eval/results/si_compare/report_text.json`` (summary, findings, caveats: written after reading the numbers).
Charts are drawn in the page from the embedded numbers (no outside scripts), each with a table view.
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).parent))
from analyse import APPROACHES, POINTS, RES, SC  # noqa: E402
from render import FOLDERS, load_all  # noqa: E402

COLOURS_LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
COLOURS_DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]
POINT_WORDS = {"nose": "Nose", "left_ear": "Left ear", "right_ear": "Right ear", "tail_base": "Tail base"}
NEEDS = {
    "vole_general": "Nothing: ships with Vole (11 points, non-commercial model card).",
    "vole_taught": "Labelled frames; trained in Vole (2,000 steps, from scratch, the application's default).",
    "dlc_superanimal": "Nothing: downloaded with DeepLabCut (27 points; academic, non-commercial).",
    "dlc_trained": "Labelled frames; a multi-animal project (DeepLabCut 3 defaults: bottom-up ResNet-50, ellipse tracker).",
    "sleap_trained": "Labelled frames; two networks (centroid + centred instance, SLEAP's top-down setup), SLEAP's tracker.",
}


def timings() -> dict:
    """Seconds per approach: training and processing per video (None where not measured)."""
    def rd(p: Path) -> dict:
        return json.loads(p.read_text()) if p.exists() else {}

    vole, sa, dlc, sl = rd(SC / "vole" / "timing.json"), rd(SC / "dlc_sa" / "timing.json"), \
        rd(SC / "dlc_ma" / "timing.json"), rd(SC / "sleap" / "timing.json")
    vids = [k for k in vole if k.endswith(".mp4")]
    out = {
        "vole_general": {"train_s": 0, "per_video_s": [vole[v].get("tracker_s", np.nan) + vole[v].get("general_s", np.nan)
                                                        for v in vids]},
        "vole_taught": {"train_s": vole.get("train_s"),
                        "per_video_s": [vole[v].get("tracker_s", np.nan) + vole[v].get("taught_s", np.nan) for v in vids]},
        "dlc_superanimal": {"train_s": 0, "per_video_s": [v for k, v in sa.items() if k.endswith(".mp4")]},
        "dlc_trained": {"train_s": dlc.get("train_s"), "per_video_s": [v for k, v in dlc.items() if k.endswith(".mp4")]},
        "sleap_trained": {"train_s": (sl.get("train_centroid_s") or 0) + (sl.get("train_instance_s") or 0) or None,
                          "per_video_s": [v for k, v in sl.items() if k.endswith(".mp4")]},
    }
    for v in out.values():
        pv = [x for x in v["per_video_s"] if x is not None and np.isfinite(x)]
        v["mean_video_s"] = float(np.mean(pv)) if pv else None
    return out


def stills(folder: Path, comp: dict, assets: Path, n_close: int = 3, n_apart: int = 2) -> list[dict]:
    """Held-out frames where the approaches disagree most, drawn side by side with the owner's labels."""
    from analyse import load
    from render import draw

    test = json.loads((SC / "data" / "test.json").read_text())
    sel = json.loads((RES / "frames.json").read_text())
    close = {Path(k).stem: v["close"] for k, v in sel["videos"].items()}
    keys = [k for k, _, _ in APPROACHES if k in comp["approaches"]]
    loaded = {k: {} for k in keys}
    scored = []
    for fr in test["frames"]:
        spread = []
        gt = [np.array([a[p] if a[p] else [np.nan, np.nan] for p in POINTS], float) for a in fr["animals"]]
        for k in keys:
            if fr["stem"] not in loaded[k]:
                loaded[k][fr["stem"]] = load(k, fr["stem"])
            d = loaded[k][fr["stem"]]
            if d is None:
                continue
            pred = d["pos"][fr["frame"]]
            for g in gt:
                e = [np.nanmin([np.nanmean(np.linalg.norm(g - q, axis=1)) if np.isfinite(q).any() else 1e3
                                for q in pred])]
                spread += e
        scored.append((float(np.nanmean(spread)) if spread else 0, fr, fr["frame"] in close.get(fr["stem"], [])))
    pick = [s for s in sorted(scored, key=lambda x: -x[0]) if s[2]][:n_close] + \
           [s for s in sorted(scored, key=lambda x: -x[0]) if not s[2]][:n_apart]
    from frames import read_frame

    out = []
    assets.mkdir(parents=True, exist_ok=True)
    for i, (_, fr, is_close) in enumerate(pick):
        img = read_frame(Path(fr["video"]), fr["frame"])
        xy = np.array([a[p] for a in fr["animals"] for p in POINTS if a[p]], float)
        lo, hi = xy.min(0) - 60, xy.max(0) + 60
        side = int(max(max(hi - lo), 200))
        c = (lo + hi) / 2
        x0, y0 = int(c[0] - side / 2), int(c[1] - side / 2)
        k = 300 / side
        tiles = []
        for key in ["labels", *keys]:
            pad = cv2.copyMakeBorder(img, 400, 400, 400, 400, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            crop = pad[y0 + 400:y0 + 400 + side, x0 + 400:x0 + 400 + side].copy()
            crop = cv2.resize(crop, (300, 300), interpolation=cv2.INTER_CUBIC)
            if key == "labels":
                for _j, a in enumerate(fr["animals"]):
                    for p in POINTS:
                        if a[p]:
                            q = (int((a[p][0] - x0) * k), int((a[p][1] - y0) * k))
                            cv2.drawMarker(crop, q, (40, 40, 40), cv2.MARKER_TILTED_CROSS, 11, 3, cv2.LINE_AA)
                            cv2.drawMarker(crop, q, (255, 255, 255), cv2.MARKER_TILTED_CROSS, 9, 1, cv2.LINE_AA)
            else:
                d = load_all(key, fr["stem"])
                if d is not None:
                    dd = dict(d)
                    dd["pos"] = (d["pos"][fr["frame"]:fr["frame"] + 1] - [x0, y0]) * k
                    dd["conf"] = d["conf"][fr["frame"]:fr["frame"] + 1]
                    draw(crop, dd, 0, 1.0, False)
            tiles.append(crop)
        sep = np.full((300, 6, 3), 255, np.uint8)
        row = np.hstack([x for t in tiles for x in (t, sep)][:-1])
        name = f"frame_{i + 1}.jpg"
        cv2.imwrite(str(assets / name), row, [cv2.IMWRITE_JPEG_QUALITY, 88])
        out.append({"file": f"report_assets/{name}", "video": fr["stem"], "frame": fr["frame"], "close": is_close,
                    "panels": ["Your labels", *[dict((a, f"{t}: {n}") for a, t, n in APPROACHES)[x] for x in keys]]})
    return out


def esc(s: object) -> str:
    return html.escape(str(s))


def fmt(v: object, nd: int = 1, pct: bool = False) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    return f"{100 * v:.{nd}f}%" if pct else f"{v:.{nd}f}"


def mins(s: float | None) -> str:
    if s is None or not np.isfinite(s):
        return "–"
    return f"{s / 60:.1f} min" if s >= 60 else f"{s:.0f} s"


def main() -> int:
    folder = Path(sys.argv[1])
    out_dir = folder / "output"
    comp = json.loads((RES / "comparison.json").read_text())
    words = json.loads((RES / "report_text.json").read_text()) if (RES / "report_text.json").exists() else {}
    tim = timings()
    keys = [k for k, _, _ in APPROACHES if k in comp["approaches"]]
    meta = {k: {"tool": t, "name": n, "colour": COLOURS_LIGHT[i], "dark": COLOURS_DARK[i]}
            for i, (k, t, n) in enumerate(APPROACHES)}
    st = stills(folder, comp, out_dir / "report_assets")
    px_mm = comp["px_per_mm"]

    # ---------- summary table
    def vid_mean(k: str, m: str) -> float | None:
        vs = [v[m] for v in comp["approaches"][k]["videos"].values() if v.get(m) is not None]
        return float(np.mean(vs)) if vs else None

    rows = []
    for k in keys:
        a = comp["approaches"][k]
        t = a["test"]
        untracked = k == "dlc_superanimal"
        rows.append(f"""<tr><th scope="row"><span class="key" style="--c:var(--s{keys.index(k) + 1})"></span>
<span class="tool">{esc(meta[k]['tool'])}</span><br><span class="sub">{esc(meta[k]['name'])}</span></th>
<td class="num">{fmt(t['all'].get('median_px'))} <span class="unit">px</span><br><span class="sub">{fmt((t['all'].get('median_px') or np.nan) / px_mm)} mm</span></td>
<td class="num">{fmt(t['all'].get('within_5px'), 0, True)}</td>
<td class="num">{fmt(t['close'].get('median_px'))} <span class="unit">px</span></td>
<td class="num">{t['mice_missed']} / {comp['test_mice']}</td>
<td class="num">{t['ears_swapped']} / {t['ear_pairs']}</td>
<td class="num">{fmt(vid_mean(k, 'both_found'), 1, True)}</td>
<td class="num">{fmt(vid_mean(k, 'on_one_mouse'), 1, True)}</td>
<td class="num">{'not tracked' if untracked else fmt(vid_mean(k, 'swaps_per_min'), 1)}</td>
<td class="num">{fmt(vid_mean(k, 'jitter_nose_px'), 2)} <span class="unit">px</span></td>
<td class="num">{mins(tim[k]['train_s']) if tim[k]['train_s'] else 'none'}</td>
<td class="num">{mins(tim[k]['mean_video_s'])}</td></tr>""")
    summary_table = "\n".join(rows)

    need_rows = "\n".join(
        f"<tr><th scope='row'><span class='key' style='--c:var(--s{i + 1})'></span>{esc(meta[k]['tool'])} — "
        f"{esc(meta[k]['name'])}</th><td>{esc(NEEDS[k])}</td><td>{esc(', '.join(comp['approaches'][k]['points_given'][:30]))}"
        f" <span class='sub'>({len(comp['approaches'][k]['points_given'])} points)</span></td></tr>"
        for i, k in enumerate(keys))

    agree = comp.get("agreement_nose_px", {})
    agree_rows = "".join(
        "<tr><th scope='row'>" + esc(meta[a]["tool"] + " — " + meta[a]["name"]) + "</th>" +
        "".join(f"<td class='num'>{'·' if a == b else fmt(agree[a].get(b), 1)}</td>" for b in keys) + "</tr>"
        for a in keys if a in agree)
    agree_head = "".join(f"<th scope='col'>{esc(meta[b]['tool'])}<br><span class='sub'>{esc(meta[b]['name'].split(',')[0].split('(')[0])}</span></th>" for b in keys)

    stills_html = "\n".join(
        f"""<figure class="still"><img src="{esc(s['file'])}" alt="Held-out frame {s['frame']} of {esc(s['video'])}, each approach's points">
<figcaption><b>{'Mice touching' if s['close'] else 'Mice apart'}</b> — {esc(s['video'][:15])}, frame {s['frame']} ({s['frame'] / 30:.1f} s).
Panels, left to right: {esc('; '.join(s['panels']))}.</figcaption></figure>""" for s in st)

    stems = sorted({fr for k in keys for fr in comp["approaches"][k]["videos"]})
    videos_html = "\n".join(
        f"""<figure class="vid"><video controls preload="metadata" src="videos/side_by_side/{esc(s)}__all_approaches.mp4"></video>
<figcaption><b>{esc(s[:15])}</b> — all approaches side by side. Full-size videos per approach:
{' · '.join(f'<a href="videos/{FOLDERS[k]}/{esc(s)}__{k}.mp4">{esc(meta[k]["tool"] + " " + meta[k]["name"].split(",")[0].split("(")[0].strip())}</a>' for k in keys)}</figcaption></figure>"""
        for s in stems)

    para = lambda key: "\n".join(f"<p>{p}</p>" for p in words.get(key, []))  # noqa: E731 - trusted text (written by us)
    items = lambda key: "\n".join(f"<li>{p}</li>" for p in words.get(key, []))  # noqa: E731

    data = {"keys": keys, "meta": meta, "points": POINTS, "pointWords": POINT_WORDS,
            "perPoint": {k: {p: comp["approaches"][k]["test"]["per_point"][p].get("median_px") for p in POINTS}
                         for k in keys},
            "apartClose": {k: {"apart": comp["approaches"][k]["test"]["apart"].get("median_px"),
                               "close": comp["approaches"][k]["test"]["close"].get("median_px")} for k in keys},
            "rows": {k: comp["approaches"][k]["test"]["rows"] for k in keys},
            "video": {k: {m: vid_mean(k, m) for m in ("both_found", "on_one_mouse", "swaps_per_min", "jumps_per_min")}
                      for k in keys},
            "untracked": ["dlc_superanimal"]}

    page = TEMPLATE
    for a, b in {
        "{{TITLE}}": "Two mice, five ways: Vole, DeepLabCut and SLEAP on your social-interaction videos",
        "{{SUMMARY}}": para("summary"), "{{FINDINGS}}": items("findings"), "{{CAVEATS}}": items("caveats"),
        "{{RECOMMEND}}": para("recommendation"),
        "{{SUMMARY_TABLE}}": summary_table, "{{NEEDS}}": need_rows, "{{AGREE_HEAD}}": agree_head,
        "{{AGREE_ROWS}}": agree_rows, "{{STILLS}}": stills_html, "{{VIDEOS}}": videos_html,
        "{{N_TRAIN}}": str(comp["train"]), "{{N_TEST}}": str(comp["test_frames"]), "{{N_TEST_MICE}}": str(comp["test_mice"]),
        "{{N_TEST_POINTS}}": str(comp["test_points"]), "{{N_CLOSE}}": str(comp["test_close_frames"]),
        "{{BODY_PX}}": f"{comp['body_length_px']:.0f}", "{{PX_MM}}": f"{px_mm:.2f}",
        "{{DATA}}": json.dumps(data).replace("</", "<\\/"),
        "{{CSS_LIGHT}}": "".join(f"--s{i + 1}:{c};" for i, c in enumerate(COLOURS_LIGHT)),
        "{{CSS_DARK}}": "".join(f"--s{i + 1}:{c};" for i, c in enumerate(COLOURS_DARK)),
        "{{METHODS}}": para("methods"),
    }.items():
        page = page.replace(a, b)
    (out_dir / "report.html").write_text(page, encoding="utf-8")
    print("written", out_dir / "report.html")
    return 0


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{TITLE}}</title>
<style>
.viz-root{color-scheme:light;--surface:#ffffff;--page:#f9f9f9;--ink:#191919;--ink2:#666666;--grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,.10);{{CSS_LIGHT}}}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface:#191919;--page:#0b0b0b;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);{{CSS_DARK}}}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
.viz-root{background:var(--page)}
main{max-width:1180px;margin:0 auto;padding:40px 28px 80px}
header h1{font-size:28px;line-height:1.25;margin:0 0 8px;font-weight:650;letter-spacing:-.01em}
header .meta{color:var(--ink2);font-size:13.5px}
h2{font-size:20px;margin:48px 0 6px;font-weight:650}
h3{font-size:15.5px;margin:26px 0 6px;font-weight:600}
p,li{max-width:78ch}
.lead{font-size:16.5px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:18px 20px;margin:16px 0}
.sub{color:var(--ink2);font-size:12.5px;font-weight:400}
.unit{color:var(--ink2);font-size:12px}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{padding:8px 10px;border-bottom:1px solid var(--grid);text-align:left;vertical-align:top}
thead th{font-size:12px;color:var(--ink2);font-weight:600;border-bottom:1px solid var(--axis);vertical-align:bottom}
td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.scroll{overflow-x:auto}
.key{display:inline-block;width:10px;height:10px;border-radius:2px;background:var(--c);margin-right:7px;vertical-align:baseline}
.tool{font-weight:600}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:12.5px;color:var(--ink2);margin:4px 0 10px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px}
.legend i.line{height:2px;width:14px;border-radius:1px}
.chart{position:relative}
.chart svg{display:block;width:100%;height:auto;overflow:visible}
.chart text{fill:var(--ink2);font-size:11.5px}
.chart .gl{stroke:var(--grid);stroke-width:1}
.chart .ax{stroke:var(--axis);stroke-width:1}
.chart .bar:hover,.chart .bar:focus{filter:brightness(1.12);outline:none}
.tip{position:absolute;pointer-events:none;background:var(--surface);border:1px solid var(--border);border-radius:8px;
 padding:8px 10px;font-size:12.5px;box-shadow:0 4px 18px rgba(0,0,0,.12);display:none;min-width:150px;z-index:5}
.tip b{font-size:14px;color:var(--ink)}.tip .r{display:flex;align-items:center;gap:7px;color:var(--ink2);white-space:nowrap}
.tip .r i{display:inline-block;width:12px;height:2px}
details{margin-top:8px;font-size:13px}summary{cursor:pointer;color:var(--ink2)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}@media (max-width:760px){.grid2{grid-template-columns:1fr}}
.grid3{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}
figure{margin:0}
figure.still{margin:18px 0}figure.still img{width:100%;border-radius:6px;border:1px solid var(--border)}
figure.vid{margin:18px 0}figure.vid video{width:100%;border-radius:6px;background:#000}
figcaption{font-size:13px;color:var(--ink2);margin-top:6px}
.callout{border-left:3px solid var(--s1);padding:2px 0 2px 14px}
footer{margin-top:56px;color:var(--ink2);font-size:12.5px}
a{color:var(--s1)}
</style></head>
<body class="viz-root"><main>
<header><h1>{{TITLE}}</h1>
<div class="meta">Three 5-minute videos of two black mice in an open field · {{N_TRAIN}} frames to train on, {{N_TEST}} held-out frames
({{N_TEST_MICE}} mice, {{N_TEST_POINTS}} points) to score, all validated by you · December 2026</div></header>

<section><h2>Outcome</h2><div class="lead">{{SUMMARY}}</div>
<div class="card scroll"><table>
<thead><tr><th>Approach</th><th class="num">Median point error<br>held-out frames</th><th class="num">Points within<br>5 px (4 mm)</th>
<th class="num">Median error<br>mice touching</th><th class="num">Mice missed<br>held-out</th><th class="num">Ears<br>left/right swapped</th>
<th class="num">Both mice found<br>whole videos</th><th class="num">Two tracks<br>on one mouse</th><th class="num">Identity swaps<br>per minute</th>
<th class="num">Nose jitter</th><th class="num">Training</th><th class="num">Time per<br>5-min video</th></tr></thead>
<tbody>{{SUMMARY_TABLE}}</tbody></table>
<p class="sub">Errors over nose, both ears and tail base on the held-out frames ({{BODY_PX}} px is a body length, nose to tail base; {{PX_MM}} px per mm, assuming a 50 cm floor). "Within 5 px" counts every labelled point, so a point an approach did not give counts as a miss. Whole-video measures are averages over the three videos, from the moment both mice are in. Identity swaps are a proxy (see Method). Times on an RTX 4060 laptop graphics card; Vole's include its tracker.</p></div>
<h3>Findings</h3><ul>{{FINDINGS}}</ul>
<h3>Recommendation</h3>{{RECOMMEND}}
</section>

<section><h2>Accuracy on your held-out frames</h2>
<p>Each approach's points against your validated labels on {{N_TEST}} frames none of the trained models saw ({{N_CLOSE}} with the mice touching or within about a body length). Lower is better.</p>
<div class="legend" id="lg1"></div>
<div class="grid2">
<div class="card"><h3>Median error by point</h3><div class="chart" id="c_point"></div><details><summary>Show as table</summary><div id="t_point"></div></details></div>
<div class="card"><h3>Median error: mice apart vs touching</h3><div class="chart" id="c_close"></div><details><summary>Show as table</summary><div id="t_close"></div></details></div>
</div>
<div class="card"><h3>Share of labelled points within a given distance</h3><p class="sub">Higher and further left is better; a point not given never counts as found.</p>
<div class="chart" id="c_cdf"></div><details><summary>Show as table</summary><div id="t_cdf"></div></details></div>
</section>

<section><h2>Whole videos: keeping two mice apart and named</h2>
<p>Over all 27,642 frames there is no person's truth, so these measures show behaviour, not accuracy: whether both mice are found, whether an approach puts both animals on one mouse, how often names cross from one frame to the next, and how often an animal jumps more than 3 cm between frames.</p>
<div class="legend" id="lg2"></div>
<div class="grid2">
<div class="card"><h3>Both mice found</h3><div class="chart" id="c_found"></div></div>
<div class="card"><h3>Two tracks on one mouse</h3><div class="chart" id="c_dup"></div></div>
<div class="card"><h3>Identity swaps per minute</h3><p class="sub">SuperAnimal gives no names over time, so it has no swaps to count (table: its raw count).</p><div class="chart" id="c_swap"></div></div>
<div class="card"><h3>Jumps over 3 cm in one frame, per minute</h3><div class="chart" id="c_jump"></div></div>
</div>
<details class="card"><summary>Show the whole-video numbers as a table</summary><div id="t_video"></div></details>
<div class="card scroll"><h3>How far apart the approaches put the nose</h3><p class="sub">Median distance in pixels between two approaches' noses (mice paired frame by frame, every 10th frame of the three videos).</p>
<table><thead><tr><th></th>{{AGREE_HEAD}}</tr></thead><tbody>{{AGREE_ROWS}}</tbody></table></div>
</section>

<section><h2>Frames where they disagree most</h2>
<p>Held-out frames chosen automatically where the approaches were furthest from your labels. Crosses: your labels. Colours: the approach's two animals (orange, blue); large marks are nose (white centre), ears and tail base; hollow marks are under 0.5 of the tool's own confidence.</p>
{{STILLS}}
</section>

<section><h2>Videos</h2>
<p>Every approach on every video, the five side by side. The full-size videos per approach are in <code>output/videos/</code>, one folder per approach.</p>
{{VIDEOS}}
</section>

<section><h2>What each approach needs</h2>
<div class="card scroll"><table><thead><tr><th>Approach</th><th>Needs</th><th>Points it gives</th></tr></thead><tbody>{{NEEDS}}</tbody></table></div>
</section>

<section><h2>Method</h2>{{METHODS}}
<h3>Limits of this comparison</h3><ul>{{CAVEATS}}</ul></section>
<footer>Made with Vole's comparison tools (<code>eval/tools/si_compare/</code>). Numbers in <code>eval/results/si_compare/comparison.json</code>.</footer>
</main>
<div class="tip" id="tip"></div>
<script>
const D={{DATA}};
const css=n=>getComputedStyle(document.body).getPropertyValue(n).trim();
const col=k=>`var(--s${D.keys.indexOf(k)+1})`;
const label=k=>D.meta[k].tool+' — '+D.meta[k].name;
const NS='http://www.w3.org/2000/svg';
const el=(t,a={},p)=>{const e=document.createElementNS(NS,t);for(const[k,v]of Object.entries(a))e.setAttribute(k,v);if(p)p.appendChild(e);return e;};
const tip=document.getElementById('tip');
function showTip(host,evt,value,name,colour){tip.replaceChildren();const b=document.createElement('b');b.textContent=value;tip.appendChild(b);
 const r=document.createElement('div');r.className='r';const i=document.createElement('i');i.style.background=colour;r.appendChild(i);
 const s=document.createElement('span');s.textContent=name;r.appendChild(s);tip.appendChild(r);place(evt);}
function place(evt){tip.style.display='block';const x=evt.pageX+14,y=evt.pageY+14;tip.style.left=Math.min(x,window.scrollX+innerWidth-tip.offsetWidth-10)+'px';tip.style.top=y+'px';}
function hideTip(){tip.style.display='none';}
function legend(id){const L=document.getElementById(id);for(const k of D.keys){const s=document.createElement('span');const i=document.createElement('i');i.style.background=col(k);s.appendChild(i);s.appendChild(document.createTextNode(label(k)));L.appendChild(s);}}
function scale(v,cap){const raw=v/4;const p=Math.pow(10,Math.floor(Math.log10(raw)));let st=10*p;for(const m of[1,2,2.5,5,10])if(m*p>=raw){st=m*p;break;}
 let mx=Math.ceil(v/st)*st;if(cap&&mx>cap){mx=cap;st=cap/4;}return{max:mx,step:st,n:Math.round(mx/st)};}
const tk=v=>+v.toFixed(2);
function grouped(id,groups,groupWords,val,unit,dec=1){
 const host=document.getElementById(id);const W=560,H=260,ml=50,mr=8,mt=10,mb=34;
 const svg=el('svg',{viewBox:`0 0 ${W} ${H}`,role:'img'},host);
 const vals=[];for(const g of groups)for(const k of D.keys){const v=val(k,g);if(v!=null)vals.push(v);}
 const sc=scale(Math.max(...vals,1)*1.05);const ymax=sc.max;const y=v=>mt+(H-mt-mb)*(1-v/ymax);
 for(let i=0;i<=sc.n;i++){const v=sc.step*i;el('line',{x1:ml,x2:W-mr,y1:y(v),y2:y(v),class:i?'gl':'ax'},svg);const t=el('text',{x:ml-6,y:y(v)+4,'text-anchor':'end'},svg);t.textContent=tk(v)+' '+unit;}
 const gw=(W-ml-mr)/groups.length,bw=Math.min(24,(gw-18)/D.keys.length-2);
 groups.forEach((g,gi)=>{const x0=ml+gi*gw+(gw-(bw+2)*D.keys.length)/2;
  D.keys.forEach((k,ki)=>{const v=val(k,g);if(v==null)return;const x=x0+ki*(bw+2),h=y(0)-y(v),r=Math.min(4,h);
   const p=el('path',{d:`M${x},${y(0)}V${y(v)+r}q0,-${r} ${r},-${r}h${bw-2*r}q${r},0 ${r},${r}V${y(0)}Z`,fill:col(k),class:'bar',tabindex:0},svg);
   const msg=`${v.toFixed(dec)} ${unit}`;const nm=label(k)+' · '+groupWords(g);
   p.addEventListener('pointermove',e=>showTip(host,e,msg,nm,col(k)));p.addEventListener('pointerleave',hideTip);
   p.addEventListener('focus',e=>{const b=p.getBoundingClientRect();showTip(host,{pageX:b.right+scrollX,pageY:b.top+scrollY},msg,nm,col(k));});p.addEventListener('blur',hideTip);});
  const t=el('text',{x:ml+gi*gw+gw/2,y:H-12,'text-anchor':'middle'},svg);t.textContent=groupWords(g);});
}
function table(id,cols,colWords,val,dec=1,suffix=''){const host=document.getElementById(id);const t=document.createElement('table');
 const h=t.createTHead().insertRow();const th=document.createElement('th');h.appendChild(th);
 for(const c of cols){const x=document.createElement('th');x.textContent=colWords(c);x.className='num';h.appendChild(x);}
 const b=t.createTBody();for(const k of D.keys){const r=b.insertRow();const c0=document.createElement('th');c0.textContent=label(k);r.appendChild(c0);
  for(const c of cols){const v=val(k,c);const td=r.insertCell();td.className='num';td.textContent=v==null?'–':(v.toFixed(dec)+suffix);}}
 host.appendChild(t);}
function bars(id,val,unit,dec=1,pct=false,noId=false){
 const host=document.getElementById(id);const W=420,H=200,ml=44,mr=8,mt=14,mb=14;
 const svg=el('svg',{viewBox:`0 0 ${W} ${H}`,role:'img'},host);
 const f=v=>pct?v*100:v;const skip=k=>noId&&D.untracked.includes(k);const vals=D.keys.filter(k=>!skip(k)).map(k=>val(k)).filter(v=>v!=null).map(f);
 const sc=scale(Math.max(...vals,pct?1:0.5)*1.15,pct?100:0);const ymax=sc.max;const y=v=>mt+(H-mt-mb)*(1-v/ymax);
 for(let i=0;i<=sc.n;i++){const v=sc.step*i;el('line',{x1:ml,x2:W-mr,y1:y(v),y2:y(v),class:i?'gl':'ax'},svg);const t=el('text',{x:ml-6,y:y(v)+4,'text-anchor':'end'},svg);t.textContent=tk(v)+(pct?'%':'');}
 const gw=(W-ml-mr)/D.keys.length,bw=24;
 D.keys.forEach((k,ki)=>{const raw=val(k);if(raw==null)return;const x=ml+ki*gw+(gw-bw)/2;
  if(skip(k)){const t=el('text',{x:x+bw/2,y:y(0)-6,'text-anchor':'middle'},svg);t.textContent='no names';return;}
  const v=f(raw),h=y(0)-y(v),r=Math.min(4,h);
  const p=el('path',{d:`M${x},${y(0)}V${y(v)+r}q0,-${r} ${r},-${r}h${bw-2*r}q${r},0 ${r},${r}V${y(0)}Z`,fill:col(k),class:'bar',tabindex:0},svg);
  const msg=v.toFixed(dec)+(pct?'%':' '+unit);p.addEventListener('pointermove',e=>showTip(host,e,msg,label(k),col(k)));p.addEventListener('pointerleave',hideTip);
  const t=el('text',{x:x+bw/2,y:y(v)-5,'text-anchor':'middle'},svg);t.textContent=v.toFixed(dec)+(pct?'%':'');});}
function cdf(id){const host=document.getElementById(id);const W=980,H=280,ml=46,mr=16,mt=10,mb=34,X=25;
 const svg=el('svg',{viewBox:`0 0 ${W} ${H}`,role:'img'},host);const x=v=>ml+(W-ml-mr)*v/X,y=v=>mt+(H-mt-mb)*(1-v);
 for(let i=0;i<=4;i++){el('line',{x1:ml,x2:W-mr,y1:y(i/4),y2:y(i/4),class:i?'gl':'ax'},svg);const t=el('text',{x:ml-6,y:y(i/4)+4,'text-anchor':'end'},svg);t.textContent=(i*25)+'%';}
 for(let v=0;v<=X;v+=5){const t=el('text',{x:x(v),y:H-14,'text-anchor':'middle'},svg);t.textContent=v+' px';}
 const curves={};for(const k of D.keys){const rows=D.rows[k];const n=rows.length;const e=rows.map(r=>r[1]).filter(v=>v!=null).sort((a,b)=>a-b);
  const pts=[];for(let v=0;v<=X;v+=0.25){let c=0;while(c<e.length&&e[c]<=v)c++;pts.push([v,c/n]);}curves[k]=pts;
  el('path',{d:'M'+pts.map(p=>x(p[0])+','+y(p[1])).join('L'),fill:'none',stroke:col(k),'stroke-width':2,'stroke-linejoin':'round','stroke-linecap':'round'},svg);}
 const cross=el('line',{y1:mt,y2:H-mb,class:'ax',style:'display:none'},svg);
 const hit=el('rect',{x:ml,y:mt,width:W-ml-mr,height:H-mt-mb,fill:'transparent'},svg);
 hit.addEventListener('pointermove',e=>{const b=svg.getBoundingClientRect();const v=Math.max(0,Math.min(X,(e.clientX-b.left)/b.width*W-ml)/((W-ml-mr))*X);
  const s=Math.round(v*4)/4;cross.setAttribute('x1',x(s));cross.setAttribute('x2',x(s));cross.style.display='';
  tip.replaceChildren();const h=document.createElement('b');h.textContent='within '+s.toFixed(2)+' px';tip.appendChild(h);
  for(const k of D.keys){const r=document.createElement('div');r.className='r';const i=document.createElement('i');i.style.background=col(k);r.appendChild(i);
   const sp=document.createElement('span');const p=curves[k][Math.round(s*4)];sp.textContent=(p[1]*100).toFixed(0)+'%  '+label(k);r.appendChild(sp);tip.appendChild(r);}place(e);});
 hit.addEventListener('pointerleave',()=>{cross.style.display='none';hideTip();});
 table('t_cdf',[2,5,10,15,20],c=>'≤ '+c+' px',(k,c)=>{const p=curves[k][c*4];return p[1]*100;},0,'%');}
legend('lg1');legend('lg2');
grouped('c_point',D.points,p=>D.pointWords[p],(k,p)=>D.perPoint[k][p],'px');
table('t_point',D.points,p=>D.pointWords[p],(k,p)=>D.perPoint[k][p],1,' px');
grouped('c_close',['apart','close'],g=>g=='apart'?'Mice apart':'Mice touching / close',(k,g)=>D.apartClose[k][g],'px');
table('t_close',['apart','close'],g=>g=='apart'?'Apart':'Touching',(k,g)=>D.apartClose[k][g],1,' px');
cdf('c_cdf');
bars('c_found',k=>D.video[k].both_found,'',1,true);
bars('c_dup',k=>D.video[k].on_one_mouse,'',1,true);
bars('c_swap',k=>D.video[k].swaps_per_min,'per min',1,false,true);
bars('c_jump',k=>D.video[k].jumps_per_min,'per min',1,false,true);
table('t_video',['both_found','on_one_mouse','swaps_per_min','jumps_per_min'],c=>({both_found:'Both found',on_one_mouse:'On one mouse',swaps_per_min:'Swaps / min',jumps_per_min:'Jumps / min'})[c],
 (k,c)=>{const v=D.video[k][c];return v==null?null:(c.endsWith('min')?v:v*100);},1);
</script></body></html>
"""

if __name__ == "__main__":
    raise SystemExit(main())
