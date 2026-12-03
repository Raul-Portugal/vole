"""A small local web page to check and fix the hand labels of the social-video comparison.

    uv run python eval/tools/si_compare/label_editor.py FOLDER [--port 8765]

then open http://localhost:8765 . Every change is saved at once to ``eval/results/si_compare/labels.json`` (frame
pixels; the first run makes it from the typed ``labels.txt``). Pictures are cut from the videos once and kept in
``eval/out/si_compare/label_ui/``. Only the standard library and OpenCV; serves on localhost only.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from frames import OUT, POINTS, RES, crops, parse_labels, read_frame  # noqa: E402

LABELS = RES / "labels.json"
UI = OUT / "label_ui"


def initial_labels() -> dict:
    """labels.txt (crop pixels) -> {frames: [{video, frame, split, animals: [{point: [x, y] | None}]}]}."""
    sel = json.loads((RES / "frames.json").read_text())
    lab = parse_labels(RES / "labels.txt")
    frames: dict = {}
    order = list(sel["videos"])
    for c in crops(sel):
        for a in lab.get(c["id"], []):
            pts = {k: [v[0] + c["x0"], v[1] + c["y0"]] if v else None for k, v in a["points"].items()}
            frames.setdefault((c["video"], c["frame"], c["split"]), []).append(pts)
    out = [{"video": v, "frame": f, "split": s, "animals": an, "checked": False}
           for (v, f, s), an in sorted(frames.items(), key=lambda x: (order.index(x[0][0]), x[0][1]))]
    return {"points": POINTS, "pixels": "video frame", "left_right": "the animal's own", "frames": out}


def regions(doc: dict, sel: dict) -> list[dict]:
    """The picture shown for each frame: a square around both mice (tracker centres and labels), 300 px or more."""
    out = []
    for fr in doc["frames"]:
        v = sel["videos"][fr["video"]]
        c = v["centres"].get(str(fr["frame"]))
        xy = [p for a in fr["animals"] for p in a.values() if p] + (c or [])
        xy = np.array(xy, float)
        lo, hi = xy.min(0) - 110, xy.max(0) + 110
        side = int(max(hi - lo)) if len(xy) else 300
        side = max(side, 300)
        cx, cy = (lo + hi) / 2
        out.append({"x0": int(cx - side / 2), "y0": int(cy - side / 2), "side": side})
    return out


def cut_pictures(folder: Path, doc: dict, regs: list[dict]) -> None:
    UI.mkdir(parents=True, exist_ok=True)
    for i, (fr, r) in enumerate(zip(doc["frames"], regs, strict=False)):
        p = UI / f"{i:03d}.jpg"
        if p.exists():
            continue
        img = read_frame(folder / fr["video"], fr["frame"])
        pad = 600
        big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        crop = big[r["y0"] + pad:r["y0"] + pad + r["side"], r["x0"] + pad:r["x0"] + pad + r["side"]]
        cv2.imwrite(str(p), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])


PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Label editor</title>
<style>
:root{--n:#e53935;--l:#2e9e3e;--r:#c026d3;--t:#1e88e5}
*{box-sizing:border-box}body{margin:0;font:14px system-ui,sans-serif;color:#222;background:#f4f4f2;display:flex;height:100vh}
#side{width:250px;overflow:auto;border-right:1px solid #ddd;background:#fff}
#side h2{font-size:13px;margin:12px 12px 6px;color:#666;text-transform:uppercase;letter-spacing:.04em}
.it{padding:5px 12px;cursor:pointer;display:flex;justify-content:space-between;font-size:13px}
.it:hover{background:#f0f0f0}.it.on{background:#e3eefc}.it .ok{color:#2e9e3e;font-weight:600}
.it .te{color:#999;font-size:11px}
#main{flex:1;display:flex;flex-direction:column;min-width:0}
#bar{padding:10px 14px;background:#fff;border-bottom:1px solid #ddd;display:flex;flex-wrap:wrap;gap:14px;align-items:center}
.grp{display:flex;gap:4px;align-items:center}.grp span{color:#666;margin-right:2px}
button{font:inherit;padding:5px 10px;border:1px solid #ccc;background:#fff;border-radius:6px;cursor:pointer}
button.on{border-color:#222;background:#222;color:#fff}
button.pt.on{color:#fff}button.pt[data-p=nose].on{background:var(--n);border-color:var(--n)}
button.pt[data-p=left_ear].on{background:var(--l);border-color:var(--l)}
button.pt[data-p=right_ear].on{background:var(--r);border-color:var(--r)}
button.pt[data-p=tail_base].on{background:var(--t);border-color:var(--t)}
#wrap{flex:1;overflow:auto;position:relative;background:#555}
#stage{position:relative;transform-origin:0 0;margin:0}
#stage img{display:block;user-select:none;-webkit-user-drag:none}
svg{position:absolute;left:0;top:0;overflow:visible}
#help{padding:6px 14px;font-size:12px;color:#555;background:#fafafa;border-top:1px solid #ddd}
#status{margin-left:auto;font-size:12px;color:#2e9e3e}
input[type=range]{width:90px}
</style></head><body>
<div id="side"><h2>Frames</h2><div id="list"></div></div>
<div id="main">
<div id="bar">
 <div class="grp"><button id="prev">&larr; Prev</button><button id="next">Next &rarr;</button></div>
 <b id="title"></b>
 <div class="grp"><span>Mouse</span><button class="an" data-a="0">1 &#9679;</button><button class="an" data-a="1">2 &#9632;</button></div>
 <div class="grp"><span>Point</span>
  <button class="pt" data-p="nose">Nose (N)</button><button class="pt" data-p="left_ear">Left ear (L)</button>
  <button class="pt" data-p="right_ear">Right ear (R)</button><button class="pt" data-p="tail_base">Tail base (T)</button></div>
 <div class="grp"><button id="swap">Swap ears</button><button id="del">Remove point</button><button id="ok">Mark checked (Enter)</button></div>
 <div class="grp"><span>Zoom</span><input id="zoom" type="range" min="1" max="4" step="0.25" value="1">
  <span>Light</span><input id="light" type="range" min="0.6" max="2.4" step="0.1" value="1.3"></div>
 <span id="status"></span>
</div>
<div id="wrap"><div id="stage"><img id="img"><svg id="svg"></svg></div></div>
<div id="help">Drag a point to move it. Click empty picture: puts the chosen point of the chosen mouse there (moves it if it exists).
Right-click a point, or Delete, removes it (= not visible). Keys: 1/2 mouse, N/L/R/T point, arrows or PgUp/PgDn frames, Enter = checked and next.
Left/right = the mouse's own side. Mouse 1 circles, mouse 2 squares. Saved automatically.</div>
</div>
<script>
const COL={nose:'#e53935',left_ear:'#2e9e3e',right_ear:'#c026d3',tail_base:'#1e88e5'};
const SH={nose:'N',left_ear:'L',right_ear:'R',tail_base:'T'};
let D,R,cur=0,A=0,P='nose',sel=null,drag=null;
const $=s=>document.querySelector(s);
async function load(){const r=await fetch('/api/data');const j=await r.json();D=j.doc;R=j.regions;list();show(0);}
function list(){$('#list').innerHTML=D.frames.map((f,i)=>`<div class="it${i==cur?' on':''}" data-i="${i}">
 <span>V${f.video_n} · ${f.frame} <span class="te">${f.split=='test'?'held out':''}</span></span><span class="ok">${f.checked?'✓':''}</span></div>`).join('');
 document.querySelectorAll('.it').forEach(e=>e.onclick=()=>show(+e.dataset.i));
 const on=document.querySelector('.it.on'); if(on) on.scrollIntoView({block:'nearest'});}
function show(i){cur=Math.max(0,Math.min(D.frames.length-1,i));sel=null;const f=D.frames[cur];
 $('#img').src='/img/'+String(cur).padStart(3,'0')+'.jpg';
 $('#title').textContent=`Video ${f.video_n}, frame ${f.frame} (${(f.frame/30).toFixed(1)} s) — ${cur+1} of ${D.frames.length}${f.checked?' — checked':''}`;
 list();zoom();draw();}
function Z(){const w=$('#wrap'),r=R[cur];return Math.max(0.5,Math.min(w.clientWidth-4,w.clientHeight-4)/r.side)*(+$('#zoom').value);}
function zoom(){const z=Z(),r=R[cur];$('#img').style.width=(r.side*z)+'px';$('#img').style.filter=`brightness(${$('#light').value}) contrast(1.25)`;
 const s=$('#svg');s.setAttribute('width',r.side*z);s.setAttribute('height',r.side*z);draw();}
function toImg(p){const z=Z(),r=R[cur];return[(p[0]-r.x0)*z,(p[1]-r.y0)*z];}
function toFrame(e){const b=$('#img').getBoundingClientRect(),z=Z(),r=R[cur];
 return[+((e.clientX-b.left)/z+r.x0).toFixed(1),+((e.clientY-b.top)/z+r.y0).toFixed(1)];}
function draw(){const f=D.frames[cur];let h='';
 f.animals.forEach((a,ai)=>{for(const p of D.points){const v=a[p];if(!v)continue;const[x,y]=toImg(v);
  const isSel=sel&&sel[0]==ai&&sel[1]==p,w=isSel?3:2,rr=8;
  const shape=ai==0?`<circle cx="${x}" cy="${y}" r="${rr}" fill="none" stroke="#fff" stroke-width="${w+3}"/><circle cx="${x}" cy="${y}" r="${rr}" fill="none" stroke="${COL[p]}" stroke-width="${w}"/>`
   :`<rect x="${x-rr}" y="${y-rr}" width="${2*rr}" height="${2*rr}" fill="none" stroke="#fff" stroke-width="${w+3}"/><rect x="${x-rr}" y="${y-rr}" width="${2*rr}" height="${2*rr}" fill="none" stroke="${COL[p]}" stroke-width="${w}"/>`;
  h+=`<g class="pt" data-a="${ai}" data-p="${p}" style="cursor:move">${shape}<circle cx="${x}" cy="${y}" r="1.6" fill="${COL[p]}"/>
   <text x="${x+11}" y="${y-9}" font-size="13" font-weight="700" fill="#fff" stroke="#000" stroke-width="3" paint-order="stroke">${SH[p]}${ai+1}</text>
   <circle cx="${x}" cy="${y}" r="13" fill="transparent"/></g>`;}});
 $('#svg').innerHTML=h;
 document.querySelectorAll('button.an').forEach(b=>b.classList.toggle('on',+b.dataset.a==A));
 document.querySelectorAll('button.pt').forEach(b=>b.classList.toggle('on',b.dataset.p==P));}
let timer;function save(){clearTimeout(timer);$('#status').textContent='saving…';
 timer=setTimeout(async()=>{const r=await fetch('/api/save',{method:'POST',body:JSON.stringify(D)});
  $('#status').textContent=r.ok?'saved '+new Date().toLocaleTimeString():'NOT SAVED';},250);}
$('#svg').addEventListener('mousedown',e=>{const g=e.target.closest('g.pt');if(!g||e.button!=0)return;e.preventDefault();e.stopPropagation();
 A=+g.dataset.a;P=g.dataset.p;sel=[A,P];drag=sel;draw();});
$('#svg').addEventListener('contextmenu',e=>{const g=e.target.closest('g.pt');if(!g)return;e.preventDefault();
 D.frames[cur].animals[+g.dataset.a][g.dataset.p]=null;sel=null;draw();save();});
window.addEventListener('mousemove',e=>{if(!drag)return;D.frames[cur].animals[drag[0]][drag[1]]=toFrame(e);draw();});
window.addEventListener('mouseup',e=>{if(drag){drag=null;save();}});
$('#stage').addEventListener('click',e=>{if(e.target.closest('g.pt'))return;const f=D.frames[cur];
 while(f.animals.length<=A)f.animals.push(Object.fromEntries(D.points.map(p=>[p,null])));
 f.animals[A][P]=toFrame(e);sel=[A,P];draw();save();});
document.querySelectorAll('button.an').forEach(b=>b.onclick=()=>{A=+b.dataset.a;draw();});
document.querySelectorAll('button.pt').forEach(b=>b.onclick=()=>{P=b.dataset.p;draw();});
$('#prev').onclick=()=>show(cur-1);$('#next').onclick=()=>show(cur+1);
$('#swap').onclick=()=>{const a=D.frames[cur].animals[A];[a.left_ear,a.right_ear]=[a.right_ear,a.left_ear];draw();save();};
$('#del').onclick=()=>{if(!sel)return;D.frames[cur].animals[sel[0]][sel[1]]=null;sel=null;draw();save();};
$('#ok').onclick=()=>{D.frames[cur].checked=true;save();show(cur+1);};
$('#zoom').oninput=zoom;window.addEventListener('resize',zoom);$('#light').oninput=zoom;
window.addEventListener('keydown',e=>{if(e.target.tagName=='INPUT')return;const k=e.key.toLowerCase();
 if(k=='1'||k=='2'){A=+k-1;draw();}else if(k=='n')P='nose';else if(k=='l')P='left_ear';else if(k=='r')P='right_ear';else if(k=='t')P='tail_base';
 else if(k=='arrowright'||k=='pagedown'){show(cur+1);e.preventDefault();}else if(k=='arrowleft'||k=='pageup'){show(cur-1);e.preventDefault();}
 else if(k=='enter'){$('#ok').click();}else if((k=='delete'||k=='backspace')&&sel){$('#del').click();}
 if('nlrt'.includes(k))draw();});
load();
</script></body></html>"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    sel = json.loads((RES / "frames.json").read_text())
    if not LABELS.exists():
        LABELS.write_text(json.dumps(initial_labels(), indent=1))
    doc = json.loads(LABELS.read_text())
    order = list(sel["videos"])
    for f in doc["frames"]:
        f["video_n"] = order.index(f["video"]) + 1
    regs = regions(doc, sel)
    cut_pictures(a.folder, doc, regs)
    backup = OUT / "labels_autosaves"  # a copy each minute, outside git
    backup.mkdir(parents=True, exist_ok=True)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:  # noqa: ANN002
            pass

        def _send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/api/data":
                d = json.loads(LABELS.read_text())
                for f in d["frames"]:
                    f["video_n"] = order.index(f["video"]) + 1
                self._send(200, json.dumps({"doc": d, "regions": regs}).encode(), "application/json")
            elif self.path.startswith("/img/") and self.path[5:8].isdigit():
                p = UI / Path(self.path[5:]).name
                self._send(200, p.read_bytes(), "image/jpeg") if p.exists() else self._send(404, b"", "text/plain")
            else:
                self._send(404, b"", "text/plain")

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/api/save":
                return self._send(404, b"", "text/plain")
            d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            for f in d["frames"]:
                f.pop("video_n", None)
            stamp = time.strftime("%Y%m%d-%H%M")
            if not (backup / f"labels_{stamp}.json").exists():
                shutil.copy(LABELS, backup / f"labels_{stamp}.json")
            tmp = LABELS.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, indent=1))
            tmp.replace(LABELS)
            self._send(200, b"ok", "text/plain")

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"label editor on http://localhost:{a.port}  ({len(doc['frames'])} frames)", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
