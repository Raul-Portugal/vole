"""Review pages for the hand labels: each labelled frame cut to the mice, enlarged, the labels drawn on,
two frames per page. Writes FOLDER/output/labels_review/*.jpg and an index.html that shows them all.

    uv run python eval/tools/si_compare/review_labels.py FOLDER
"""
import html
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from frames import RES, crops, parse_labels, read_frame  # noqa: E402

COL = {"nose": (40, 40, 255), "left_ear": (60, 200, 60), "right_ear": (255, 60, 255), "tail_base": (255, 160, 0)}
TAG = {"nose": "nose", "left_ear": "L ear", "right_ear": "R ear", "tail_base": "tail"}


def main() -> int:
    folder = Path(sys.argv[1])
    out = folder / "output" / "labels_review"
    out.mkdir(parents=True, exist_ok=True)
    sel = json.loads((RES / "frames.json").read_text())
    lab = parse_labels(RES / "labels.txt")
    frames: dict = {}
    for c in crops(sel):
        for a in lab[c["id"]]:
            pts = {k: (v[0] + c["x0"], v[1] + c["y0"]) if v else None for k, v in a["points"].items()}
            frames.setdefault((c["video"], c["frame"], c["split"]), []).append(pts)
    tiles = []
    vids = list(sel["videos"])
    for (video, f, split), animals in sorted(frames.items(), key=lambda x: (vids.index(x[0][0]), x[0][2], x[0][1])):
        img = read_frame(folder / video, f)
        xy = np.array([p for a in animals for p in a.values() if p])
        x0, y0 = (xy.min(0) - 70).astype(int)
        x1, y1 = (xy.max(0) + 70).astype(int)
        side = max(x1 - x0, y1 - y0, 220)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        x0, y0 = cx - side // 2, cy - side // 2
        pad = cv2.copyMakeBorder(img, 400, 400, 400, 400, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        crop = pad[y0 + 400:y0 + 400 + side, x0 + 400:x0 + 400 + side]
        k = 560 / side
        big = cv2.resize(crop, (560, 560), interpolation=cv2.INTER_CUBIC)
        for j, a in enumerate(animals):
            for name, p in a.items():
                if p is None:
                    continue
                q = (int((p[0] - x0) * k), int((p[1] - y0) * k))
                cv2.circle(big, q, 6, (255, 255, 255), 3, cv2.LINE_AA)
                cv2.circle(big, q, 6, COL[name], 2, cv2.LINE_AA)
                t = f"{TAG[name]} {j + 1}" if len(animals) > 1 else TAG[name]
                cv2.putText(big, t, (q[0] + 8, q[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 3,
                            cv2.LINE_AA)
                cv2.putText(big, t, (q[0] + 8, q[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COL[name], 1, cv2.LINE_AA)
        head = np.full((34, 560, 3), 255, np.uint8)
        name = f"video {vids.index(video) + 1}, frame {f} ({f / 30:.1f} s), {'held out (scoring)' if split == 'test' else 'training'}"
        cv2.putText(head, name, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append((name, np.vstack([head, big])))
    pages = []
    for i in range(0, len(tiles), 2):
        row = [t[1] for t in tiles[i:i + 2]]
        if len(row) == 1:
            row.append(np.full_like(row[0], 255))
        p = out / f"labels_{i // 2 + 1:02d}.jpg"
        cv2.imwrite(str(p), np.hstack([row[0], np.full((row[0].shape[0], 12, 3), 255, np.uint8), row[1]]),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        pages.append((p.name, [t[0] for t in tiles[i:i + 2]]))
    body = "\n".join(f'<figure><img src="{n}" loading="lazy"><figcaption>{html.escape(" | ".join(c))}</figcaption></figure>'
                     for n, c in pages)
    (out / "index.html").write_text(f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Hand labels for review</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;background:#fafafa;color:#222}}figure{{margin:0 0 28px}}
img{{max-width:100%;border:1px solid #ddd}}figcaption{{font-size:13px;color:#555}}</style></head><body>
<h1>Hand labels for review</h1><p>{len(tiles)} frames, {sum(len(a) for a in frames.values())} mice. Colours: nose red,
left ear green, right ear magenta (the animal's own left/right), tail base blue. A point not marked was not visible.</p>
{body}</body></html>""", encoding="utf-8")
    print(len(tiles), "frames on", len(pages), "pages in", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
