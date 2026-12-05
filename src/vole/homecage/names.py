"""Names across files and weeks: the person names the mice of a cage once, Vole names every file
(docs/HOMECAGE.md, step H3).

Each file is tracked on its own, and its animals' names (``animal_1`` ... ``animal_4``) mean nothing from one
file to the next. A cage's mice carry marks that last for weeks (bleached patches), so what each mouse looks like
can be learned once and used for every file:

1. *Pictures* (``file_pictures``): from each tracked file, pictures of each animal alone (aligned and masked as
   for learned identity, ``vole.identity.crops``), five a second, cut into stretches (fragments) wherever the
   animal's own name could have changed (``_breaks``: not alone, another mouse within a body length, a leap,
   the tracker's contacts other than its "lost" ones, which in a home cage are joined over the whole file) and
   at gaps.
2. *Learning the cage* (``learn_cage``): idtracker.ai's contrastive method (``vole.identity.learn``) on the
   pictures of the first files of a marking period together, grouped into as many groups as mice. Stretches of
   different files are never seen at the same moment, so nothing ties one file's pictures of a mouse to another
   file's: the pictures are varied while learning (brightness, noise, slight turns and sizes) so that the marks,
   not the light or posture of one file, carry the mouse. The groups must pass the exam of every file
   (contacts the tracking was certain of, near and far, as in ``tracking.classical.multi``).
3. *Naming* (``group_strips``, ``CageModel.named``): the person looks at each group's clearest pictures and
   says which mouse it is. Nothing else is asked of them.
4. *Every file* (``name_file``): the cage's network looks at the file's pictures; each stretch takes the
   group most of its pictures are nearest, surest first, never a group held by a stretch seen at the same
   moment; stretches joined by contacts the tracking decided vote together (``identity.fragments.pool_chains``).
   A name is *sure* when the stretch's votes give it at least ``SURE`` and its pictures lie clearly nearer that
   mouse than any other (``MARGIN``, in typical picture-to-centre distances); a stretch with three sure mice
   beside it takes the fourth name by elimination. The file must pass the exam: where the tracking was certain
   that names were kept, the cage's names must agree (at least ``EXAM_SHARE``); with fewer than ``EXAM_MIN``
   such checks (a quiet file), the mice seen at the same moment must also take different names
   (``COLLISIONS_MAX``). Otherwise no name in the file is sure.
5. *Marks change* (``CageModel.refresh``): after each file that passed, each mouse's centre moves a little
   (``REFRESH``) towards its sure pictures; the distance of sure pictures to their centre is kept per file, and
   when it grows past ``DRIFT_WARN`` times the naming period's, or a file fails its exam, the cage asks to be
   named again (marks grown out, mice re-marked).

What is reported per file and frame: the cage name of each tracked animal (the best guess, so positions stay
continuous) and how it is known: 0 not sure, 1 by its look, 2 by elimination. Measures that need names use
only sure frames and report the share left out.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from vole.identity.crops import CROP_PX, crop_animal
from vole.identity.fragments import (
    Fragments,
    IdentityResult,
    build_fragments,
    chain_exam,
    contact_links,
    contact_verdict,
    picture_probabilities,
    pool_chains,
)

EVERY_S = 0.2  # pictures of each animal alone, five a second
FILE_OFFSET_S = 1e7  # files laid end to end on one time line when learned together (never at the same moment)
SURE = 0.99
MARGIN = 2.0
EXAM_SHARE = 0.95
EXAM_MIN = 3  # contacts or far stretches checked before a file's exam can pass
ONLINE_SURE = 0.85  # as tracking.classical.multi: the frame-to-frame match was certain
REFRESH = 0.2
DRIFT_WARN = 1.5
ELIMINATION_SHARE = 0.9
COLLISIONS_MAX = 0.02
WHOLE_SHARE = 0.85  # a picture shows a whole mouse when its length is at least this share of the cage's whole-mouse
WHOLE_PCT = 75  # the cage's whole-mouse length: this percentile of its pictures' lengths in the naming files (on the
# drawn week half of the pictures of a mouse "alone" were a mouse half inside the shelter or a piece of a heap; a
# classifier taught with the true names got 65-82% of later files right on all pictures, 89-99% on whole mice)
SHARED_MIN_S = 10.0  # seconds of stretches seen at the same moment before the collisions say anything


@dataclass
class FilePictures:
    """Pictures of each tracked animal alone in one file."""

    pics: np.ndarray  # (N, CROP_PX, CROP_PX) int8
    animal: np.ndarray  # (N,) the file's animal index
    time_s: np.ndarray  # (N,)
    frame: np.ndarray  # (N,)

    def __len__(self) -> int:
        return len(self.animal)

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, pics=self.pics, animal=self.animal, time_s=self.time_s, frame=self.frame)

    @classmethod
    def load(cls, path: str | Path) -> FilePictures:
        d = np.load(path)
        return cls(d["pics"], d["animal"], d["time_s"], d["frame"])


def _contacts(tracks) -> list[tuple[float, float, list[int]]]:  # noqa: ANN001
    return [(float(c["start_s"]), float(c["stop_s"]), list(c["animals"])) for c in tracks.attrs.get("contacts", [])]


def _certain(tracks) -> list[tuple[float, float, list[int]]]:  # noqa: ANN001
    """Contacts the frame-to-frame match was certain kept the names (never used to learn: the exam)."""
    return [(float(c["start_s"]), float(c["stop_s"]), list(c["animals"])) for c in tracks.attrs.get("contacts", [])
            if not c.get("listed", True) and c.get("online_margin", 0.0) >= ONLINE_SURE
            and c.get("backward") == "agree"]


def _kept(tracks) -> list[tuple[float, float, list[int]]]:  # noqa: ANN001
    """Contacts the tracker decided (names kept under the file's final names): links between stretches."""
    return [(float(c["start_s"]), float(c["stop_s"]), list(c["animals"])) for c in tracks.attrs.get("contacts", [])
            if not c.get("listed", True)]


NEAR_BODY = 0.5  # another mouse's middle nearer than this many body lengths: names could be exchanged (separate
# shapes further apart are told apart frame to frame; on the drawn week a quarter of lone mice were 0.5-1 apart)
LEAP_BODY = 0.5  # a middle moving further than this from one frame to the next: another mouse may have been taken


def _breaks(tracks) -> list[tuple[float, float, list[int]]]:  # noqa: ANN001
    """Where each animal's name could have changed, animal by animal, from its own frames: not alone (not found,
    sharing a shape, in a heap), another mouse's middle within ``NEAR_BODY`` body lengths, a leap; and cage
    changes, for every animal. The tracker's contacts are not used: it joins every animal involved over the
    union of their times (in a home cage a mouse in the shelter or a heap keeps one open for minutes, on the
    drawn week often the whole file), while a name can only change on the animal's own frames."""
    T, n = tracks.n_frames, tracks.n_individuals
    t = tracks.time_s
    body_px = float(tracks.attrs["animal_length_cm"]) * float(tracks.attrs["px_per_cm"])
    c = np.stack([tracks.point("body_centre", a) for a in range(n)], 1)  # (T, n, 2)
    found = np.isfinite(c).all(2)
    for a in range(n):
        found[:, a] &= tracks.found(a)
    ok = found.copy()
    group = tracks.signals.get("group_size")
    heap = tracks.signals.get("heap_size")
    if group is not None:
        ok &= group == 1
    if heap is not None:
        ok &= heap == 0
    for a in range(n):
        d = np.hypot(*(c[:, [b for b in range(n) if b != a]] - c[:, [a]]).transpose(2, 0, 1))
        with np.errstate(invalid="ignore"):
            d = np.where(np.isfinite(d), d, np.inf)
        nearest = d.min(1) if n > 1 and T else np.full(T, np.inf)
        ok[:, a] &= nearest > NEAR_BODY * body_px
    out = []
    for a in range(n):
        bad = ~ok[:, a]
        f = 0
        while f < T:
            if bad[f]:
                s = f
                while f < T and bad[f]:
                    f += 1
                out.append((float(t[max(s - 1, 0)]), float(t[min(f, T - 1)]), [a]))
            f += 1
        step = np.hypot(*(c[1:, a] - c[:-1, a]).T) if T > 1 else np.zeros(0)
        for f in np.flatnonzero(np.nan_to_num(step) > LEAP_BODY * body_px):
            out.append((float(t[f]), float(t[f]), [a]))  # cut between frame f and the next
    for ct in tracks.attrs.get("contacts", []):
        if ct.get("kind") == "cage changed":
            out.append((float(ct["start_s"]), float(ct["stop_s"]), list(ct["animals"])))
    return sorted(out)


def file_pictures(video: str | Path, tracks, every_s: float = EVERY_S) -> FilePictures:  # noqa: ANN001
    """Pictures of each animal alone (not touching another, not in a heap), ``every_s`` apart."""
    from vole.video import VideoReader

    T, n = tracks.n_frames, tracks.n_individuals
    body_px = float(tracks.attrs["animal_length_cm"]) * float(tracks.attrs["px_per_cm"])
    t = tracks.time_s
    group = tracks.signals.get("group_size")
    heap = tracks.signals.get("heap_size")
    alone = np.zeros((T, n), bool)
    for a in range(n):
        alone[:, a] = tracks.found(a)
        if group is not None:
            alone[:, a] &= group[:, a] == 1
        if heap is not None:
            alone[:, a] &= heap[:, a] == 0
    picks = np.unique(np.searchsorted(t, np.arange(t[0], t[-1] + 1e-9, every_s)))
    picks = picks[(picks < T) & alone[np.minimum(picks, T - 1)].any(1)]
    wanted = set(int(f) for f in picks)
    pics, who, when, frames = [], [], [], []
    if wanted:
        row_of = {int(tracks.frame[f]): int(f) for f in picks}  # the video's frame of each row (home cage: a step)
        with VideoReader(video) as reader:
            for vf, gray in reader.frames(min(row_of), max(row_of) + 1):
                if vf not in row_of:
                    continue
                f = row_of[vf]
                for a in np.flatnonzero(alone[f]):
                    outline = tracks.outlines.get(f, a) if tracks.outlines is not None else np.zeros((0, 2))
                    if len(outline) < 3:
                        continue
                    c = tracks.position[f, a, 0]
                    pic = crop_animal(gray, (float(c[0]), float(c[1])), float(tracks.orientation[f, a]), body_px,
                                      np.asarray(outline, float))
                    if pic is not None:
                        pics.append(pic)
                        who.append(int(a))
                        when.append(float(t[f]))
                        frames.append(int(f))
    if not pics:
        return FilePictures(np.zeros((0, CROP_PX, CROP_PX), np.int8), np.zeros(0, int), np.zeros(0), np.zeros(0, int))
    return FilePictures(np.stack(pics), np.array(who), np.array(when), np.array(frames))


def whole_length(files: list[tuple[FilePictures, object]]) -> float:
    """The length of a whole mouse in these files' pictures (``(pictures, tracks)`` per file), in pixels."""
    lengths = np.concatenate([np.asarray(tr.length[fp.frame, fp.animal], float) for fp, tr in files if len(fp)]
                             or [np.zeros(0)])
    lengths = lengths[np.isfinite(lengths)]
    return float(np.percentile(lengths, WHOLE_PCT)) if len(lengths) else 0.0


def whole_pictures(fp: FilePictures, tracks, length: float) -> FilePictures:  # noqa: ANN001
    """Only the pictures that show a whole mouse (not half inside the shelter, not a piece of a heap): at least
    ``WHOLE_SHARE`` of ``length`` long. ``length`` 0 keeps every picture."""
    if length <= 0 or not len(fp):
        return fp
    k = np.asarray(tracks.length[fp.frame, fp.animal], float) >= WHOLE_SHARE * length
    return FilePictures(fp.pics[k], fp.animal[k], fp.time_s[k], fp.frame[k])


def file_fragments(fp: FilePictures, tracks) -> Fragments:  # noqa: ANN001
    """The file's stretches: each animal's pictures cut wherever its name could have changed (``_breaks``) and at
    gaps."""
    return build_fragments(fp.animal, fp.time_s, _breaks(tracks))


@dataclass
class CageModel:
    """What each mouse of one cage looks like: the learned network, each mouse's centre, and its history."""

    names: list[str]
    centres: np.ndarray  # (n, 8)
    spread: float  # typical distance of a picture to its centre in the naming files
    network: str  # "light" or "deep"
    baseline: float = 1.0  # median distance of sure pictures to their centre / spread, naming files
    whole_length: float = 0.0  # a whole mouse's length in pixels (0: every picture is used)
    history: list[dict] = field(default_factory=list)
    learned_from: list[str] = field(default_factory=list)
    net: object = None  # the PyTorch network (not saved in the JSON)

    @property
    def n(self) -> int:
        return len(self.names)

    def named(self, names: dict[int, str] | list[str]) -> CageModel:
        """The person's names for the groups (``{group: name}`` or one name per group, in group order)."""
        new = list(names.values()) if isinstance(names, dict) else list(names)
        order = list(names.keys()) if isinstance(names, dict) else list(range(len(new)))
        if sorted(order) != list(range(self.n)) or len(set(new)) != self.n:
            raise ValueError("give every group one distinct name")
        centres = self.centres[order]
        return CageModel(names=new, centres=centres, spread=self.spread, network=self.network,
                         baseline=self.baseline, whole_length=self.whole_length, history=list(self.history),
                         learned_from=list(self.learned_from), net=self.net)

    def save(self, path: str | Path) -> None:
        import torch

        path = Path(path)
        d = {k: v for k, v in asdict(self).items() if k != "net"}
        d["centres"] = self.centres.tolist()
        path.write_text(json.dumps(d, indent=1), encoding="utf-8")
        torch.save(self.net.state_dict(), path.with_suffix(".pt"))

    @classmethod
    def load(cls, path: str | Path) -> CageModel:
        import torch

        from vole.identity.learn import new_network

        path = Path(path)
        d = json.loads(path.read_text(encoding="utf-8"))
        d["centres"] = np.array(d["centres"], float)
        net = new_network(d["network"])
        net.load_state_dict(torch.load(path.with_suffix(".pt"), map_location="cpu"))
        return cls(**d, net=net.eval())

    def refresh(self, result: FileNames) -> None:
        """After a file: move each mouse's centre towards its sure pictures (only when the file passed its exam),
        and keep the file's distance of sure pictures to their centre."""
        rec = {"file": result.file, "passed": result.passed, "drift": result.drift,
               "sure_share": result.sure_share}
        if result.passed and result.sure_means is not None:
            for k in range(self.n):
                if np.isfinite(result.sure_means[k]).all():
                    self.centres[k] = (1 - REFRESH) * self.centres[k] + REFRESH * result.sure_means[k]
        rec["name_again"] = self.name_again(result)
        self.history.append(rec)

    def name_again(self, result: FileNames) -> bool:
        """The marks no longer match what was learned: the file failed its exam, or its sure pictures lie
        ``DRIFT_WARN`` times further from their centres than in the naming files."""
        return (not result.passed) or (np.isfinite(result.drift) and result.drift > DRIFT_WARN * self.baseline)


def _together(files: list[tuple[FilePictures, Fragments]]):  # noqa: ANN202
    """Several files' pictures and stretches laid end to end on one time line."""
    pics, of, label, start, stop, size, offsets = [], [], [], [], [], [], []
    base = 0
    for k, (fp, fr) in enumerate(files):
        off = k * FILE_OFFSET_S
        offsets.append(off)
        pics.append(fp.pics)
        of.append(np.where(fr.of >= 0, fr.of + base, -1))
        label.append(fr.label + 100 * k)  # different files: different tracks
        start.append(fr.start_s + off)
        stop.append(fr.stop_s + off)
        size.append(fr.size)
        base += len(fr)
    frags = Fragments(of=np.concatenate(of), label=np.concatenate(label), start_s=np.concatenate(start),
                      stop_s=np.concatenate(stop), size=np.concatenate(size))
    return np.concatenate(pics), frags, offsets


def _groups(emb: np.ndarray, frags: Fragments, centres: np.ndarray, spread: float | None = None) -> IdentityResult:
    """Each stretch takes the group most of its pictures are nearest (P2 over the votes), surest first, never
    a group held by a stretch seen at the same moment; with its certainty and distance margin."""
    n = len(centres)
    use = frags.of >= 0
    x = emb[use].astype(np.float64)
    fid = frags.of[use]
    F = len(frags)
    prob = picture_probabilities(x, centres)
    votes = np.zeros((F, n))
    np.add.at(votes, (fid, np.argmax(prob, 1)), 1.0)
    diff = votes[:, None, :] - votes[:, :, None]
    p2 = 1.0 / np.sum(np.exp2(np.minimum(diff, 60.0)), axis=2)
    neighbours: list[list[int]] = [[] for _ in range(F)]
    pairs = frags.coexisting()
    for f, g, _ in pairs:
        neighbours[f].append(g)
        neighbours[g].append(f)
    out = np.full(F, -1)
    sure = np.zeros(F)
    for f in np.argsort(-p2.max(1), kind="stable"):
        if votes[f].sum() == 0:
            continue
        taken = {int(out[g]) for g in neighbours[f] if out[g] >= 0}
        free = [j for j in range(n) if j not in taken]
        if not free:
            continue
        j = max(free, key=lambda j: p2[f, j])
        p = p2[f, free]
        out[f] = j
        sure[f] = float(p2[f, j] / p.sum()) if p.sum() > 0 else 0.0
    dist = np.sqrt(((x[:, None, :] - centres[None]) ** 2).sum(-1))
    if spread is None:
        spread = float(np.median(dist.min(1))) if len(x) else 1.0
    margin = np.full(F, -np.inf)
    for f in range(F):
        g = int(out[f])
        if g < 0 or n < 2:
            continue
        dd = dist[fid == f]
        if len(dd):
            margin[f] = float(np.median(np.delete(dd, g, axis=1).min(1) - dd[:, g])) / max(spread, 1e-9)
    raw = np.argmax(votes, 1)
    total = sum(ov for _, _, ov in pairs)
    clash = sum(ov for f, g, ov in pairs if raw[f] == raw[g])
    return IdentityResult(fragment_group=out, fragment_sure=sure, silhouette=float("nan"),
                          collisions=clash / total if total > 0 else 0.0, centres=centres,
                          connectivity=0.0, fragment_margin=margin)


TOUCH_S = 0.3  # a cut of an animal this close to a certain contact of it is part of that contact


def _widened(certain, breaks) -> list[tuple[float, float, list[int]]]:  # noqa: ANN001
    """Each certain contact widened over its animals' own cuts that touch it (the approach before it, the
    parting after it): the certainty covers the whole meeting, and a cut left just outside would hide the
    stretches either side from the exam."""
    out = []
    for s, e, who in certain:
        changed = True
        while changed:
            changed = False
            for s2, e2, w in breaks:
                if any(a in who for a in w) and s2 <= e + TOUCH_S and e2 >= s - TOUCH_S and (s2 < s or e2 > e):
                    s, e, changed = min(s, s2), max(e, e2), True
        out.append((s, e, list(who)))
    return out


def _exam(frags: Fragments, ident: IdentityResult, certain, contacts) -> dict:  # noqa: ANN001
    """Near: the stretches either side of each certain contact; far: stretches joined by chains of them and at
    least 20 s apart (``chain_exam``). ``contacts`` are the cuts (``_breaks``)."""
    certain = _widened(certain, contacts)
    agree = checked = 0
    for s, e, who in certain:
        verdict, _ = contact_verdict(frags, ident, s, e, who, contacts)
        if verdict is not None:
            checked += 1
            agree += verdict == who
    far_agree, far = chain_exam(frags, ident, certain, contacts)
    shared = float(sum(ov for _, _, ov in frags.coexisting()))
    return {"near": checked, "near_agreed": agree, "far": far, "far_agreed": far_agree,
            "collisions": round(float(ident.collisions), 4), "shared_s": round(shared, 1)}


def _exam_passed(ex: dict) -> bool:
    """Every comparison made must agree at ``EXAM_SHARE``. With at least ``EXAM_MIN`` comparisons that decides;
    with fewer (a quiet file, few contacts the tracking was certain of), the look must also tell apart the
    mice seen at the same moment on its own (``collisions``: share of shared time two stretches vote for one
    mouse, at most ``COLLISIONS_MAX``)."""
    made = ex["near"] + ex["far"]
    ok = True
    for k in ("near", "far"):
        if ex[k]:
            ok &= ex[f"{k}_agreed"] >= EXAM_SHARE * ex[k]
    if made >= EXAM_MIN:
        return bool(ok)
    return bool(ok and ex.get("collisions", 1.0) <= COLLISIONS_MAX and ex.get("shared_s", 0.0) >= SHARED_MIN_S)


def learn_cage(files: list[tuple[FilePictures, Fragments, object]], n: int, device: str = "auto",
               network: str | None = None, labels: list[str] | None = None) -> tuple[CageModel, dict]:
    """Learn what the cage's ``n`` mice look like from the first files of a marking period
    (``(pictures, stretches, tracks)`` per file). The groups are named ``group_1`` ... until the person
    names them (``CageModel.named``). Returns the model and a record (the exam of every file)."""
    from vole.identity import assign_identities
    from vole.identity.learn import LearnSettings, learn_embeddings, pick_device

    whole = whole_length([(fp, tr) for fp, _, tr in files])
    files = [(fw, file_fragments(fw, tr) if len(fw) < len(fp) else fr, tr)
             for fp, fr, tr in files for fw in [whole_pictures(fp, tr, whole)]]
    pics, frags, offsets = _together([(fp, fr) for fp, fr, _ in files])
    if len(frags) < n or not frags.coexisting():
        raise ValueError("too few stretches with the mice apart to learn what they look like")
    network = network or ("light" if pick_device(device).type == "cpu" else "deep")
    res = learn_embeddings(pics, frags, n, LearnSettings(network=network, device=device), keep_network=True,
                           augment=True)
    ident = assign_identities(res.embeddings, frags, n)
    use = frags.of >= 0
    x = res.embeddings[use].astype(np.float64)
    spread = float(np.median(np.sqrt(((x[:, None] - ident.centres[None]) ** 2).sum(-1)).min(1)))
    record: dict = {"pictures": int(len(pics)), "stretches": int(len(frags)), **res.record(),
                    "fragment_silhouette": ident.silhouette, "collisions": ident.collisions, "files": []}
    passed_all = True
    for k, (_fp, _fr, tracks) in enumerate(files):
        off = offsets[k]
        certain = [(s + off, e + off, [w + 100 * k for w in who]) for s, e, who in _certain(tracks)]
        contacts = [(s + off, e + off, [w + 100 * k for w in who]) for s, e, who in _breaks(tracks)]
        ex = _exam(frags, ident, certain, contacts)
        ex["passed"] = _exam_passed(ex)
        passed_all &= ex["passed"]
        record["files"].append(ex)
    record["passed"] = bool(passed_all)
    model = CageModel(names=[f"group_{k + 1}" for k in range(n)] if labels is None else list(labels),
                      centres=ident.centres.copy(), spread=spread, network=network,
                      learned_from=[str(tr.attrs.get("source_file", "")) for _, _, tr in files], net=res.network,
                      whole_length=whole)
    # the naming files' own distance of sure pictures to their centres: the yardstick for drift
    g = _groups(res.embeddings, frags, model.centres, spread)
    model.baseline = _drift(res.embeddings, frags, g, model.centres, spread)[0]
    record["_groups"] = (res.embeddings, frags, g)
    record["_files"] = [(fp, fr) for fp, fr, _ in files]  # the whole-mouse pictures and stretches learned from
    record["whole_length_px"] = round(whole, 1)
    return model, record


def _drift(emb: np.ndarray, frags: Fragments, ident: IdentityResult, centres: np.ndarray,
           spread: float) -> tuple[float, np.ndarray]:
    """Median distance of the sure stretches' pictures to their own centre (in spreads), and the mean picture
    of each group's sure stretches."""
    n = len(centres)
    ok = (ident.fragment_sure >= SURE) & (ident.fragment_margin >= MARGIN)
    means = np.full(centres.shape, np.nan)
    d_all = []
    for k in range(n):
        fs = np.flatnonzero(ok & (ident.fragment_group == k))
        idx = np.flatnonzero(np.isin(frags.of, fs))
        if len(idx):
            means[k] = emb[idx].mean(0)
            d_all.append(np.sqrt(((emb[idx] - centres[k]) ** 2).sum(1)))
    drift = float(np.median(np.concatenate(d_all)) / max(spread, 1e-9)) if d_all else float("nan")
    return drift, means


def group_strips(record: dict, model: CageModel, fp_list: list[FilePictures], per_group: int = 12) -> list[np.ndarray]:
    """For the person: each group's clearest pictures (nearest its centre, from different stretches), one
    picture strip per group (grey levels, ``CROP_PX`` high)."""
    emb, frags, _ = record["_groups"]
    pics = np.concatenate([fp.pics for fp in fp_list])
    d = np.sqrt(((emb[:, None] - model.centres[None]) ** 2).sum(-1))
    near = np.argmin(d, 1)
    strips = []
    for k in range(model.n):
        idx = np.flatnonzero((near == k) & (frags.of >= 0))
        idx = idx[np.argsort(d[idx, k])]
        chosen, seen = [], set()
        for i in idx:
            if frags.of[i] in seen:
                continue
            seen.add(int(frags.of[i]))
            chosen.append(i)
            if len(chosen) == per_group:
                break
        tiles = [np.clip(128 + 2 * pics[i].astype(np.int16), 0, 255).astype(np.uint8) for i in chosen]
        strips.append(np.hstack(tiles) if tiles else np.zeros((CROP_PX, CROP_PX), np.uint8))
    return strips


@dataclass
class FileNames:
    """The cage names in one file."""

    file: str
    name: np.ndarray  # (T, n) cage mouse index of each tracked animal (best guess; -1 never seen apart)
    how: np.ndarray  # (T, n) 0 not sure, 1 by its look, 2 by elimination
    passed: bool
    exam: dict
    drift: float
    sure_share: float  # share of found animal-frames whose name is sure
    sure_means: np.ndarray | None = None
    record: dict = field(default_factory=dict)


def name_file(model: CageModel, fp: FilePictures, frags: Fragments, tracks, device: str = "cpu",  # noqa: ANN001
              file: str = "") -> FileNames:
    """The cage names of one file's animals (see the module)."""
    from vole.identity.learn import embed

    T, n = tracks.n_frames, tracks.n_individuals
    t = tracks.time_s
    fw = whole_pictures(fp, tracks, model.whole_length)
    if len(fw) < len(fp):
        fp, frags = fw, file_fragments(fw, tracks)
    contacts = _breaks(tracks)
    emb = embed(model.net, fp.pics, device) if len(fp) else np.zeros((0, model.centres.shape[1]), np.float32)
    ident = _groups(emb, frags, model.centres, model.spread)
    ex = _exam(frags, ident, _certain(tracks), contacts)
    drift, means = _drift(emb, frags, ident, model.centres, model.spread)
    # how far the file's pictures lie from where the cage's mice were learned (marks growing out, another light):
    # a warning to name the cage again (``CageModel.name_again``), not a bar on sure names. On the drawn week it
    # grew to 5-11 times the naming files' while 97% of the names stayed right: the naming files' own distance
    # is measured on the pictures the network was taught with, so any later file lies further.
    ex["drift"] = round(drift, 3) if np.isfinite(drift) else None
    passed = _exam_passed(ex)
    ex["passed"] = passed
    links = contact_links(frags, _widened(_kept(tracks), contacts), contacts)
    pooled, pool = pool_chains(emb, frags, ident, links, model.n)
    # each animal's timeline cut at its contacts: a stretch of time takes the name of the stretches in it
    name = np.full((T, n), -1)
    how = np.zeros((T, n), np.int8)
    segs = []  # (animal, first frame, last frame, name, sure)
    for a in range(n):
        cuts = []  # this animal's contacts, overlapping or nested ones merged
        for s, e in sorted((s, e) for s, e, who in contacts if a in who):
            if cuts and s <= cuts[-1][1]:
                cuts[-1][1] = max(cuts[-1][1], e)
            else:
                cuts.append([s, e])
        edges = [-np.inf] + [x for s, e in cuts for x in (s, e)] + [np.inf]
        for lo, hi in zip(edges[0::2], edges[1::2], strict=True):  # between one contact's end and the next's start
            fs = np.flatnonzero((frags.label == a) & (frags.start_s >= lo) & (frags.stop_s <= hi))
            fs = fs[pooled.fragment_group[fs] >= 0]
            f0 = int(np.searchsorted(t, lo, "right")) if np.isfinite(lo) else 0
            f1 = int(np.searchsorted(t, hi, "left")) - 1 if np.isfinite(hi) else T - 1
            if f1 < f0:
                continue
            if not len(fs):
                segs.append([a, f0, f1, -1, False])
                continue
            w = np.zeros(model.n)
            for f in fs:
                w[pooled.fragment_group[f]] += frags.size[f]
            g = int(np.argmax(w))
            agree = all(pooled.fragment_group[f] == g for f in fs)
            best = fs[np.argmax(frags.size[fs] * (pooled.fragment_group[fs] == g))]
            sure = bool(passed and agree and pooled.fragment_sure[best] >= SURE
                        and pooled.fragment_margin[best] >= MARGIN)
            segs.append([a, f0, f1, g, sure])
    for a, f0, f1, g, sure in segs:
        name[f0:f1 + 1, a] = g
        how[f0:f1 + 1, a] = 1 if sure else 0
    # during a contact (and before the first stretch) the best guess is the name before it (or after), not sure
    for a in range(n):
        col = name[:, a]
        known = np.flatnonzero(col >= 0)
        if len(known):
            idx = np.maximum.accumulate(np.where(col >= 0, np.arange(T), -1))
            col[idx >= 0] = col[idx[idx >= 0]]
            col[:known[0]] = col[known[0]]
    _drop_duplicates(name, how)
    # by elimination: a stretch beside n - 1 sure names takes the one left
    if n == model.n and passed:
        for seg in segs:
            a, f0, f1, g, sure = seg
            if sure:
                continue
            left = []
            for f in range(f0, f1 + 1):
                others = [name[f, b] for b in range(n) if b != a and how[f, b] == 1]
                if len(set(others)) == n - 1:
                    left.append(next(k for k in range(model.n) if k not in others))
            if len(left) >= 0.5 * (f1 - f0 + 1) and left:
                vals, counts = np.unique(left, return_counts=True)
                if counts.max() >= ELIMINATION_SHARE * len(left):
                    k = int(vals[np.argmax(counts)])
                    name[f0:f1 + 1, a] = k
                    how[f0:f1 + 1, a] = 2
                    seg[3], seg[4] = k, True
        _drop_duplicates(name, how)
    found = np.stack([tracks.found(a) for a in range(n)], 1)
    sure_share = float((how > 0)[found].mean()) if found.any() else 0.0
    rec = {"pictures": int(len(fp)), "stretches": int(len(frags)), "pooled": pool,
           "segments": len(segs), "segments_sure": int(sum(s[4] for s in segs))}
    return FileNames(file=file, name=name, how=how, passed=passed, exam=ex, drift=drift, sure_share=sure_share,
                     sure_means=means, record=rec)


def _drop_duplicates(name: np.ndarray, how: np.ndarray) -> None:
    """Two animals with one sure name at once: neither is sure (in place)."""
    for f in np.flatnonzero((how > 0).sum(1) > 1):
        sure = how[f] > 0
        vals, counts = np.unique(name[f][sure], return_counts=True)
        if (counts > 1).any():
            how[f, sure & np.isin(name[f], vals[counts > 1])] = 0


def cage_tracks(tracks, result: FileNames, model: CageModel):  # noqa: ANN001, ANN201
    """A copy of the file's tracks with one animal per cage mouse (the cage's names) and a ``name_sure`` signal
    (0 not sure, 1 by its look, 2 by elimination). On each frame cage mouse k shows the tracked animal named k
    (a sure one first); when no tracked animal carries name k, mouse k is not found on that frame (and not sure).
    The tracker's own tracks are not changed."""
    import copy

    from vole.tracks.model import FrameState

    T, n = tracks.n_frames, tracks.n_individuals
    m = model.n
    out = copy.deepcopy(tracks)
    perm = np.full((T, m), -1)  # perm[f, k]: the tracked animal shown as cage mouse k, -1 none
    for f in range(T):
        for k in range(m):
            cands = np.flatnonzero(result.name[f] == k)
            if len(cands):
                sure = cands[result.how[f, cands] > 0]
                perm[f, k] = int(sure[0] if len(sure) else cands[0])
    rows = np.arange(T)[:, None]
    have = perm >= 0
    idx = np.where(have, perm, 0)

    def pick(arr: np.ndarray, blank) -> np.ndarray:  # noqa: ANN001
        v = arr[rows, idx].copy()
        v[~have] = blank
        return v

    blanks = {"position": np.nan, "confidence": 0.0, "state": int(FrameState.NOT_FOUND), "area": np.nan,
              "orientation": np.nan, "length": np.nan, "width": np.nan, "frame_confidence": 0.0}
    for attr, blank in blanks.items():
        arr = getattr(tracks, attr, None)
        if isinstance(arr, np.ndarray) and arr.ndim >= 2 and arr.shape[:2] == (T, n):
            setattr(out, attr, pick(arr, blank))
    for k, v in list(tracks.signals.items()):
        if isinstance(v, np.ndarray) and v.shape[:2] == (T, n):
            out.signals[k] = pick(v.astype(np.float32), np.nan)
    out.signals["name_sure"] = pick(result.how.astype(np.float32), 0.0)
    if tracks.outlines is not None:
        from vole.tracks import Outlines

        out.outlines = Outlines.from_polygons([[tracks.outlines.get(f, int(perm[f, k])) if perm[f, k] >= 0 else None
                                                for k in range(m)] for f in range(T)])
    out.individuals = list(model.names)
    out.attrs["cage_names"] = {"file": result.file, "passed": result.passed, "exam": result.exam,
                               "sure_share": result.sure_share, "drift": result.drift,
                               "contacts_refer_to": "the tracker's animals (animal_1...), not the cage's names"}
    return out
