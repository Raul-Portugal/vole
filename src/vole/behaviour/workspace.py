"""The Behaviours workspace: what the application keeps about behaviour detection in a study.

Plan: `docs/PHENOTYPING.md` section 4.7. No Qt here; the application's session owns one
:class:`Workspace` and passes it each video's tracks, arena and analysis window.

A **behaviour** comes from one source: a rule (no training, :data:`RULES`), a classifier file
someone shared, or a classifier trained here from the user's own hand scoring. The user may score
any behaviour by hand on any video (one key each; behaviours may overlap); a scoring covers the
stretch from the window's start to where the user stopped, and every moment in it without the key
is "not this behaviour".

Honesty rules, from `docs/notes/behaviour-classifiers-need-the-users-own-videos.md`:
* a comparison with a person is reported only on videos the classifier was **not** trained on, and
  says so; a classifier from elsewhere has no agreement on these videos until the user scores one;
* a rule shows how it did against people on the set-up it was checked on, and that this says
  little about other set-ups.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from vole.arena import Arena
from vole.tracks import Tracks

from .bouts import (
    behaviour_measures,
    bouts_from_flags,
    clip_bouts,
    flags_from_bouts,
    match_bouts,
    moment_kappa,
)
from .classify import RATE_HZ, BehaviourClassifier, Example, TrainSettings, train
from .features import FeatureTable, frame_features, windowed
from .rules import Grooming, NoseBeyondFloor, StretchAttend, detect

MIN_TRAINING_VIDEOS = 2


def video_of(key: str) -> str:
    """The recording a subject belongs to: ``"<video>::<animal>"`` for animals sharing an arena."""
    path, sep, animal = key.rpartition("::")
    return path if sep and animal.isdigit() else key


@dataclass(frozen=True)
class RuleInfo:
    rule_id: str
    behaviour: str
    words: str  # what it looks for, in plain words
    checked: str  # how it did against people, and where
    standing: str  # "agrees" (as well as people on what it was checked on), "rough", "poor"
    arenas: tuple[str, ...]  # arena kinds it is offered for ("" = any)
    make: Any  # () -> rule object


RULES: dict[str, RuleInfo] = {r.rule_id: r for r in (
    RuleInfo("head_dip", "head dip",
             "the nose reaches beyond the edge of the maze's floor while the body stays on it",
             "on 5 plus-maze videos from another lab, seconds of head dips per video agreed with three people about "
             "as well as they agreed with each other; moment by moment less (kappa 0.61 against 0.76), and it "
             "counts more bouts than people do", "agrees", ("plus_maze",), NoseBeyondFloor),
    RuleInfo("head_dip_zero_maze", "head dip",
             "the nose reaches beyond the edge of the maze's floor while the body stays on it",
             "not checked on a zero maze: on 5 plus-maze videos from another lab, seconds of head dips per video "
             "agreed with three people about as well as they agreed with each other; score a few of your own videos "
             "to see how it does on a zero maze", "unknown", ("zero_maze",), NoseBeyondFloor),
    RuleInfo("wall_rearing", "rearing against the wall",
             "the nose reaches over the wall's top while the body is near the wall",
             "on 20 open-field videos from another lab, it agreed with three people less well than they agree with "
             "each other (kappa 0.66 against 0.87); a classifier trained on your own scoring did better there",
             "rough", ("open_field",), NoseBeyondFloor.wall_rearing),
    RuleInfo("grooming", "grooming",
             "the animal is slow and rounder than when it walks, for at least a second",
             "on 5 plus-maze videos, seconds of grooming agreed with three people as well as they agreed with each "
             "other; on 20 open-field videos, where grooming was rare, it did not (kappa 0.33 against 0.68)",
             "rough", ("",), Grooming),
    RuleInfo("stretch_attend", "stretch-attend posture",
             "the outline is long and thin while the animal moves slowly (Holly et al. 2016)",
             "published: 90% of seconds agreed with people in the authors' open field; on 5 plus-maze videos from "
             "another lab it found about four times the people's stretching (kappa 0.22 against 0.48)",
             "poor", ("",), StretchAttend),
)}


def rules_for(arena_kind: str) -> list[RuleInfo]:
    return [r for r in RULES.values() if "" in r.arenas or arena_kind in r.arenas]


@dataclass
class Source:
    """Where one behaviour comes from."""

    behaviour: str
    key: str  # the key used to score it by hand (one letter or digit)
    kind: str  # "rule", "classifier" (loaded from a file) or "trained" (trained here)
    rule_id: str = ""
    path: str = ""  # classifier file

    def to_dict(self) -> dict:
        return {"behaviour": self.behaviour, "key": self.key, "kind": self.kind, "rule_id": self.rule_id,
                "path": self.path}


@dataclass
class Scoring:
    bouts: list[tuple[float, float]]
    stretch: tuple[float, float]  # the part of the window the person scored


@dataclass
class Workspace:
    sources: list[Source] = field(default_factory=list)
    scorings: dict[str, dict[str, Scoring]] = field(default_factory=dict)  # video key -> behaviour -> scoring
    classifiers: dict[str, BehaviourClassifier] = field(default_factory=dict)  # behaviour -> classifier
    trained_on: dict[str, list[str]] = field(default_factory=dict)  # behaviour -> video keys
    results: dict[str, dict[str, dict]] = field(default_factory=dict)  # video key -> behaviour -> result
    missing: dict[str, str] = field(default_factory=dict)  # behaviour -> why its classifier file was not read
    _features: dict[str, FeatureTable] = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ what is detected
    def behaviours(self) -> list[str]:
        return [s.behaviour for s in self.sources]

    def source(self, behaviour: str) -> Source:
        for s in self.sources:
            if s.behaviour == behaviour:
                return s
        raise KeyError(behaviour)

    def _free_key(self, wanted: str) -> str:
        used = {s.key for s in self.sources}
        for k in [wanted[:1].upper()] + list("GRHSWDJFTBNVCX123456789"):
            if k and k.isalnum() and k not in used:
                return k
        raise ValueError("no free key left to score another behaviour")

    def _check_name(self, behaviour: str) -> str:
        name = behaviour.strip()
        if not name:
            raise ValueError("give the behaviour a name")
        if name in self.behaviours():
            raise ValueError(f"there is already a behaviour called {name!r}")
        return name

    def add_rule(self, rule_id: str) -> Source:
        info = RULES[rule_id]
        s = Source(self._check_name(info.behaviour), self._free_key(info.behaviour), "rule", rule_id=rule_id)
        self.sources.append(s)
        return s

    def add_classifier_file(self, path: str | Path) -> Source:
        clf = BehaviourClassifier.load(path)
        s = Source(self._check_name(clf.behaviour), self._free_key(clf.behaviour), "classifier", path=str(path))
        self.sources.append(s)
        self.classifiers[s.behaviour] = clf
        self.missing.pop(s.behaviour, None)
        return s

    def add_behaviour_to_train(self, name: str, key: str = "") -> Source:
        name = self._check_name(name)
        s = Source(name, self._free_key(key or name), "trained")
        self.sources.append(s)
        return s

    def remove(self, behaviour: str) -> None:
        self.sources = [s for s in self.sources if s.behaviour != behaviour]
        self.classifiers.pop(behaviour, None)
        self.trained_on.pop(behaviour, None)
        for per in self.results.values():
            per.pop(behaviour, None)

    # ------------------------------------------------------------------ features
    def features(self, key: str, tracks: Tracks, arena: Arena | None, individual: int = 0) -> FeatureTable:
        """Windowed features of one subject (``key``: a video, or one animal of a video), kept for the session."""
        if key not in self._features:
            self._features[key] = windowed(frame_features(tracks, individual, arena))
        return self._features[key]

    def forget_features(self, key: str | None = None) -> None:
        """Tracks changed (a correction): features and results of that video (or all) are stale."""
        keys = [key] if key else list(self._features)
        for k in keys:
            self._features.pop(k, None)
            self.results.pop(k, None)

    # ------------------------------------------------------------------ hand scoring
    def set_scoring(self, key: str, behaviour: str, bouts: list[tuple[float, float]],
                    stretch: tuple[float, float]) -> None:
        if stretch[1] <= stretch[0]:
            raise ValueError("the scored stretch is empty")
        self.scorings.setdefault(key, {})[behaviour] = Scoring(
            clip_bouts(sorted((float(a), float(b)) for a, b in bouts), *stretch), (float(stretch[0]), float(stretch[1])))

    def scored_videos(self, behaviour: str) -> list[str]:
        return [k for k, per in self.scorings.items() if behaviour in per]

    # ------------------------------------------------------------------ training
    def training_problem(self, behaviour: str) -> str | None:
        """Why the behaviour cannot be trained yet, in words; None when it can. Counted in recordings:
        two animals of one video are one video (they share its light and day)."""
        keys = self.scored_videos(behaviour)
        vids = {video_of(k) for k in keys}
        if len(vids) < MIN_TRAINING_VIDEOS:
            return (f"score {behaviour} on at least {MIN_TRAINING_VIDEOS} videos first (part of them is kept aside "
                    f"to check the classifier); scored so far: {len(vids)}")
        with_it = {video_of(k) for k in keys if self.scorings[k][behaviour].bouts}
        if not with_it:
            return f"none of the scored stretches contains {behaviour}; score some stretches where it happens"
        if len(with_it) < 2:
            return (f"{behaviour} happens in the scored stretches of one video only; score a stretch where it happens "
                    "on a second video (the classifier is checked on videos it did not learn from)")
        return None

    def trained_here(self, key: str, behaviour: str) -> bool:
        """True when the behaviour's classifier learned from this recording (any of its animals): its
        bouts there are fitted, not found."""
        return video_of(key) in {video_of(k) for k in self.trained_on.get(behaviour, [])}

    def examples(self, behaviour: str, features_of) -> list[Example]:  # noqa: ANN001 - key -> FeatureTable
        out = []
        for k in self.scored_videos(behaviour):
            ft = features_of(k)
            sc = self.scorings[k][behaviour]
            labelled = (ft.time_s >= sc.stretch[0]) & (ft.time_s < sc.stretch[1])
            out.append(Example(ft, flags_from_bouts(ft.time_s, sc.bouts) & labelled, labelled, k, video_of(k)))
        return out

    def train(self, behaviour: str, features_of, settings: TrainSettings | None = None) -> BehaviourClassifier:  # noqa: ANN001
        """Train the behaviour's classifier on every video it is scored on; ``features_of(key)`` gives
        each video's windowed features. Slow (seconds to minutes): call from a worker."""
        problem = self.training_problem(behaviour)
        if problem:
            raise ValueError(problem)
        clf = train(self.examples(behaviour, features_of), behaviour, settings)
        self.classifiers[behaviour] = clf
        self.missing.pop(behaviour, None)
        self.trained_on[behaviour] = self.scored_videos(behaviour)
        for per in self.results.values():
            per.pop(behaviour, None)
        return clf

    def card_words(self, behaviour: str) -> str:
        """How the classifier did on videos it did not learn from, in plain words."""
        clf = self.classifiers.get(behaviour)
        if clf is None:
            return ""
        held = clf.card.get("held_out", {})
        per = held.get("per_video", [])
        k = held.get("mean_kappa", math.nan)
        sec_p = sum(v["seconds_person"] for v in per)
        sec_s = sum(v["seconds_software"] for v in per)
        quality = ("close to the agreement between two careful people" if k >= 0.8 else
                   "fair: check the bouts on Review before relying on them" if k >= 0.6 else
                   "weak: score more videos, or do not rely on it")
        return (f"Trained on {len(clf.card.get('videos', []))} videos ({clf.card.get('labelled_bouts', 0)} scored bouts). "
                f"On videos kept aside while training, it agreed with the scoring moment by moment with kappa "
                f"{k:.2f} ({quality}); {sec_s:.0f} s found where {sec_p:.0f} s were scored.")

    # ------------------------------------------------------------------ detecting
    def detect(self, key: str, tracks: Tracks, arena: Arena | None, window_s: tuple[float, float],
               individual: int = 0) -> dict[str, dict]:
        """Every behaviour of one subject: its bouts and measures in the window, or why it could not run."""
        ft = self.features(key, tracks, arena, individual)
        known = ft.known & (ft.time_s >= window_s[0]) & (ft.time_s < window_s[1])
        inside = (ft.time_s >= window_s[0]) & (ft.time_s < window_s[1])
        unknown_s = float((inside & ~ft.known).sum() / RATE_HZ)
        out: dict[str, dict] = {}
        for s in self.sources:
            try:
                if s.kind == "rule":
                    rule = RULES[s.rule_id].make()
                    if s.rule_id == "stretch_attend" and arena is not None and arena.kind in ("plus_maze", "zero_maze"):
                        rule = StretchAttend.plus_maze()  # Holly et al.'s plus-maze settings
                    res = detect(ft, rule, (tracks.attrs or {}).get("animal_length_cm"))
                    bouts, settings, origin = res["bouts"], res["settings"], f"rule: {RULES[s.rule_id].checked}"
                else:
                    clf = self.classifiers.get(s.behaviour)
                    if clf is None:
                        out[s.behaviour] = {"error": self.missing.get(s.behaviour, "not trained yet")}
                        continue
                    bouts = clf.detect(ft)
                    settings = {"classifier": clf.fingerprint, **clf.smoothing.__dict__}
                    origin = "classifier"
            except ValueError as e:
                out[s.behaviour] = {"error": str(e)}
                continue
            bouts = clip_bouts(bouts, *window_s)
            out[s.behaviour] = {"bouts": bouts, "settings": settings, "origin": origin,
                                "measures": behaviour_measures(bouts, window_s[0], window_s[1], unknown_s),
                                "known_share": float(known.sum() / max(inside.sum(), 1)),
                                "trained_here": s.kind != "rule" and self.trained_here(key, s.behaviour)}
        self.results[key] = out
        return out

    # ------------------------------------------------------------------ checking against a person
    def comparison(self, key: str, behaviour: str) -> dict | None:
        """The software against the person's scoring of this video, over the scored stretch. None if
        either is missing. ``trained_here`` is true when the classifier learned from this video (then the
        agreement says nothing about how well it works)."""
        sc = self.scorings.get(key, {}).get(behaviour)
        res = self.results.get(key, {}).get(behaviour)
        ft = self._features.get(key)
        if sc is None or res is None or "bouts" not in res or ft is None:
            return None
        t0, t1 = sc.stretch
        grid = ft.time_s
        known = ft.known & (grid >= t0) & (grid < t1)
        person = flags_from_bouts(grid, sc.bouts)
        soft = flags_from_bouts(grid, clip_bouts(res["bouts"], t0, t1))
        soft_bouts = clip_bouts(res["bouts"], t0, t1)
        return {"stretch": (t0, t1), "kappa": moment_kappa(person, soft, known),
                "agree_share": float((person == soft)[known].mean()) if known.any() else math.nan,
                "seconds_person": sum(b - a for a, b in sc.bouts), "seconds_software": sum(b - a for a, b in soft_bouts),
                "bouts_person": len(sc.bouts), "bouts_software": len(soft_bouts),
                "bouts": match_bouts(sc.bouts, soft_bouts),
                "trained_here": self.trained_here(key, behaviour)}

    def comparison_words(self, key: str, behaviour: str) -> str:
        c = self.comparison(key, behaviour)
        if c is None:
            return ""
        if c["trained_here"]:
            return ("The classifier learned from this video, so agreement here says nothing about how well it works; "
                    "score a video it has not seen to check it.")
        return (f"Over the {c['stretch'][1] - c['stretch'][0]:.0f} s you scored: you {c['seconds_person']:.0f} s in "
                f"{c['bouts_person']} bouts, the software {c['seconds_software']:.0f} s in {c['bouts_software']}; "
                f"same answer on {100 * c['agree_share']:.0f}% of the time, kappa {c['kappa']:.2f}.")

    # ------------------------------------------------------------------ suggestions
    def suggestions(self, behaviour: str, keys: list[str], n: int = 5, clip_s: float = 10.0) -> list[tuple[str, float, float]]:
        """Stretches worth scoring next: where the classifier is least sure (probability nearest 0.5),
        on videos or times not scored yet. Before a classifier exists: evenly spread clips."""
        clf = self.classifiers.get(behaviour)
        cands: list[tuple[float, str, float]] = []
        for k in keys:
            ft = self._features.get(k)
            if ft is None:
                continue
            sc = self.scorings.get(k, {}).get(behaviour)
            free = ~((ft.time_s >= sc.stretch[0]) & (ft.time_s < sc.stretch[1])) if sc else np.ones(len(ft.time_s), bool)
            free &= ft.known
            step = int(clip_s * RATE_HZ)
            if clf is None:
                for i in range(0, len(ft.time_s) - step, max(step, len(ft.time_s) // 4)):
                    if free[i:i + step].mean() > 0.9:
                        cands.append((0.0, k, float(ft.time_s[i])))
                continue
            p = clf.probability(ft)
            doubt = np.where(free, 0.5 - np.abs(p - 0.5), np.nan)
            for i in range(0, len(ft.time_s) - step, step):
                w = doubt[i:i + step]
                if np.isfinite(w).mean() > 0.9:
                    cands.append((-float(np.nanmean(w)), k, float(ft.time_s[i])))
        cands.sort()
        return [(k, t, t + clip_s) for _, k, t in cands[:n]]

    # ------------------------------------------------------------------ saving
    def to_dict(self, classifier_dir: str | Path | None = None) -> dict:
        """Everything but features and results (recomputed). Trained classifiers are written as files
        into ``classifier_dir`` (needed if any were trained here)."""
        trained = {}
        for s in self.sources:
            if s.kind == "trained" and s.behaviour in self.classifiers:
                if classifier_dir is None:
                    raise ValueError("a folder is needed to keep the trained classifiers")
                Path(classifier_dir).mkdir(parents=True, exist_ok=True)
                safe = "".join(c if c.isalnum() else "_" for c in s.behaviour)
                path = Path(classifier_dir) / f"{safe}.vole-classifier.json"
                self.classifiers[s.behaviour].save(path)
                trained[s.behaviour] = str(path)
            elif s.kind == "classifier" and s.behaviour in self.classifiers and classifier_dir is not None:
                # a copy beside the results: the original may be moved or deleted (Downloads, a USB stick)
                Path(classifier_dir).mkdir(parents=True, exist_ok=True)
                safe = "".join(c if c.isalnum() else "_" for c in s.behaviour)
                path = Path(classifier_dir) / f"{safe}.opened.vole-classifier.json"
                clf = self.classifiers[s.behaviour]
                try:
                    same = path.exists() and BehaviourClassifier.load(path).fingerprint == clf.fingerprint
                except (OSError, ValueError, KeyError):
                    same = False
                if not same:
                    clf.save(path)
                trained[s.behaviour] = str(path)
        return {"version": 1, "sources": [s.to_dict() for s in self.sources], "trained": trained,
                "trained_on": self.trained_on,
                "scorings": {k: {b: {"bouts": sc.bouts, "stretch": list(sc.stretch)} for b, sc in per.items()}
                             for k, per in self.scorings.items()}}

    @classmethod
    def from_dict(cls, d: dict) -> Workspace:
        ws = cls()
        copies = d.get("trained", {})
        for s in d.get("sources", []):
            ws.sources.append(Source(**s))
            if s["kind"] == "rule":
                continue
            b = s["behaviour"]
            # one unreadable classifier file must not lose the other behaviours and the hand scorings
            for path in [p for p in (copies.get(b), s.get("path")) if p]:
                try:
                    ws.classifiers[b] = BehaviourClassifier.load(path)
                    break
                except (OSError, ValueError, KeyError):
                    continue
            if b not in ws.classifiers and (s["kind"] == "classifier" or b in copies):
                where = copies.get(b) or s.get("path")
                ws.missing[b] = (f"the classifier file {Path(where).name} could not be read or was moved; open it "
                                 "again or train the behaviour again")
        ws.trained_on = {b: list(v) for b, v in d.get("trained_on", {}).items()}
        for k, per in d.get("scorings", {}).items():
            for b, sc in per.items():
                ws.scorings.setdefault(k, {})[b] = Scoring([tuple(x) for x in sc["bouts"]], tuple(sc["stretch"]))
        return ws

    # ------------------------------------------------------------------ export and methods
    def rows(self, names: dict[str, str] | None = None) -> list[dict]:
        """One row per video and behaviour, for CSV export."""
        rows = []
        for k, per in self.results.items():
            for b, res in per.items():
                row = {"video": (names or {}).get(k, k), "behaviour": b, "source": self.source(b).kind,
                       "learned_from_this_video": "yes" if res.get("trained_here") else ""}
                if "error" in res:
                    row["note"] = res["error"]
                else:
                    m = res["measures"]
                    row.update({key: v for key, v in m.items() if key != "seconds_per_minute"})
                    row["known_share"] = res["known_share"]
                rows.append(row)
        return rows

    def run_record(self) -> dict:
        """How every behaviour was found: rules with their settings, classifiers with their fingerprint,
        held-out card and the videos they learned from (no Qt, no videos: the session adds those)."""
        from vole import __version__
        from vole.pipeline import code_revision

        from .features import FEATURE_VERSION

        sources = []
        for s in self.sources:
            entry: dict[str, Any] = {"behaviour": s.behaviour, "kind": s.kind}
            if s.kind == "rule":
                info = RULES[s.rule_id]
                entry.update(rule_id=s.rule_id, looks_for=info.words, checked=info.checked, standing=info.standing,
                             settings=repr(info.make()))
            else:
                clf = self.classifiers.get(s.behaviour)
                entry["file"] = s.path
                if clf is None:
                    entry["missing"] = self.missing.get(s.behaviour, "not trained")
                else:
                    entry.update(fingerprint=clf.fingerprint, smoothing=clf.smoothing.__dict__, tiers=clf.tiers,
                                 held_out=clf.card.get("held_out", {}), learned_from=self.trained_on.get(s.behaviour, []))
            sources.append(entry)
        return {"software": "vole", "version": __version__, "code_revision": code_revision(),
                "feature_version": FEATURE_VERSION, "grid_per_second": RATE_HZ, "behaviours": sources}

    def methods_sentences(self) -> list[str]:
        out = []
        for s in self.sources:
            if s.kind == "rule":
                info = RULES[s.rule_id]
                out.append(f"{s.behaviour.capitalize()} was detected by a rule without training ({info.words}); "
                           f"against people: {info.checked}.")
            elif s.behaviour in self.classifiers:
                clf = self.classifiers[s.behaviour]
                held = clf.card.get("held_out", {})
                where = "trained in this study on" if s.kind == "trained" else "loaded from a file, trained on"
                out.append(
                    f"{s.behaviour.capitalize()} was detected by a gradient-boosted tree classifier ({where} "
                    f"{len(clf.card.get('videos', []))} videos with {clf.card.get('labelled_bouts', 0)} scored bouts; "
                    f"features from the animal's outline and points over windows of 0.1-2 s; smoothing chosen on held-out "
                    f"videos: threshold {clf.smoothing.threshold}, bouts under {clf.smoothing.min_s} s dropped, gaps up to "
                    f"{clf.smoothing.gap_s} s joined). On videos held out of training ({held.get('folds', '?')}-fold by "
                    f"video, the smoothing chosen without the held-out videos) it agreed with the hand scoring with Cohen's "
                    f"kappa {held.get('mean_kappa', math.nan):.2f} "
                    f"(classifier {clf.fingerprint}).")
        return out


def bouts_from_probability(time_s: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> list[tuple[float, float]]:
    """Plain bouts above a probability (for drawing a classifier's raw opinion)."""
    with np.errstate(invalid="ignore"):
        return bouts_from_flags(time_s, p > threshold, 0, 0, 1 / RATE_HZ)
