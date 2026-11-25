"""Classifiers the user trains: one behaviour each, from windowed features. Plan: `docs/PHENOTYPING.md` 4.4.

* **Model**: gradient-boosted trees (scikit-learn's ``HistGradientBoostingClassifier``, BSD-3),
  classes weighted so a rare behaviour counts as much as the rest; missing features are allowed.
  The recipe of JABS and MARS (boosted trees on features over several windows), reimplemented.
* **Smoothing**: the probability averaged over ``smooth_s``, a threshold, gaps up to ``gap_s``
  joined, bouts shorter than ``min_s`` dropped. All four are chosen on videos held out of the
  training (k-fold by video), never on the frames the trees learned from.
* **Held-out agreement** is measured in that same k-fold pass and stored in the classifier's card,
  so every classifier says how well it did on videos it never saw.
* **File**: JSON (``.vole-classifier.json``) with the trees as plain arrays, the feature names and
  version it needs, the settings and the card. Running it needs only NumPy (no scikit-learn, no
  install-specific pickles); :func:`TreeModel.from_sklearn` reads scikit-learn's fitted trees and a
  test pins NumPy's answers to scikit-learn's.

Training moments: every ``stride``-th grid moment (neighbouring moments are near copies); only moments
the person labelled (``labelled``) and where the animal was found.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from vole import __version__

from .bouts import bouts_from_flags, flags_from_bouts, moment_kappa
from .features import FEATURE_VERSION, FeatureTable, _rolling

RATE_HZ = 30.0
SETUP_FEATURES = ("wall_distance", "nose_beyond_floor")  # meaning depends on the apparatus
FORMAT = 1


# ----------------------------------------------------------------------------------------- trees
@dataclass
class TreeModel:
    """A sum of regression trees and a baseline; probability = logistic(sum)."""

    baseline: float
    trees: list[dict[str, np.ndarray]]  # feature, threshold, missing_left, left, right, value, leaf

    @classmethod
    def from_sklearn(cls, model) -> TreeModel:  # noqa: ANN001
        trees = []
        for (pred,) in model._predictors:  # one tree per iteration for two classes
            n = pred.nodes
            trees.append({"feature": n["feature_idx"].astype(np.int32), "threshold": n["num_threshold"].astype(np.float64),
                          "missing_left": n["missing_go_to_left"].astype(bool), "left": n["left"].astype(np.int32),
                          "right": n["right"].astype(np.int32), "value": n["value"].astype(np.float64),
                          "leaf": n["is_leaf"].astype(bool)})
        return cls(float(np.ravel(model._baseline_prediction)[0]), trees)

    def raw(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float64)
        total = np.full(len(x), self.baseline)
        rows = np.arange(len(x))
        for t in self.trees:
            node = np.zeros(len(x), np.int64)
            for _ in range(64):
                inner = ~t["leaf"][node]
                if not inner.any():
                    break
                k = node[inner]
                v = x[rows[inner], t["feature"][k]]
                go_left = np.where(np.isnan(v), t["missing_left"][k], v <= t["threshold"][k])
                node[inner] = np.where(go_left, t["left"][k], t["right"][k])
            total += t["value"][node]
        return total

    def proba(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.raw(x)))

    def to_json(self) -> dict:
        return {"baseline": self.baseline,
                "trees": [{k: v.tolist() for k, v in t.items()} for t in self.trees]}

    @classmethod
    def from_json(cls, d: dict) -> TreeModel:
        types = {"feature": np.int32, "threshold": np.float64, "missing_left": bool, "left": np.int32,
                 "right": np.int32, "value": np.float64, "leaf": bool}
        return cls(float(d["baseline"]), [{k: np.asarray(t[k], types[k]) for k in types} for t in d["trees"]])


# ----------------------------------------------------------------------------------------- settings
@dataclass(frozen=True)
class TrainSettings:
    stride: int = 3  # train on every this-many-th grid moment
    max_iter: int = 200
    learning_rate: float = 0.1
    max_leaf_nodes: int = 31
    min_samples_leaf: int = 40
    l2_regularization: float = 1.0
    folds: int = 5  # k-fold by video for choosing the smoothing and measuring held-out agreement
    use_setup_features: bool = True  # wall distance and nose beyond the floor (apparatus-specific)
    seed: int = 0


@dataclass(frozen=True)
class Smoothing:
    smooth_s: float = 0.3
    threshold: float = 0.5
    min_s: float = 0.3
    gap_s: float = 0.3


SMOOTHING_GRID = {"smooth_s": [0.0, 0.3, 0.7], "threshold": [0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
                  "min_s": [0.0, 0.3, 0.6], "gap_s": [0.0, 0.3, 0.6]}


@dataclass
class Example:
    """One video's windowed features and a person's scoring of one behaviour."""

    features: FeatureTable  # windowed
    flags: np.ndarray  # (G,) bool: the behaviour, per grid moment
    labelled: np.ndarray  # (G,) bool: moments the person scored (outside: not used)
    name: str = ""
    video: str = ""  # the recording it comes from (two animals of one video share it); "" = its own

    @property
    def group(self) -> str:
        return self.video or self.name


def columns_for(ft: FeatureTable, use_setup: bool = True) -> list[str]:
    """The columns a classifier uses: the animal's own, and with two animals the pair features
    (``<feature>:other``). Pair features named after one animal (three or four animals) are left out."""
    names = [n for n in ft.names if ":" not in n.split("@")[0] or n.split("@")[0].endswith(":other")]
    if not use_setup:
        names = [n for n in names if n.split("@")[0].split(":")[0] not in SETUP_FEATURES]
    return names


def _matrix(ft: FeatureTable, columns: list[str]) -> np.ndarray:
    index = {n: k for k, n in enumerate(ft.names)}
    missing = [c for c in columns if c not in index]
    if missing:
        raise ValueError(f"these tracks lack features the classifier needs: {', '.join(missing[:5])}")
    return ft.values[:, [index[c] for c in columns]]


def fit_trees(examples: list[Example], columns: list[str], settings: TrainSettings) -> TreeModel:
    from sklearn.ensemble import HistGradientBoostingClassifier

    xs, ys = [], []
    for ex in examples:
        use = ex.labelled & ex.features.known
        use[np.arange(len(use)) % settings.stride != 0] = False
        xs.append(_matrix(ex.features, columns)[use])
        ys.append(ex.flags[use])
    x, y = np.concatenate(xs), np.concatenate(ys)
    if y.sum() == 0 or y.sum() == len(y):
        raise ValueError("the scoring needs moments with and without the behaviour")
    model = HistGradientBoostingClassifier(
        max_iter=settings.max_iter, learning_rate=settings.learning_rate, max_leaf_nodes=settings.max_leaf_nodes,
        min_samples_leaf=settings.min_samples_leaf, l2_regularization=settings.l2_regularization,
        class_weight="balanced", early_stopping=False, random_state=settings.seed)
    model.fit(x, y)
    return TreeModel.from_sklearn(model)


def smooth_flags(time_s: np.ndarray, prob: np.ndarray, known: np.ndarray, s: Smoothing) -> np.ndarray:
    p = prob
    if s.smooth_s > 0:
        n = max(1, int(round(s.smooth_s * RATE_HZ)))
        p = _rolling(prob, n + 1 - n % 2)[0]
    with np.errstate(invalid="ignore"):
        flags = (p > s.threshold) & known
    return flags_from_bouts(time_s, bouts_from_flags(time_s, flags, s.min_s, s.gap_s, 1 / RATE_HZ))


def choose_smoothing(probs: list[np.ndarray], examples: list[Example]) -> tuple[Smoothing, float]:
    """The smoothing with the best mean moment kappa over the examples, from held-out probabilities."""
    best, best_score = Smoothing(), -np.inf
    keys = list(SMOOTHING_GRID)
    for combo in itertools.product(*SMOOTHING_GRID.values()):
        s = Smoothing(**dict(zip(keys, combo, strict=True)))
        ks = [moment_kappa(ex.flags, smooth_flags(ex.features.time_s, p, ex.features.known, s), ex.labelled)
              for p, ex in zip(probs, examples, strict=True)]
        ks = [k for k in ks if np.isfinite(k)]
        score = float(np.mean(ks)) if ks else -np.inf
        if score > best_score:
            best, best_score = s, score
    return best, best_score


# ----------------------------------------------------------------------------------------- classifier
@dataclass
class BehaviourClassifier:
    behaviour: str
    columns: list[str]
    model: TreeModel
    smoothing: Smoothing
    feature_version: int = FEATURE_VERSION
    tiers: list[str] = field(default_factory=lambda: ["outline"])
    card: dict = field(default_factory=dict)

    def probability(self, ft: FeatureTable) -> np.ndarray:
        if ft.version != self.feature_version:
            raise ValueError(f"the classifier needs features version {self.feature_version}, not {ft.version}")
        p = np.full(len(ft.time_s), np.nan)
        known = ft.known
        if known.any():
            p[known] = self.model.proba(_matrix(ft, self.columns)[known])
        return p

    def detect(self, ft: FeatureTable) -> list[tuple[float, float]]:
        flags = smooth_flags(ft.time_s, self.probability(ft), ft.known, self.smoothing)
        return bouts_from_flags(ft.time_s, flags, 0.0, 0.0, 1 / RATE_HZ)

    def to_json(self) -> dict:
        return {"format": FORMAT, "kind": "vole behaviour classifier", "behaviour": self.behaviour,
                "feature_version": self.feature_version, "tiers": self.tiers, "columns": self.columns,
                "smoothing": asdict(self.smoothing), "card": self.card, "model": self.model.to_json()}

    def save(self, path: str | Path) -> str:
        text = json.dumps(self.to_json())
        Path(path).write_text(text, encoding="utf-8")
        return fingerprint_text(text)

    @classmethod
    def load(cls, path: str | Path) -> BehaviourClassifier:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("kind") != "vole behaviour classifier" or d.get("format", 0) > FORMAT:
            raise ValueError(f"{Path(path).name} is not a behaviour classifier this version can read")
        return cls(d["behaviour"], d["columns"], TreeModel.from_json(d["model"]), Smoothing(**d["smoothing"]),
                   d["feature_version"], d["tiers"], d["card"])

    @property
    def fingerprint(self) -> str:
        return fingerprint_text(json.dumps(self.to_json()))


def fingerprint_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def held_out_probabilities(examples: list[Example], columns: list[str], settings: TrainSettings
                           ) -> list[np.ndarray]:
    """Each example's probabilities from trees trained without its fold (k-fold by video: animals of
    one recording always share a fold). Videos with the behaviour are spread over the folds first, so
    every training set sees it when at least two videos have it."""
    fold = assign_folds(examples, settings.folds)
    k = int(fold.max()) + 1
    probs: list[np.ndarray | None] = [None] * len(examples)
    for f in range(k):
        train = [ex for ex, g in zip(examples, fold, strict=True) if g != f]
        model = fit_trees(train, columns, settings)
        for i in np.flatnonzero(fold == f):
            ft = examples[i].features
            p = np.full(len(ft.time_s), np.nan)
            p[ft.known] = model.proba(_matrix(ft, columns)[ft.known])
            probs[i] = p
    return probs  # type: ignore[return-value]


def assign_folds(examples: list[Example], folds: int) -> np.ndarray:
    groups = list(dict.fromkeys(ex.group or str(i) for i, ex in enumerate(examples)))
    if len(groups) < 2:
        raise ValueError("training needs the behaviour scored on at least two videos (one is held out to check)")
    k = max(2, min(folds, len(groups)))
    has = {g: False for g in groups}
    for i, ex in enumerate(examples):
        has[ex.group or str(i)] |= bool((ex.flags & ex.labelled).any())
    order = [g for g in groups if has[g]] + [g for g in groups if not has[g]]
    of_group = {g: j % k for j, g in enumerate(order)}
    return np.array([of_group[ex.group or str(i)] for i, ex in enumerate(examples)])


def nested_held_out(probs: list[np.ndarray], examples: list[Example], fold: np.ndarray
                    ) -> tuple[list[Smoothing], float]:
    """The smoothing for each fold chosen on the other folds only, and the mean kappa it gives on the
    fold: choosing the smoothing on the very videos it is judged on would flatter the card."""
    chosen: list[Smoothing] = [Smoothing()] * len(examples)
    ks = []
    for f in sorted(set(fold.tolist())):
        others = [i for i in range(len(examples)) if fold[i] != f]
        s, _ = choose_smoothing([probs[i] for i in others], [examples[i] for i in others])
        for i in np.flatnonzero(fold == f):
            chosen[i] = s
            ex = examples[i]
            k = moment_kappa(ex.flags, smooth_flags(ex.features.time_s, probs[i], ex.features.known, s), ex.labelled)
            if np.isfinite(k):
                ks.append(k)
    return chosen, float(np.mean(ks)) if ks else math.nan


def train(examples: list[Example], behaviour: str, settings: TrainSettings | None = None) -> BehaviourClassifier:
    """Train on every example, after choosing the smoothing and measuring agreement on held-out videos.
    Needs at least two videos."""
    settings = settings or TrainSettings()
    if len(examples) < 2:
        raise ValueError("training needs the behaviour scored on at least two videos (one is held out to check)")
    columns = columns_for(examples[0].features, settings.use_setup_features)
    # a feature never known in the scored videos (an outline measure on imported points) teaches nothing
    columns = [c for c in columns if any(np.isfinite(_matrix(ex.features, [c])).any() for ex in examples)]
    probs = held_out_probabilities(examples, columns, settings)
    smoothing, _ = choose_smoothing(probs, examples)  # the one the classifier keeps: chosen on all videos
    fold = assign_folds(examples, settings.folds)
    per_fold, kappa = nested_held_out(probs, examples, fold)  # the card's: smoothing chosen without the video
    per_video = []
    for p, ex, s_f in zip(probs, examples, per_fold, strict=True):
        det = smooth_flags(ex.features.time_s, p, ex.features.known, s_f)
        t = ex.features.time_s
        bouts_person = bouts_from_flags(t, ex.flags & ex.labelled, 0, 0, 1 / RATE_HZ)
        bouts_soft = bouts_from_flags(t, det & ex.labelled, 0, 0, 1 / RATE_HZ)
        per_video.append({"video": ex.name, "kappa": moment_kappa(ex.flags, det, ex.labelled),
                          "seconds_person": sum(b - a for a, b in bouts_person),
                          "seconds_software": sum(b - a for a, b in bouts_soft),
                          "bouts_person": len(bouts_person), "bouts_software": len(bouts_soft)})
    model = fit_trees(examples, columns, settings)
    n_bouts = sum(len(bouts_from_flags(ex.features.time_s, ex.flags & ex.labelled, 0, 0, 1 / RATE_HZ)) for ex in examples)
    card = {"vole_version": __version__, "videos": [ex.name for ex in examples], "labelled_bouts": n_bouts,
            "labelled_seconds": float(sum((ex.flags & ex.labelled).sum() for ex in examples) / RATE_HZ),
            "settings": asdict(settings), "held_out": {"mean_kappa": kappa, "folds": int(fold.max()) + 1, "smoothing_nested": True,
                                                       "per_video": per_video}}
    return BehaviourClassifier(behaviour, columns, model, smoothing, examples[0].features.version,
                               list(examples[0].features.tiers), card)
