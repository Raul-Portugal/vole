"""The session's part for behaviours (milestone "Behaviour", `docs/PHENOTYPING.md` 4.7).

A mixin of :class:`vole.app.session.Session`: it owns a :class:`vole.behaviour.workspace.Workspace`
and gives it each finished video's tracks (corrections applied), arena and analysis window. Every
change emits ``changed("behaviours")``. Training is slow (seconds to minutes): the screen calls
:meth:`train_behaviour` from a thread and then :meth:`detect_behaviours`.

Behaviours belong to *subjects*: a video with one animal, or each animal of a video where two to four
share the arena (key ``"<video path>::<animal index>"``). With exactly two, a classifier also sees the
other animal (`vole.behaviour.features`, ``:other``), and a behaviour is written as directed towards
the other animal. Not for compartment tests (tail suspension, forced swim, freezing).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vole.behaviour.workspace import RULES, RuleInfo, Workspace, rules_for
from vole.scoring import Behaviour, ScoringScheme
from vole.tracks import IntervalLayer


class BehavioursMixin:
    behaviours: Workspace

    # ------------------------------------------------------------------ availability
    def behaviours_problem(self) -> str | None:
        """Why behaviours cannot be found for this study, in words; None when they can."""
        if self.has_compartments:  # type: ignore[attr-defined]
            return ("Behaviours are found for one animal moving in an arena; this test has animals in separate "
                    "compartments, where immobility is the measure.")
        if not self.done_results():  # type: ignore[attr-defined]
            return "Run the analysis first: behaviours are found from the tracking."
        return None

    def behaviour_pose_hint(self) -> str:
        """Advice to run the pose model first, when the finished videos have no pose points (empty otherwise)."""
        done = self.done_results()  # type: ignore[attr-defined]
        if not done or all("left_ear" in (r.shown_tracks.keypoints if r.shown_tracks is not None else [])
                           for _, r in done):
            return ""
        return ("For behaviours of the head (head dips, rearing), add the general mouse pose model on the Run step "
                "and run again: on videos from another lab it brought head dips from kappa 0.66 to 0.77 against "
                "people (people agreed with each other at 0.76) and supported rearing from 0.85 to 0.87. It did not "
                "help grooming.")

    def behaviour_rules(self) -> list[RuleInfo]:
        return rules_for(self.arena_kind)  # type: ignore[attr-defined]

    # ------------------------------------------------------------------ what is found
    def add_behaviour_rule(self, rule_id: str) -> None:
        self.behaviours.add_rule(rule_id)
        self.changed.emit("behaviours")  # type: ignore[attr-defined]

    def add_behaviour_file(self, path: str | Path) -> None:
        self.behaviours.add_classifier_file(path)
        self.changed.emit("behaviours")  # type: ignore[attr-defined]

    def add_behaviour_to_train(self, name: str, key: str = "") -> None:
        self.behaviours.add_behaviour_to_train(name, key)
        self.changed.emit("behaviours")  # type: ignore[attr-defined]

    def remove_behaviour(self, name: str) -> None:
        self.behaviours.remove(name)
        self.changed.emit("behaviours")  # type: ignore[attr-defined]

    def behaviour_words(self, name: str) -> str:
        """Where the behaviour comes from and how well it is known to work, in plain words."""
        s = self.behaviours.source(name)
        if s.kind == "rule":
            info = RULES[s.rule_id]
            return f"Found by a rule, without training: {info.words}. Checked: {info.checked}."
        card = self.behaviours.card_words(name)
        if s.kind == "classifier":
            return (f"Classifier from the file {Path(s.path).name}. {card} That was on the videos it was trained on, "
                    "elsewhere; score one of your own videos to see how it does on yours.")
        return card or "Not trained yet: score it by hand on at least two videos, then train."

    def behaviour_standing(self, name: str) -> str:
        """"agrees", "rough", "poor" or "unknown" (for a colour or an icon)."""
        s = self.behaviours.source(name)
        if s.kind == "rule":
            return RULES[s.rule_id].standing
        clf = self.behaviours.classifiers.get(name)
        if clf is None or s.kind == "classifier":
            return "unknown"
        k = clf.card.get("held_out", {}).get("mean_kappa", 0.0)
        return "agrees" if k >= 0.8 else "rough" if k >= 0.6 else "poor"

    # ------------------------------------------------------------------ inputs
    @staticmethod
    def _split_subject(key: str) -> tuple[str, int]:
        path, _, animal = key.rpartition("::")
        return (path, int(animal)) if path and animal.isdigit() else (key, 0)

    def behaviour_subjects(self) -> list[tuple[str, str]]:
        """(key, name) of every subject with a finished analysis: each video, or each animal of a video
        where animals share the arena."""
        out = []
        for v, r in self.done_results():  # type: ignore[attr-defined]
            tracks = r.shown_tracks
            if self.is_social and tracks is not None and tracks.n_individuals > 1:  # type: ignore[attr-defined]
                names = self.animal_names(str(v.path))  # type: ignore[attr-defined]
                for i in range(tracks.n_individuals):
                    out.append((f"{v.path}::{i}", f"{v.name}, {names[i] if i < len(names) else f'animal {i + 1}'}"))
            else:
                out.append((str(v.path), v.name))
        return out

    def behaviour_video(self, key: str):  # noqa: ANN201 - VideoEntry | None
        """The video a subject belongs to."""
        return self.video(self._split_subject(key)[0])  # type: ignore[attr-defined]

    def behaviour_towards(self, key: str) -> str:
        """For an animal of a pair: the other animal's name (its behaviours are directed at it); else ""."""
        path, i = self._split_subject(key)
        r = self.results.get(path)  # type: ignore[attr-defined]
        if "::" not in key or r is None or r.shown_tracks is None or r.shown_tracks.n_individuals != 2:
            return ""
        names = self.animal_names(path)  # type: ignore[attr-defined]
        return names[1 - i] if len(names) == 2 else f"animal {2 - i}"

    def _behaviour_inputs(self, key: str) -> tuple[Any, Any, tuple[float, float], int] | None:
        path, i = self._split_subject(key)
        r = self.results.get(path)  # type: ignore[attr-defined]
        if r is None or r.analysis is None:
            return None
        return r.shown_tracks, self.arena(path), tuple(r.analysis.result.window_s), i  # type: ignore[attr-defined]

    def behaviour_window(self, key: str) -> tuple[float, float] | None:
        inputs = self._behaviour_inputs(key)
        return inputs[2] if inputs else None

    def behaviour_features(self, key: str):  # noqa: ANN201 - FeatureTable
        tracks, arena, _, i = self._behaviour_inputs(key)
        return self.behaviours.features(key, tracks, arena, i)

    # ------------------------------------------------------------------ scoring by hand
    def behaviour_scheme(self, behaviours: list[str] | None = None) -> ScoringScheme:
        """One key per behaviour (only ``behaviours``, default all); behaviours may overlap (a key turns
        its behaviour on and off)."""
        return ScoringScheme("Behaviours", tuple(Behaviour(s.key, s.behaviour, s.behaviour.capitalize())
                                                 for s in self._scored_sources(behaviours)), exclusive=False)

    def _scored_sources(self, behaviours: list[str] | None):  # noqa: ANN202
        """The sources a scoring covers. Only behaviours the person watched for get a scoring: a
        behaviour nobody looked for must not count as absent (it would teach its classifier wrongly)."""
        if behaviours is None:
            return list(self.behaviours.sources)
        unknown = set(behaviours) - set(self.behaviours.behaviours())
        if unknown:
            raise ValueError(f"no behaviour called {', '.join(sorted(unknown))}")
        return [s for s in self.behaviours.sources if s.behaviour in behaviours]

    def set_behaviour_score(self, key: str, layer: IntervalLayer, scored_until: float,
                            behaviours: list[str] | None = None) -> None:
        """The person's scoring from the scoring window: each behaviour they watched for (``behaviours``,
        default all) counts as scored from the window's start to ``scored_until`` (absent where no key
        was pressed). Other behaviours keep whatever scoring they had."""
        window = self.behaviour_window(key)
        if window is None:
            raise ValueError("this video has no analysis yet")
        stretch = (window[0], min(float(scored_until), window[1]))
        for s in self._scored_sources(behaviours):
            bouts = [(float(a), float(b)) for a, b, lab in zip(layer.start_s, layer.stop_s, layer.label, strict=True)
                     if lab == s.behaviour]
            self.behaviours.set_scoring(key, s.behaviour, bouts, stretch)
        if key in self.behaviours.results:
            self.detect_behaviours([key], emit=False)
        self.changed.emit("behaviours")  # type: ignore[attr-defined]

    def behaviour_scored_stretch(self, key: str, behaviours: list[str] | None = None) -> tuple[float, float] | None:
        """The part of this video scored by hand so far (for ``behaviours``, default any), or None."""
        names = {x.behaviour for x in self._scored_sources(behaviours)}
        stretches = [sc.stretch for b, sc in self.behaviours.scorings.get(key, {}).items() if b in names]
        if not stretches:
            return None
        return min(a for a, _ in stretches), max(b for _, b in stretches)

    def behaviour_scoring_start(self, key: str, wanted_s: float | None = None,
                                behaviours: list[str] | None = None) -> float:
        """Where scoring by hand should start so that what is scored stays one stretch: on a video not
        scored yet, ``wanted_s`` (default the window's start); on a video already scored, the end of what
        is scored (scoring there continues it, see :meth:`continue_behaviour_score`)."""
        window = self.behaviour_window(key)
        if window is None:
            raise ValueError("this video has no analysis yet")
        done = self.behaviour_scored_stretch(key, behaviours)
        if done is not None:
            return done[1]
        return min(max(float(wanted_s), window[0]), window[1]) if wanted_s is not None else window[0]

    def continue_behaviour_score(self, key: str, layer: IntervalLayer, scored_from: float,
                                 scored_until: float, behaviours: list[str] | None = None) -> None:
        """The person scored from ``scored_from`` to ``scored_until`` (from :meth:`behaviour_scoring_start`).
        Where that joins what was scored before on this video, the two become one stretch and the earlier
        bouts are kept; otherwise this scoring replaces the earlier one."""
        window = self.behaviour_window(key)
        if window is None:
            raise ValueError("this video has no analysis yet")
        t0, t1 = max(float(scored_from), window[0]), min(float(scored_until), window[1])
        if t1 <= t0:
            return
        for s in self._scored_sources(behaviours):
            new = [(max(float(a), t0), min(float(b), t1)) for a, b, lab in
                   zip(layer.start_s, layer.stop_s, layer.label, strict=True) if lab == s.behaviour]
            new = [(a, b) for a, b in new if b > a]
            old = self.behaviours.scorings.get(key, {}).get(s.behaviour)
            if old is not None and old.stretch[0] <= t0 <= old.stretch[1] + 1e-6:
                kept = [(a, min(b, t0)) for a, b in old.bouts if a < t0]
                self.behaviours.set_scoring(key, s.behaviour, kept + new, (old.stretch[0], max(old.stretch[1], t1)))
            else:
                self.behaviours.set_scoring(key, s.behaviour, new, (t0, t1))
        if key in self.behaviours.results:
            self.detect_behaviours([key], emit=False)
        self.changed.emit("behaviours")  # type: ignore[attr-defined]

    def behaviour_scored_videos(self, name: str) -> list[str]:
        return self.behaviours.scored_videos(name)

    # ------------------------------------------------------------------ training
    def behaviour_training_problem(self, name: str) -> str | None:
        return self.behaviours.training_problem(name)

    def train_behaviour(self, name: str) -> str:
        """Blocking: call from a thread. Returns the card in words."""
        self.behaviours.train(name, self.behaviour_features)
        return self.behaviours.card_words(name)

    def behaviour_trained(self, name: str) -> None:
        """After :meth:`train_behaviour` finished in a thread: find it again everywhere, tell the screens."""
        self.detect_behaviours(emit=False)
        self.changed.emit("behaviours")  # type: ignore[attr-defined]

    def save_behaviour_classifier(self, name: str, path: str | Path) -> str:
        clf = self.behaviours.classifiers.get(name)
        if clf is None:
            raise ValueError(f"{name} has no classifier to save")
        return clf.save(path)

    def behaviour_suggestions(self, name: str, n: int = 5) -> list[tuple[str, float, float]]:
        keys = [k for k, _ in self._behaviour_keys()]
        for k in keys:
            self.behaviour_features(k)
        return self.behaviours.suggestions(name, keys, n)

    # ------------------------------------------------------------------ results
    def _behaviour_keys(self) -> list[tuple[str, str]]:
        return self.behaviour_subjects()

    def detect_behaviours(self, keys: list[str] | None = None, emit: bool = True) -> None:
        """Find every behaviour on these videos (default: all finished ones). About a second per video."""
        for key in keys or [k for k, _ in self._behaviour_keys()]:
            inputs = self._behaviour_inputs(key)
            if inputs is not None:
                self.behaviours.detect(key, *inputs)
        if emit:
            self.changed.emit("behaviours")  # type: ignore[attr-defined]

    def behaviour_result(self, key: str) -> dict[str, dict]:
        return self.behaviours.results.get(key, {})

    def behaviour_strips(self, key: str) -> dict[str, dict]:
        """Per behaviour, for drawing on a timeline: the software's bouts, the person's (or None) and
        the stretch the person scored."""
        out = {}
        for s in self.behaviours.sources:
            res = self.behaviour_result(key).get(s.behaviour, {})
            sc = self.behaviours.scorings.get(key, {}).get(s.behaviour)
            out[s.behaviour] = {"software": res.get("bouts"), "error": res.get("error"),
                                "person": sc.bouts if sc else None, "stretch": sc.stretch if sc else None}
        return out

    # ------------------------------------------------------------------ bouts checked by eye
    def _checks(self) -> dict[str, dict[str, dict[str, bool]]]:
        if not hasattr(self, "behaviour_checks"):
            self.behaviour_checks = {}
        return self.behaviour_checks

    def bout_checks(self, key: str, name: str) -> dict[str, bool]:
        """The software's bouts of one behaviour the person looked at: start (s, 3 decimals) -> agreed."""
        return self._checks().get(key, {}).get(name, {})

    def set_bout_check(self, key: str, name: str, start_s: float, agree: bool | None) -> None:
        """The person's verdict on one bout found by the software (None: take it back)."""
        per = self._checks().setdefault(key, {}).setdefault(name, {})
        k = f"{float(start_s):.3f}"
        if agree is None:
            per.pop(k, None)
        else:
            per[k] = bool(agree)
        self.changed.emit("behaviour_checks")  # type: ignore[attr-defined]

    def bout_check_words(self, key: str, name: str) -> str:
        checks = self.bout_checks(key, name)
        bouts = (self.behaviour_strips(key).get(name) or {}).get("software") or []
        if not checks:
            return (f"Step through the {len(bouts)} bout{'s' if len(bouts) != 1 else ''} found and say whether each is "
                    "the behaviour: the share you agree with tells how far to trust it." if bouts else "")
        yes = sum(checks.values())
        return (f"You looked at {len(checks)} of {len(bouts)} bouts: {yes} {'is' if yes == 1 else 'are'} {name}, "
                f"{len(checks) - yes} not ({100 * yes / len(checks):.0f}% agreed). Bouts the software missed are "
                "found only by scoring by hand.")

    def all_bout_checks(self) -> dict[str, dict[str, dict[str, bool]]]:
        return self._checks()

    # ------------------------------------------------------------------ names given to patterns
    def pattern_names(self) -> dict[int, str]:
        if not hasattr(self, "_pattern_names"):
            self._pattern_names: dict[int, str] = {}
        return self._pattern_names

    def set_pattern_name(self, pattern: int, name: str) -> None:
        """The person's name for a pattern (1-based number), from watching its examples ("" clears it)."""
        names = self.pattern_names()
        if name.strip():
            names[int(pattern)] = name.strip()
        else:
            names.pop(int(pattern), None)
        self.changed.emit("behaviour_checks")  # type: ignore[attr-defined]

    def behaviour_comparison_words(self, key: str, name: str) -> str:
        return self.behaviours.comparison_words(key, name)

    def behaviour_rows(self) -> list[dict]:
        """A row per subject and behaviour; for animals sharing an arena also the animal, whom its behaviour
        was directed at (a pair), and a warning while contacts are unchecked (names may be exchanged)."""
        names = dict(self.behaviour_subjects())
        rows = self.behaviours.rows(names)
        by_name = {v: k for k, v in names.items()}
        for row in rows:
            key = by_name.get(row["video"], row["video"])
            if "::" in key:
                path, i = self._split_subject(key)
                animals = self.animal_names(path)  # type: ignore[attr-defined]
                row["animal"] = animals[i] if i < len(animals) else f"animal {i + 1}"
                row["towards"] = self.behaviour_towards(key)
                left = self.contacts_to_check(path)  # type: ignore[attr-defined]
                if left:
                    row["note"] = (row.get("note", "") + f" names not checked at {left} contacts").strip()
        return rows

    def behaviour_methods(self) -> list[str]:
        out = self.behaviours.methods_sentences()
        res = getattr(self, "discovery", None)
        if res is not None:
            s, st = res.settings, res.stability
            out.append(
                f"Recurring patterns of movement were found without labels (exploratory): posture and movement "
                f"features ({', '.join(res.features)}), averaged over {s['smooth_s']} s at {s['rate_hz']:g} per second, "
                f"z-scored and reduced to {st['components']} principal components, were modelled by a hidden Markov "
                f"model with {s['n_patterns']} Gaussian states and extra self-transition weight (stickiness "
                f"{s['stickiness']}), fitted {s['n_runs']} times from different starts; the most likely fit was kept "
                f"(agreement between fits: adjusted Rand index {st.get('agreement_between_runs_ari_mean')}; "
                f"{st['n_stable']} patterns recurred in most fits). Groups were compared animal by animal with "
                f"permutation tests and Benjamini-Hochberg correction.")
        return out

    # ------------------------------------------------------------------ discovery without labels
    def discovery_groups(self) -> dict[str, str]:
        """Subject -> group, from the groups typed on the Videos step (subjects without a group left out)."""
        out = {}
        for key, _ in self.behaviour_subjects():
            path, i = self._split_subject(key)
            if "::" in key:
                groups = self.animal_groups(path)  # type: ignore[attr-defined]
                g = groups[i] if i < len(groups) else ""
            else:
                v = self.video(path)  # type: ignore[attr-defined]
                g = v.group if v is not None else ""
            if g:
                out[key] = g
        return out

    def run_discovery(self, n_patterns: int = 20, n_runs: int = 5, progress=None) -> None:  # noqa: ANN001
        """Blocking (a minute or more): call from a thread. Finds patterns over every subject's analysis
        window, and compares the groups when at least two have two or more animals."""
        from vole.behaviour.discover import DiscoverSettings, compare_groups, discover_patterns

        subjects = {}
        for key, _ in self.behaviour_subjects():
            tracks, arena, window, i = self._behaviour_inputs(key)
            subjects[key] = (tracks, arena, i)
        settings = DiscoverSettings(n_patterns=int(n_patterns), n_runs=int(n_runs))
        self.discovery = discover_patterns(subjects, settings, progress)
        groups = self.discovery_groups()
        sizes: dict[str, int] = {}
        for g in groups.values():
            sizes[g] = sizes.get(g, 0) + 1
        usable = {k: g for k, g in groups.items() if sizes[g] >= 2}
        self.discovery_comparison = (compare_groups(self.discovery, usable, permutations=2000)
                                     if len(set(usable.values())) >= 2 else None)

    def discovery_done(self) -> None:
        self.changed.emit("behaviours")  # type: ignore[attr-defined]

    def discovery_words(self) -> str:
        res = getattr(self, "discovery", None)
        if res is None:
            return ("Finds recurring patterns of posture and movement without any scoring, over all videos together. "
                    "Exploratory: patterns are numbered, not named, and are best read with their example moments.")
        st = res.stability
        ari = st.get("agreement_between_runs_ari_mean")
        return (f"{res.n_patterns} patterns over {len(res.subjects)} recordings ({st['moments']} moments). Fitted "
                f"{st['runs']} times from different starts: the fits agreed with adjusted Rand index "
                f"{ari if ari is not None else '-'} (1 = the same patterns every time, 0 = chance), and "
                f"{st['n_stable']} of the {res.n_patterns} patterns came back in most fits. Read only the stable ones.")

    def discovery_table(self) -> list[dict]:
        from vole.behaviour.discover import pattern_table

        res = getattr(self, "discovery", None)
        return pattern_table(res) if res is not None else []

    def discovery_comparison_words(self) -> str:
        c = getattr(self, "discovery_comparison", None)
        if getattr(self, "discovery", None) is None:
            return ""
        if c is None:
            return ("No groups to compare: give the videos (or animals) a group on the Videos step, at least two "
                    "per group.")
        groups = ", ".join(f"{g} ({n})" for g, n in c["groups"].items())
        hits = [p for p in c["patterns"] if p["q"] < 0.05]
        text = (f"Groups {groups}. Overall, the transitions between patterns differ between the groups with "
                f"p = {c['overall']['p']:.3g} (animals shuffled between groups {c['permutations']} times). ")
        text += (f"Patterns whose share of time differs after correcting for {len(c['patterns'])} patterns: "
                 + ", ".join(str(p["pattern"]) for p in hits) + "." if hits else
                 "No single pattern's share of time differs after correction.")
        if c["warning"]:
            text += " " + c["warning"]
        return text

    def write_behaviour_files_in(self, folder: str | Path) -> list[Path]:
        """:meth:`write_behaviour_files` into ``folder``, made only when there is something to write."""
        if not ((self.behaviours.sources and self.behaviours.results) or getattr(self, "discovery", None) is not None):
            return []
        Path(folder).mkdir(parents=True, exist_ok=True)
        return self.write_behaviour_files(folder)

    def write_behaviour_files(self, folder: str | Path) -> list[Path]:
        """``behaviours.csv`` (a row per video and behaviour) and ``behaviour_bouts.csv`` (a row per bout)."""
        from vole.export import write_behaviour_bouts_csv, write_behaviour_csv

        folder = Path(folder)
        names = dict(self.behaviour_subjects())
        out = []
        if self.behaviours.sources and self.behaviours.results:
            out += [write_behaviour_csv(folder / "behaviours.csv", self.behaviour_rows()),
                    write_behaviour_bouts_csv(folder / "behaviour_bouts.csv", self.behaviours.results, names,
                                              checks=self._checks())]
        res = getattr(self, "discovery", None)
        if res is not None:
            import csv

            with (folder / "patterns.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["pattern", "your_name", "share_of_time", "median_bout_s", "stable", "looks_like",
                            *res.features])
                given = self.pattern_names()
                for row in self.discovery_table():
                    w.writerow([row["pattern"], given.get(row["pattern"], ""), row["share"], row["median_bout_s"],
                                row["stable"], row["looks_like"], *[row["means"][f] for f in res.features]])
            groups = self.discovery_groups()
            with (folder / "pattern_use.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["recording", "group", *[f"pattern_{j + 1}" for j in range(res.n_patterns)]])
                for k in res.subjects:
                    w.writerow([names.get(k, k), groups.get(k, ""), *[round(float(u), 5) for u in res.usage(k)]])
            with (folder / "pattern_bouts.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["recording", "pattern", "start_s", "stop_s"])
                for k in res.subjects:
                    for a, b, p in res.bouts(k):
                        w.writerow([names.get(k, k), p + 1, round(a, 3), round(b, 3)])
            out += [folder / "patterns.csv", folder / "pattern_use.csv", folder / "pattern_bouts.csv"]
        return out
