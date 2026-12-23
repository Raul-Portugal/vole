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

import numpy as np

from vole.behaviour.workspace import RULES, RuleInfo, Workspace, rules_for
from vole.scoring import Behaviour, ScoringScheme
from vole.tracks import IntervalLayer

MIN_PER_GROUP = 3  # animals per group before "what separates my groups" compares them

# a discovery feature's plain words when high and when low (z-scored against all moments)
FEATURE_WORDS = {
    "speed": ("moving fast", "still or slow"), "turning": ("turning", "going straight"),
    "length": ("stretched long", "short, hunched"), "width": ("wide", "narrow"),
    "elongation": ("stretched out", "rounded"), "eccentricity": ("elongated outline", "round outline"),
    "length_change": ("lengthening and shortening", "steady length"),
    "area_change": ("outline changing", "outline steady"),
    "nose_to_centre": ("nose far from the body", "nose tucked in"),
    "tail_to_centre": ("tail base far from the body", "tail base close in"),
    "nose_speed_own": ("head moving on its own", "head still"),
    "body_motion": ("body moving in place", "body still"),
    "head_angle": ("head turned to the side", "head in line"), "ear_spread": ("ears wide apart", "ears close"),
}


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
        if self.posture_rows():
            out.append(
                "Posture was measured from the pose points over each analysis window: the bend of the spine (angle "
                "between body centre to neck and tail base to body centre), the nose-neck-centre-tail base line "
                "relative to the animal's median (stretched above 1.1, bunched below 0.85) and the width between the "
                "mid-sides. Stride frequency was estimated without paws, as the peak between 2 and 8 Hz of the power "
                "spectrum of the nose's sideways sway and the fore-aft difference of the hips during straight walking "
                "(faster than 1.5 body lengths per second, turning under 2 rad/s, 1.28-s windows), divided by the same "
                "spectrum at rest; stride length is walking speed over stride frequency.")
        res = getattr(self, "discovery", None)
        if res is not None and res.settings.get("method") == "syllables":
            s, st = res.settings, res.stability
            out.append(
                f"Movement syllables were found without labels (exploratory) with Vole's reimplementation of "
                f"keypoint-MoSeq's model (Weinreb et al., Nature Methods 2024): the pose points "
                f"({', '.join(s['points'])}) on a {s['rate_hz']:g}-per-second grid were centred, turned to the body "
                f"axis, reduced to {st['components']} principal components and smoothed with a Kalman filter that "
                f"weights each point by its confidence; a sticky autoregressive hidden Markov model with at most "
                f"{s['n_patterns']} syllables (stickiness set for a median syllable of about "
                f"{s['target_duration_s']:g} s; {s['median_syllable_s']:.2f} s obtained) was fitted {s['n_runs']} "
                f"times from different starts and the most likely fit kept (agreement of the others with it: "
                f"adjusted Rand index {st.get('agreement_between_runs_ari_mean')}; {st['n_stable']} syllables "
                f"recurred in most fits). Groups were compared animal by animal with permutation tests and "
                f"Benjamini-Hochberg correction.")
        elif res is not None and res.settings.get("pairs"):
            s, st = res.settings, res.stability
            out.append(
                f"Motifs of the pair were found without labels (exploratory; the idea of SBeA and DeepOF): each video's "
                f"two animals were one subject, described by features of the two together ({', '.join(res.features)}; "
                f"for each animal's own or directed feature the lower and the higher of the two, so the animals' names "
                f"do not matter), averaged over {s['smooth_s']} s at {s['rate_hz']:g} per second, z-scored and reduced "
                f"to {st['components']} principal components, and modelled by a hidden Markov model with "
                f"{s['n_patterns']} Gaussian states, fitted {s['n_runs']} times from different starts (agreement "
                f"between fits: adjusted Rand index {st.get('agreement_between_runs_ari_mean')}; {st['n_stable']} motifs "
                f"recurred in most fits). Groups were compared pair by pair with permutation tests and "
                f"Benjamini-Hochberg correction.")
        elif res is not None:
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

    def discovery_method(self) -> str:
        """How the patterns on show were found: "syllables" (movement syllables from pose points), "pairs" (motifs
        of a pair of animals) or "patterns" (windows of posture and movement)."""
        res = getattr(self, "discovery", None)
        if res is not None and res.settings.get("method") == "syllables":
            return "syllables"
        return "pairs" if res is not None and res.settings.get("pairs") else "patterns"

    def pairs_unavailable(self) -> str:
        """Why motifs of the pair cannot be found here, in words; empty when they can (every finished video has
        exactly two animals)."""
        done = self.done_results()  # type: ignore[attr-defined]
        if not done:
            return "Analyse the videos first."
        two = [r for _, r in done if r.shown_tracks is not None and r.shown_tracks.n_individuals == 2]
        if len(two) < len(done):
            return "Motifs of the pair need two animals in every video (a social test with two animals)."
        if len(two) < 2:
            return "Motifs of the pair need at least two videos."
        return ""

    def _pair_groups(self) -> dict[str, str]:
        """Video -> group for motifs of the pair: the video's group, or the group both its animals share."""
        out = {}
        for v, _r in self.done_results():  # type: ignore[attr-defined]
            g = v.group or ""
            if not g:
                gs = {x for x in self.animal_groups(str(v.path)) if x}  # type: ignore[attr-defined]
                g = gs.pop() if len(gs) == 1 else ""
            if g:
                out[str(v.path)] = g
        return out

    def syllables_unavailable(self) -> str:
        """Why movement syllables cannot be found on this study's videos, in words; empty when they can."""
        from vole.behaviour.syllable_patterns import cannot_find_syllables

        tracks = {}
        for key, _ in self.behaviour_subjects():
            inputs = self._behaviour_inputs(key)
            if inputs is not None:
                tracks[key] = inputs[0]
        return cannot_find_syllables(tracks)

    def run_discovery(self, n_patterns: int = 20, n_runs: int = 5, progress=None,  # noqa: ANN001
                      method: str = "patterns") -> None:
        """Blocking (a minute or more; syllables several minutes or more): call from a thread. Finds patterns
        (``method`` "patterns": windows of posture and movement; "syllables": movement syllables from the pose
        points) over every subject's analysis window, and compares the groups when at least two have two or
        more animals."""
        from vole.behaviour.discover import DiscoverSettings, discover_patterns

        subjects = {}
        for key, _ in self.behaviour_subjects():
            tracks, arena, window, i = self._behaviour_inputs(key)
            if method == "pairs":  # one subject per video: the pair
                subjects[self._split_subject(key)[0]] = (tracks, arena, None, window)
            else:
                subjects[key] = (tracks, arena, i, window)
        if method == "pairs":
            why = self.pairs_unavailable()
            if why:
                raise ValueError(why)
            settings = DiscoverSettings(n_patterns=int(n_patterns), n_runs=int(n_runs), pairs=True)
            self.discovery = discover_patterns(subjects, settings, progress)
        elif method == "syllables":
            from vole.behaviour.syllable_patterns import find_syllable_patterns

            self.discovery = find_syllable_patterns(subjects, int(n_patterns), int(n_runs), progress)
        else:
            settings = DiscoverSettings(n_patterns=int(n_patterns), n_runs=int(n_runs))
            self.discovery = discover_patterns(subjects, settings, progress)
        # a new fit numbers its patterns afresh: names given to the old numbers would land on other patterns
        self.pattern_names().clear()
        self._compare_discovered()

    def discovery_done(self) -> None:
        self.changed.emit("behaviours")  # type: ignore[attr-defined]

    def discovery_words(self) -> str:
        res = getattr(self, "discovery", None)
        if res is None:
            return ("Finds recurring patterns of posture and movement without any scoring, over all videos together. "
                    "Exploratory: patterns are numbered, not named, and are best read with their example moments.")
        st = res.stability
        ari = st.get("agreement_between_runs_ari_mean")
        if self.discovery_method() == "pairs":
            return (f"{res.n_patterns} motifs of the pair over {len(res.subjects)} videos ({st['moments']} moments): "
                    f"what the two animals do together (distance, nose to nose, body or tail base, facing, closing "
                    f"speed, each animal's speed), taken for both and sorted so their names do not matter. Fitted "
                    f"{st['runs']} times from different starts: the fits agreed with adjusted Rand index "
                    f"{ari if ari is not None else '-'}, and {st['n_stable']} of the {res.n_patterns} motifs came back "
                    "in most fits. Read only the stable ones, with their example moments.")
        if self.discovery_method() == "syllables":
            return (f"{res.n_patterns} movement syllables over {len(res.subjects)} recordings ({st['moments']} moments; "
                    f"a typical syllable lasts {res.settings.get('median_syllable_s', 0):.2f} s), found from the pose "
                    f"points {', '.join(res.settings.get('points', []))}. Fitted {st['runs']} times from different "
                    f"starts: the other fits agreed with the best with adjusted Rand index "
                    f"{ari if ari is not None else '-'} (1 = the same, 0 = chance), and {st['n_stable']} of the "
                    f"{res.n_patterns} syllables came back in most fits. A syllable is a short movement, not a "
                    "behaviour: read the stable ones with their example moments.")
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
        noun = {"syllables": "syllable", "pairs": "motif"}.get(self.discovery_method(), "pattern")
        text = (f"Groups {groups}. Overall, the transitions between {noun}s differ between the groups with "
                f"p = {c['overall']['p']:.3g} (animals shuffled between groups {c['permutations']} times). ")
        text += (f"{noun.capitalize()}s whose share of time differs after correcting for {len(c['patterns'])} "
                 f"{noun}s: " + ", ".join(str(p["pattern"]) for p in hits) + "." if hits else
                 f"No single {noun}'s share of time differs after correction.")
        if c["warning"]:
            text += " " + c["warning"].replace("pattern", noun)
        return text

    # ------------------------------------------------------------------ patterns on the video (Watch)
    def pattern_label(self, pattern: int) -> str:
        """A pattern's name for the screens: the person's name for it, or "Pattern n" (1-based)."""
        word = {"syllables": "Syllable", "pairs": "Motif"}.get(self.discovery_method(), "Pattern")
        return self.pattern_names().get(int(pattern), f"{word} {int(pattern)}")

    def pattern_lanes(self, key: str) -> list[dict]:
        """For one subject, every discovered pattern's bouts (for a lane under the video): pattern (1-based),
        label, stable or not, bouts [(start, stop)], share of this subject's time. Empty before discovery or
        for a subject it did not use."""
        res = getattr(self, "discovery", None)
        if res is not None and key not in res.subjects and self._split_subject(key)[0] in res.subjects:
            key = self._split_subject(key)[0]  # motifs of the pair: both animals show the pair's lanes
        if res is None or key not in res.subjects:
            return []
        stable = res.stability.get("stable", [True] * res.n_patterns)
        use = res.usage(key)
        by: dict[int, list[tuple[float, float]]] = {j: [] for j in range(res.n_patterns)}
        for a, b, j in res.bouts(key):
            by[j].append((float(a), float(b)))
        return [{"pattern": j + 1, "label": self.pattern_label(j + 1), "stable": bool(stable[j]),
                 "bouts": by[j], "share": float(use[j])} for j in range(res.n_patterns)]

    def pattern_bouts(self, pattern: int, k: int | None = None) -> list[tuple[str, float, float]]:
        """Bouts of one pattern (1-based) across every recording, to step through in the player: the most typical
        first (closest to its usual length, one per recording before a second from the same one), then the
        rest. (subject key, start s, stop s)."""
        from vole.behaviour.discover import pattern_examples

        res = getattr(self, "discovery", None)
        if res is None:
            return []
        total = sum(1 for subj in res.subjects for *_, j in res.bouts(subj) if j == pattern - 1)
        return pattern_examples(res, pattern - 1, k=total if k is None else k, min_s=0.0)

    def pattern_words(self, pattern: int) -> str:
        """What a pattern looks like, in plain words from its most distinctive features (no standard deviations):
        "moving fast, stretched out, nose far from the body"."""
        res = getattr(self, "discovery", None)
        if res is None:
            return ""
        z = res.means[pattern - 1]
        order = [i for i in np.argsort(-np.abs(np.nan_to_num(z))) if np.isfinite(z[i]) and abs(z[i]) >= 0.5][:3]
        bits = []
        for i in order:
            high, low = FEATURE_WORDS.get(res.features[i], (f"more {res.features[i]}", f"less {res.features[i]}"))
            bits.append(high if z[i] > 0 else low)
        return ", ".join(bits) if bits else "close to the animal's usual posture and movement"

    # ------------------------------------------------------------------ what separates the groups
    def comparison_groups(self) -> dict[str, str]:
        """Subject -> group for the Groups step: each video while motifs of the pair are on show (the pair is the
        subject), else each animal (``discovery_groups``)."""
        return self._pair_groups() if self.discovery_method() == "pairs" else self.discovery_groups()

    def comparison_names(self) -> dict[str, str]:
        """Subject -> name for the Groups step (videos by their name while motifs of the pair are on show)."""
        names = dict(self.behaviour_subjects())
        if self.discovery_method() == "pairs":
            names.update({str(v.path): v.name for v, _r in self.done_results()})  # type: ignore[attr-defined]
        return names

    def subject_animal(self, key: str) -> str:
        """Which animal a subject is: the name the user typed for it (the pair's names while motifs of the pair are
        on show), else the subject itself. One animal in several videos is one animal in every statistic."""
        path, i = self._split_subject(key)
        if "::" not in key and self.is_social:  # type: ignore[attr-defined]
            n = len(self.animal_names(path))  # type: ignore[attr-defined]
            typed = [self.typed_animal(path, k) for k in range(n)]  # type: ignore[attr-defined]
            return " + ".join(sorted(typed)) if typed and all(typed) else key
        return self.typed_animal(path, i) or key  # type: ignore[attr-defined]

    def _per_animal_values(self, per: dict[str, float], groups: dict[str, str]) -> dict[tuple[str, str], float]:
        """(animal, group) -> the mean over that animal's subjects (its videos)."""
        out: dict[tuple[str, str], list[float]] = {}
        for k, x in per.items():
            if k in groups:
                out.setdefault((self.subject_animal(k), groups[k]), []).append(x)
        return {a: float(np.mean(xs)) for a, xs in out.items()}

    def _comparison_tag(self) -> tuple:
        """What the group comparisons were made from: the subjects, their groups and animals, their results and the
        patterns on show. A comparison made from anything else is out of date."""
        s: Any = self
        groups = self.comparison_groups()
        return (tuple(sorted((k, g, self.subject_animal(k)) for k, g in groups.items())),
                tuple((v.key, id(r.analysis)) for v, r in s.done_results()),
                id(getattr(self, "discovery", None)), tuple(sorted(self.pattern_names().items())),
                tuple(sorted((k, b, id(r)) for k, per in self.behaviours.results.items() for b, r in per.items())))

    def drop_old_comparisons(self) -> None:
        """Forget a comparison of groups made before the groups, animals, starts, corrections or videos changed: it
        would be shown and exported as if it were of the data on screen."""
        made = self.__dict__.get("_comparison_made")
        if getattr(self, "group_comparison", None) is not None and made is not None and made != self._comparison_tag():
            self.group_comparison = None
        made = self.__dict__.get("_discovery_groups_made")
        if getattr(self, "discovery_comparison", None) is not None and made is not None \
                and made != self._discovery_animals():
            self._compare_discovered()

    def _discovery_animals(self) -> dict[str, tuple[str, str]]:
        """Subject of the discovery -> (animal, group), for the subjects that have a group."""
        res = getattr(self, "discovery", None)
        groups = self._pair_groups() if self.discovery_method() == "pairs" else self.discovery_groups()
        return {k: (self.subject_animal(k), groups[k]) for k in (res.subjects if res is not None else []) if k in groups}

    def _compare_discovered(self) -> None:
        """The patterns compared between the groups, animal by animal (at least two animals per group)."""
        from vole.behaviour.discover import compare_groups

        who = self._discovery_animals()
        self._discovery_groups_made = who
        sizes: dict[str, set[str]] = {}
        for animal, g in who.values():
            sizes.setdefault(g, set()).add(animal)
        usable = {k: g for k, (_a, g) in who.items() if len(sizes[g]) >= 2}
        self.discovery_comparison = (compare_groups(self.discovery, usable, permutations=2000,
                                                    animals={k: who[k][0] for k in usable})
                                     if len(set(usable.values())) >= 2 else None)

    def comparable_groups(self) -> list[str]:
        """The groups (from the Videos step) with at least three animals, in name order (with two animals a group's
        spread, and so an effect size and its interval, means nothing)."""
        sizes: dict[str, set[str]] = {}
        for k, g in self.comparison_groups().items():
            sizes.setdefault(g, set()).add(self.subject_animal(k))
        return sorted(g for g, who in sizes.items() if len(who) >= MIN_PER_GROUP)

    # ------------------------------------------------------------------ posture and gait (D5)
    def posture_of(self, key: str) -> dict | None:
        """Posture and gait of one subject over its analysis window (``vole.behaviour.posture``), or None without the
        pose model's points. Kept until the subject's tracks or window change."""
        from vole.behaviour.posture import posture_measures

        inputs = self._behaviour_inputs(key)
        if inputs is None or inputs[0] is None:
            return None
        tracks, _arena, window, i = inputs
        cache = self.__dict__.setdefault("_posture_cache", {})
        tag = (id(tracks), tuple(window), i)
        if key not in cache or cache[key][0] != tag:
            m = posture_measures(tracks, i, window_s=window)
            cache[key] = (tag, m if m.get("available") else None)
        return cache[key][1]

    def has_posture_points(self) -> bool:
        """True when some finished video has the pose points posture needs (nose, neck, body centre, tail base)."""
        need = {"neck", "tail_base", "nose", "mouse_center"}
        return any(r.shown_tracks is not None and need <= {k.removeprefix("pose_") for k in r.shown_tracks.keypoints}
                   for _, r in self.done_results())  # type: ignore[attr-defined]

    def posture_rows(self) -> list[dict]:
        """A row per subject with pose points: recording, group, and every exported posture and gait value."""
        from vole.behaviour.posture import exported_values

        groups = self.discovery_groups()
        rows = []
        for key, name in self.behaviour_subjects():
            m = self.posture_of(key)
            if m is None:
                continue
            rows.append({"recording": name, "group": groups.get(key, ""), **exported_values(m),
                         "gait_note": m["gait"].get("why", "")})
        return rows

    def group_measures(self, include: tuple[str, ...] = ("patterns", "behaviours", "measures", "posture")
                       ) -> tuple[dict[str, dict[str, float]], dict[str, str], dict[str, str]]:
        """Every per-subject number that can be compared between groups: each discovered pattern's share of time,
        each named behaviour's % of the window, (one animal per video) the test's own measures, and posture and gait
        from the pose points. Returns (measure -> {subject: value}, measure -> kind, measure -> note)."""
        measures: dict[str, dict[str, float]] = {}
        kinds: dict[str, str] = {}
        notes: dict[str, str] = {}
        res = getattr(self, "discovery", None)
        if "patterns" in include and res is not None:
            stable = res.stability.get("stable", [True] * res.n_patterns)
            for j in range(res.n_patterns):
                name = f"{self.pattern_label(j + 1)} (share of time)"
                measures[name] = {k: float(res.usage(k)[j]) for k in res.subjects}
                kinds[name] = "pattern"
                if not stable[j]:
                    notes[name] = "not found again in most fits: read with care"
        if "behaviours" in include:
            for key, per in self.behaviours.results.items():
                for b, r in per.items():
                    m = r.get("measures") or {}
                    v = m.get("percent")
                    if v is not None and np.isfinite(v):
                        measures.setdefault(f"{b} (% of the test)", {})[key] = float(v)
                        kinds[f"{b} (% of the test)"] = "behaviour"
            groups = self.discovery_groups()
            for b in self.behaviours.behaviours():
                learned: dict[str, int] = {}
                for key in groups:
                    if self.behaviours.trained_here(key, b):
                        learned[groups[key]] = learned.get(groups[key], 0) + 1
                if learned:
                    parts = ", ".join(f"{n} in {g}" for g, n in sorted(learned.items()))
                    notes[f"{b} (% of the test)"] = (
                        f"the classifier learned from some of these animals' videos ({parts}): their values are "
                        "fitted to your scoring, not found; a difference between groups may come from that")
        if "measures" in include:
            for v, r in self.done_results():  # type: ignore[attr-defined]
                if r.analysis is None or len(r.analysis.results_by_animal) != 1:
                    continue
                result = r.analysis.result
                for m in result.definition.measures:
                    val = result.values.get(m.id)
                    if m.id in result.texts or val is None or not np.isfinite(val):
                        continue
                    name = f"{m.label} ({m.unit})" if m.unit else m.label
                    measures.setdefault(name, {})[v.key] = float(val)
                    kinds[name] = "measure"
        if "posture" in include:
            from vole.behaviour.posture import EXPORTED, exported_values

            for key in self.discovery_groups():
                m = self.posture_of(key)
                if m is None:
                    continue
                vals = exported_values(m)
                for k, label_, unit, _meaning in EXPORTED:
                    if k == "gait.straight_walking_s" or vals[k] is None:
                        continue
                    name = f"{label_} ({unit})"
                    measures.setdefault(name, {})[key] = vals[k]
                    kinds[name] = "posture"
                    if k.startswith("gait."):
                        notes[name] = "from the side-to-side sway during straight walking; not checked against paws"
        if self.discovery_method() == "pairs":  # the pair is the subject: each animal's own values averaged per video
            for name, per in list(measures.items()):
                by_video: dict[str, list[float]] = {}
                for k, x in per.items():
                    by_video.setdefault(self._split_subject(k)[0], []).append(x)
                measures[name] = {k: float(np.mean(xs)) for k, xs in by_video.items()}
                if kinds.get(name) != "pattern":
                    notes[name] = "; ".join(x for x in (notes.get(name, ""), "mean of the pair's two animals") if x)
        subjects = set(self.comparison_groups())
        out = {}
        for name, per in measures.items():
            per = {k: x for k, x in per.items() if k in subjects}
            if len(per) >= 4 and np.ptp(list(per.values())) > 0:  # a measure the same for everyone tells nothing
                out[name] = per
        return out, kinds, notes

    def compare_two_groups(self, group_a: str, group_b: str,
                           include: tuple[str, ...] = ("patterns", "behaviours", "measures", "posture"),
                           permutations: int = 2000):  # noqa: ANN201 - vole.behaviour.groups.GroupDifferences
        """Rank every comparable measure by how far apart the two groups are (``vole.behaviour.groups``); kept for
        the export. Raises ValueError in words when it cannot be done."""
        from vole.behaviour.groups import group_differences

        measures, kinds, notes = self.group_measures(include)
        if not measures:
            raise ValueError("nothing to compare yet: find behaviours or patterns first, or analyse the videos")
        groups = self.comparison_groups()
        # a measure is used for the animals that have it; animals missing any measure are left out of all, so
        # keep measures most animals have
        wanted = [k for k, g in groups.items() if g in (group_a, group_b)]
        measures = {m: per for m, per in measures.items() if sum(k in per for k in wanted) == len(wanted)}
        if not measures:
            raise ValueError("no measure exists for every animal of the two groups")
        # an animal in several videos counts once, with the mean of its videos
        tag = self._comparison_tag()
        chosen = {k: g for k, g in groups.items() if g in (group_a, group_b)}
        merged = {m: self._per_animal_values(per, chosen) for m, per in measures.items()}
        animals = {(self.subject_animal(k), g): g for k, g in chosen.items()}
        made = group_differences(merged, animals, group_a, group_b, kinds=kinds, notes=notes, permutations=permutations)
        both = sorted({a for a, _ in animals if (a, group_a) in animals and (a, group_b) in animals})
        if both:
            made.warning = (f"{', '.join(both[:5])}{'...' if len(both) > 5 else ''} {'is' if len(both) == 1 else 'are'} in "
                            "both groups. This comparison is for different animals in each group: for the same animals "
                            "tested twice use a paired test on the exported table. " + made.warning)
        self.group_comparison, self._comparison_made = made, tag
        self.changed.emit("behaviours")  # type: ignore[attr-defined]
        return self.group_comparison

    def group_comparison_words(self) -> str:
        from vole.behaviour.groups import words

        c = getattr(self, "group_comparison", None)
        return words(c) + (" " + c.warning if c is not None and c.warning else "") if c is not None else ""

    def subject_group_values(self, row) -> list[tuple[str, str, float]]:  # noqa: ANN001 - groups.Difference
        """(subject label, group, value) for every animal of a compared row: a dot per animal."""
        c = getattr(self, "group_comparison", None)
        if c is None:
            return []
        names = self.comparison_names()
        groups = {k: g for k, g in self.comparison_groups().items() if g in (c.group_a, c.group_b)}
        measures, _, _ = self.group_measures()
        per = self._per_animal_values(measures.get(row.name, {}), groups)
        return [(names.get(a, a), g, v) for (a, g), v in sorted(per.items())]

    def video_labels(self, video_key: str) -> list:  # noqa: ANN201 - list[vole.labelled_video.Label]
        """The named behaviours (the software's bouts) and the discovered patterns of every subject of one video,
        as words to write on a labelled video while they last."""
        from vole.labelled_video import Label

        out = []
        for key, _ in self.behaviour_subjects():
            path, i = self._split_subject(key)
            if path != video_key:
                continue
            animal = i if "::" in key else 0
            for name, strip in self.behaviour_strips(key).items():
                out += [Label(float(a), float(b), name, animal) for a, b in (strip.get("software") or [])]
            for lane in self.pattern_lanes(key):
                out += [Label(a, b, lane["label"], animal) for a, b in lane["bouts"]]
        return out

    def write_behaviour_files_in(self, folder: str | Path) -> list[Path]:
        """:meth:`write_behaviour_files` into ``folder``, made only when there is something to write."""
        if not ((self.behaviours.sources and self.behaviours.results) or getattr(self, "discovery", None) is not None
                or getattr(self, "group_comparison", None) is not None or self.posture_rows()):
            return []
        Path(folder).mkdir(parents=True, exist_ok=True)
        return self.write_behaviour_files(folder)

    def write_behaviour_files(self, folder: str | Path) -> list[Path]:
        """``behaviours.csv`` (a row per video and behaviour) and ``behaviour_bouts.csv`` (a row per bout)."""
        from vole.export import write_behaviour_bouts_csv, write_behaviour_csv

        folder = Path(folder)
        names = dict(self.behaviour_subjects())
        for v, _r in self.done_results():  # type: ignore[attr-defined]
            names.setdefault(str(v.path), v.name)  # motifs of the pair are per video
        out = []
        if self.behaviours.sources and self.behaviours.results:
            out += [write_behaviour_csv(folder / "behaviours.csv", self.behaviour_rows()),
                    write_behaviour_bouts_csv(folder / "behaviour_bouts.csv", self.behaviours.results, names,
                                              checks=self._checks())]
        res = getattr(self, "discovery", None)
        if res is not None:
            import csv

            word = {"syllables": "syllable", "pairs": "motif"}.get(self.discovery_method(), "pattern")
            files = [folder / f"{word}s.csv", folder / f"{word}_use.csv", folder / f"{word}_bouts.csv"]
            with files[0].open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow([word, "your_name", "share_of_time", "median_bout_s", "stable", "looks_like",
                            *res.features])
                given = self.pattern_names()
                for row in self.discovery_table():
                    w.writerow([row["pattern"], given.get(row["pattern"], ""), row["share"], row["median_bout_s"],
                                row["stable"], row["looks_like"], *[row["means"][f] for f in res.features]])
            groups = self._pair_groups() if self.discovery_method() == "pairs" else self.discovery_groups()
            with files[1].open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["recording", "group", *[f"{word}_{j + 1}" for j in range(res.n_patterns)]])
                for k in res.subjects:
                    w.writerow([names.get(k, k), groups.get(k, ""), *[round(float(u), 5) for u in res.usage(k)]])
            with files[2].open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["recording", word, "start_s", "stop_s"])
                for k in res.subjects:
                    for a, b, p in res.bouts(k):
                        w.writerow([names.get(k, k), p + 1, round(a, 3), round(b, 3)])
            out += files
        posture = self.posture_rows()
        if posture:
            import csv

            from vole.behaviour.posture import EXPORTED

            path = folder / "posture_gait.csv"
            with path.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["# posture and gait from the pose points over each video's analysis window; gait from the "
                            "side-to-side sway of nose and hips during straight walking (no paws seen, not checked "
                            "against paws). " + "; ".join(f"{lab} ({unit}): {mean}" for _k, lab, unit, mean in EXPORTED)])
                keys = [k for k, *_ in EXPORTED]
                w.writerow(["recording", "group", *[k.replace("gait.", "") for k in keys], "gait_note"])
                for r in posture:
                    w.writerow([r["recording"], r["group"],
                                *["" if r[k] is None else round(r[k], 4) for k in keys], r["gait_note"]])
            out.append(path)
        c = getattr(self, "group_comparison", None)
        if c is not None:
            import csv

            path = folder / "group_differences.csv"
            with path.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["# B minus A in pooled standard deviations (Hedges' g); interval from resampling animals; "
                            f"p from {c.permutations} shufflings of the group labels; q: Benjamini-Hochberg over every "
                            f"row; above_chance: |g| above {c.chance_max_g:.3f}, the 95th percentile of the largest |g| "
                            "over all rows with the labels shuffled"])
                keys = ["measure", "kind", "mean_a", "mean_b", "n_a", "n_b", "hedges_g", "g_95_low", "g_95_high", "p",
                        "q", "above_chance", "note"]
                w.writerow(["group_a", "group_b", *keys])
                for r in c.rows:
                    row = r.to_row()
                    w.writerow([c.group_a, c.group_b, *[row[k] for k in keys]])
            out.append(path)
        out.append(self._write_behaviour_record(folder / "behaviours_run_record.json"))
        return out

    def _write_behaviour_record(self, path: Path) -> Path:
        """The run record of the behaviour files: the workspace's (rules, classifiers) and per subject the
        video's own record (name, fingerprint) and the analysis window used."""
        import json
        from datetime import UTC, datetime

        rec = self.behaviours.run_record()
        rec["computed_at"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        subjects = []
        for key, name in self.behaviour_subjects():
            path_, _ = self._split_subject(key)
            r = self.results.get(path_)  # type: ignore[attr-defined]
            video = ((r.analysis.record or {}).get("video") if r is not None and r.analysis is not None else None) or {}
            subjects.append({"subject": name, "video": video, "window_s": self.behaviour_window(key)})
        rec["subjects"] = subjects
        res = getattr(self, "discovery", None)
        if res is not None:
            rec["discovery"] = {"settings": res.settings, "features": list(res.features), "stability": res.stability}
        path.write_text(json.dumps(rec, indent=2, default=str), encoding="utf-8")
        return path
