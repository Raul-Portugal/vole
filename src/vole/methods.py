"""A methods paragraph written from the run records of the videos it describes.

Everything in the text is read from the run records, so it states what was actually done:
the software version, how the animal was found, the scale, the analysis window, the rule for
being in a zone, how distance was computed, how much was corrected by hand and what the user's
own check of the tracking found. Where videos were analysed with different settings the text
says so and does not pretend otherwise.

The paragraph is a starting point for the user to edit, not a substitute for reading it.
"""

from __future__ import annotations

from typing import Any

from vole.scoring import MIN_VIDEOS_FOR_AGREEMENT
from vole.validation import RANDOM

SOFTWARE_NAME = "Vole"



def _speck_scaled(params: dict) -> str:
    """How the speck size depends on the picture (scaled by area since session 33)."""
    height = params.get("speck_height")
    return f" (for a picture {height} pixels tall; scaled by area for others)" if height else ""

def _spread(record: dict[str, Any]) -> float:
    """How much the scale differs across the floor in a record's arena (1: not at all, or not known)."""
    if not (record.get("arena") or {}).get("floor"):
        return 1.0
    from vole.arena import Arena

    return Arena.from_dict(record["arena"]).scale_spread()


def _same(records: list[dict[str, Any]], *path: str) -> tuple[bool, Any]:
    """Whether every record has the same value at ``path``, and the first record's value."""
    values = []
    for r in records:
        v: Any = r
        for key in path:
            v = v.get(key) if isinstance(v, dict) else None
        values.append(v)
    return all(v == values[0] for v in values), values[0]


def _range(values: list[float], fmt: str, unit: str = "") -> str:
    lo, hi = min(values), max(values)
    a, b = format(lo, fmt), format(hi, fmt)
    return f"{a}{unit}" if a == b else f"{a}-{b}{unit}"


Y_MAZE_ALTERNATION_WORDS = (
    "Spontaneous alternation was calculated as 100 x alternations / (arm entries - 2), an alternation "
    "being three consecutive entries into three different arms, counted over overlapping sets of three; "
    "a return into the arm just left counted as an entry, and the arm the animal was in when the test "
    "started was not counted as an entry. The percentage was also exported divided by all arm entries, "
    "with returns into the arm just left not counted, and with the start arm counted.")


def _n_videos(n: int) -> str:
    return "the video" if n == 1 else f"each of the {n} videos"


def _note(notes: str, key: str) -> str | None:
    """A ``key=value`` from an arena's notes ("centre_share=0.5; ..."), or None."""
    for part in str(notes).split(";"):
        k, _, v = part.strip().partition("=")
        if k == key and v:
            return v
    return None


def _zone_rule_words(rule: dict[str, Any]) -> str:
    gap = f"{rule.get('max_gap_s', 0):g}"
    if rule.get("point") == "body_share":
        where = (f"The animal was counted as being in a zone when at least "
                 f"{100 * rule.get('body_share', 0.8):.0f}% of its body outline lay inside that zone; "
                 "while it straddled two zones it was counted as still being in the one it came from.")
    else:
        point = str(rule.get("point", "body_centre")).replace("_", " ")
        depth = rule.get("entry_depth_cm", 0) or 0
        if depth > 0:
            where = (f"The animal's zone was decided by its {point} (tail excluded). A change of zone, "
                     f"and so an entry, was counted only once the {point} was at least {depth:g} cm "
                     "beyond the edge of the zone it was leaving, so that an animal resting on a line "
                     "did not generate entries.")
        else:
            where = (f"The animal's zone was decided by its {point} (tail excluded), and an entry was "
                     "counted whenever it crossed a zone line.")
    if rule.get("min_visit_s", 0):
        where += f" Visits shorter than {rule['min_visit_s']:g} s were not counted."
    where += (f" When the animal was not detected for up to {gap} s it was kept in the zone it was in; "
              "longer gaps were reported as time not accounted for and assigned to no zone")
    hidden = rule.get("hidden_zone")
    if hidden:
        where += (f", except that a longer time out of sight was counted as time in the {hidden} compartment "
                  f"when the animal disappeared within {rule.get('hidden_door_cm', 3.0):g} cm of it and "
                  "reappeared there (or the video ended while it was out of sight)")
    return where + "."


def _motion_words(rule: dict[str, Any]) -> str:
    return (f"Distance travelled was the path length of the {str(rule.get('point', 'body_centre')).replace('_', ' ')} "
            f"after averaging positions over {rule.get('smoothing_window_s', 0):g} s and ignoring "
            f"movements smaller than {rule.get('min_step_cm', 0):g} cm, so that tracking jitter was "
            "not counted as locomotion.")


def _citations(records: list[dict[str, Any]]) -> list[str]:
    seen: list[str] = []
    for r in records:
        for m in r.get("assay", {}).get("measures", []):
            c = m.get("citation")
            if c and c not in seen:
                seen.append(c)
    return seen


def _intro(records: list[dict[str, Any]]) -> str:
    same_version, version = _same(records, "version")
    same_rev, rev = _same(records, "code_revision")
    version_words = f"version {version}" if same_version else "several versions (see the run records)"
    if same_version and same_rev and rev and rev != "unknown":
        version_words += f", code revision {rev}"
    return (f"Behaviour was analysed from video with {SOFTWARE_NAME} ({version_words}), an "
            "open-source program for rodent behaviour analysis.")


def _import_words(records: list[dict[str, Any]]) -> list[str]:
    """Points taken from another program's results file: from which, by what choices."""
    imports = [((r.get("tracker") or {}).get("import"), str((r.get("tracker") or {}).get("name", ""))) for r in records]
    imports = [(i, name.partition(":")[2]) for i, name in imports if i]
    if not imports:
        return []
    n = len(records)
    where = "every video" if len(imports) == n else f"{len(imports)} of the {n} videos"
    programs = " and ".join(sorted({p for _, p in imports if p})) or "another program"
    text = (f"In {where} the animal's position was not found by {SOFTWARE_NAME}: it was read from results files of {programs}")
    first = imports[0][0]
    same = all((i.get("mapping"), i.get("min_score")) == (first.get("mapping"), first.get("min_score")) for i, _ in imports)
    if same and first.get("mapping"):
        text += " (" + ", ".join(f"{k.replace('_', ' ')} from its point {v}" for k, v in first["mapping"].items())
        if first.get("min_score") is not None:
            text += f"; points scored under {first['min_score']:g} left out"
        text += ")"
    offsets = sorted({int(i.get("frame_offset") or 0) for i, _ in imports} - {0})
    if offsets:
        text += f", moved by {', '.join(str(o) for o in offsets)} frame{'s' if offsets != [1] else ''} to match the video"
    return [text + ". The model behind those points, its training and its error are to be described from that program."]


def _hand_scoring_words(hand: dict[str, Any] | None, what: str) -> str:
    """What scoring by hand said in this study (``vole.scoring.agreement_across``), or that there was none."""
    if not hand or not hand.get("n_videos"):
        return ""
    n = int(hand["n_videos"])
    parts = []
    for lab, v in hand["labels"].items():
        s = v["seconds"]
        icc = s.get("icc_a1")
        if n >= MIN_VIDEOS_FOR_AGREEMENT and icc is not None and icc == icc:
            parts.append(f"{lab.replace('_', ' ')}: mean difference {s['bias']:+.1f} s, limits of agreement "
                         f"{s['lower']:+.1f} to {s['upper']:+.1f} s, intraclass correlation {icc:.2f}")
        else:
            parts.append(f"{lab.replace('_', ' ')}: " + ", ".join(
                f"{a:.0f} s against {b:.0f} s by hand" for a, b in zip(s["automatic"], s["manual"], strict=True)))
    return f"In this study {n} {what} scored by hand (software minus hand; " + "; ".join(parts) + ")."


def _tail_suspension_text(records: list[dict[str, Any]], hand: dict[str, Any] | None = None) -> str:
    """The methods paragraph for tail-suspension or forced-swim videos: one mouse or several in one
    video, each in its own compartment, each with its own start."""
    n = len(records)
    swim = all((r.get("assay") or {}).get("id") == "forced_swim" for r in records)
    freeze = all((r.get("assay") or {}).get("id") == "freezing" for r in records)
    placed = "put in the water" if swim else "put in the chamber" if freeze else "hung"
    still = "floating (immobile)" if swim else "freezing" if freeze else "immobile"
    parts = [_intro(records)]
    animals = [a for r in records for a in (r.get("animals") or [])]
    counts = sorted({len(r.get("animals") or []) for r in records} - {0})
    per_video = (("1 mouse" if counts[0] == 1 else f"{counts[0]} mice") if len(counts) == 1 else "one or more mice")
    setup = ("Mice were placed in cylinders of water, one in each compartment of the picture, and filmed from above"
             if swim else "Mice were placed in conditioning chambers, one in each compartment of the picture"
             if freeze else "Mice were hung by the tail, one in each compartment, and filmed from the side")
    each = "" if per_video == "1 mouse" else ", each analysed on its own"
    parts.append(f"{setup}; {_n_videos(n)} held {per_video}{each}.")

    same_params, params = _same(records, "tracker", "params")
    _, polarity = _same(records, "tracker", "polarity")
    polarity = polarity or (params.get("polarity") if isinstance(params, dict) else None)
    contrast = {"dark": "darker than", "light": "lighter than"}.get(polarity, "different from")
    if same_params and isinstance(params, dict) and params:
        fraction = params.get("dark_fraction", 0.5)
        share = 100 * fraction if polarity != "light" else 100 * (1 - fraction)
        side = "brightness under" if polarity != "light" else "darkness under"
        text = (f"In every frame the mouse was found in its compartment by comparing the image with the empty "
                f"compartment, estimated from {params.get('background_frames', 120)} frames spread across the "
                f"same video: a pixel belonged to the mouse when it was {contrast} the empty compartment "
                f"({side} {share:.0f}% of the empty compartment's), measured as the largest of the red, "
                f"green and blue values so that coloured tape counted as background. Dark patches under "
                f"{params.get('speck_px', 40)} pixels{_speck_scaled(params)} were ignored, and a compartment where the mouse covered "
                f"less than {100 * params.get('min_area_share', 0.004):.1f}% of its area was recorded as having "
                "no mouse.")
    else:
        text = ("In every frame the mouse was found in its compartment by comparing the image with the empty "
                "compartment, estimated from frames spread across the same video (settings: see the run "
                "records).")
    parts.append(text)
    parts.append("All times were taken from the timestamp stored with each video frame, not from the "
                 "nominal frame rate.")
    same_w, width = _same(records, "video", "width")
    same_h, height = _same(records, "video", "height")
    if same_w and same_h and width and height:
        parts.append(f"Videos were {width} x {height} pixels." if n > 1 else
                     f"The video was {width} x {height} pixels.")
    parts.append("Compartments were placed by hand in a frame of the video; no real length was needed, because "
                 "movement was measured as a share of the mouse's own area.")

    # the rule used, which for tracks made by an older version is not the test's current one
    used = [(r.get("analysis") or {}).get("immobility_rule") or (r.get("assay") or {}).get("immobility_rule")
            for r in records]
    same_rule, rule = all(u == used[0] for u in used), used[0]
    default = _default_rule((records[0].get("assay") or {}).get("id"))
    as_default = bool(same_rule and rule and default and all(
        rule.get(k) == default.get(k) for k in ("signal", "threshold", "smooth_s", "min_bout_s")))
    if same_rule and isinstance(rule, dict) and rule:
        smooth, bout, threshold = rule.get("smooth_s", 1.0), rule.get("min_bout_s", 1.0), rule.get("threshold", 0)
        flow = rule.get("signal") == "flow_residual"
        if flow:
            how = ("the motion inside the mouse between frames about 1/30 s apart: dense optical flow (OpenCV's DIS "
                   "method, at half size, inside the mouse's outline), minus the best rigid move of the whole mouse "
                   "(a shift and a turn, so that " + ("drifting in the water" if swim else "a passive swing")
                   + " does not count), averaged over the mouse and "
                   "divided by its size (the square root of its area); frames repeating the previous one left out")
        elif rule.get("signal") == "changed_share_lagged":
            how = ("the share of the mouse's pixels that changed between frames 0.2 s apart (pixels that belonged "
                   "to the mouse in one frame and not in the other, divided by the larger of the two areas)")
        elif rule.get("signal") == "changed_share_30":
            how = ("the share of the mouse's pixels that changed between frames about 1/30 s apart (consecutive "
                   "frames at 30 frames per second; pixels that belonged to the mouse in one frame and not in the "
                   "other, divided by the larger of the two areas; frames repeating the previous one left out)")
        elif rule.get("signal") == "shape_change":
            how = ("the share of the mouse's pixels that changed between consecutive frames after laying the "
                   "previous outline on the centre of the current one")
        else:
            how = ("the share of the mouse's pixels that changed between consecutive frames (pixels that belonged "
                   "to the mouse in one frame and not in the other, divided by the larger of the two areas)")
        parts.append(f"Movement was {how}, divided by the time between the frames and averaged over {smooth:g} s. "
                     f"A mouse was scored {still} when this was below {threshold:g} "
                     + ("(body sizes per second)" if flow else
                        f"(that is, less than {threshold:g} times its own area per second)")
                     + f"; such stretches shorter than {bout:g} s were counted as movement."
                     + ("" if swim or freeze or flow else " A mouse swinging passively counts as moving by this rule, "
                        "although scorers by hand do not count it."))
    else:
        parts.append("The rule for scoring immobility differed between videos; see the run records.")

    durations = [r["analysis"].get("duration_s") for r in records]
    hold = (params or {}).get("start_hold_s", 5.0) if isinstance(params, dict) else 5.0
    windows = [a["window_s"][1] - a["window_s"][0] for a in animals if a.get("window_s")]
    sources = {a.get("start_source") for a in animals}
    window = (f"Each mouse was scored from the moment it had been {placed}, taken as the first moment from which it "
              f"was in view for {hold:g} s without a break")
    if isinstance(params, dict) and params.get("start_at_release") and not swim and not freeze:
        window += (", or, where a hand or a shelf held it at first, the moment it was let go (its centre dropping by "
                   "at least 0.3 of its size within the first minute while the dark area shrank to under 1/1.2 of "
                   "what it was)")
    if sources and sources != {"found by the software"}:
        window += " (moved by the experimenter where the run records say so)"
    if all(d is not None for d in durations):
        window += f", for {_range([d / 60.0 for d in durations], 'g')} min"
    window += ", so every mouse has its own start"
    if windows and all(d is not None for d in durations) and min(windows) < min(durations) - 0.5:
        window += (f"; where the video ended first the window was shorter ({_range(windows, '.0f')} s long "
                   "for the mice in these videos)")
    parts.append(window + ".")
    later = sorted({m.get("from_s") for r in records for m in (r.get("assay") or {}).get("measures", [])
                    if m.get("from_s")})
    if freeze:
        minutes = sorted({m.get("to_s") for r in records for m in (r.get("assay") or {}).get("measures", [])
                          if m.get("to_s")})
        upto = f" (up to minute {minutes[-1] / 60.0:g})" if minutes else ""
        parts.append(f"Freezing was also reported for each minute of the window{upto}, as a share of that minute.")
    elif later:
        parts.append(f"Time {still} was also reported from {_range([x / 60.0 for x in later], 'g')} min after "
                     "the start of each mouse's window to its end (\"the last 4 minutes\" of a 6-minute test), "
                     "as a share of that part of the window.")

    found = [100 * a["quality"]["found_share"] for a in animals
             if a.get("quality", {}).get("found_share") is not None]
    if found:
        parts.append(f"A mouse was found in {_range(found, '.1f', '%')} of its window.")
    scored = _hand_scoring_words(hand, "mouse was" if hand and hand.get("n_videos") == 1 else "mice were")
    parts.append("The tracking could not be corrected by hand in this version."
                 + (f" {scored}" if scored else " The rule was not checked against scoring by hand in this study."))
    if not as_default:
        parts.append("The rule is not Vole's default for this test, so Vole's published checks of the default do not "
                     "describe it." + ("" if scored else " Score a few of the mice by hand to say how well it does."))
    elif freeze:
        parts.append("Vole's default threshold (0.9) was checked on two "
                     "fear-conditioning videos of another laboratory, each scored by one person (BehaviorDEPOT's demo "
                     "videos, Gabriel et al. 2022): with the threshold chosen on the other video, it agreed with the "
                     "person on 88% and 85% of seconds.")
    elif swim:
        parts.append("Vole's default threshold (0.225 body sizes per second on the motion inside the mouse) was chosen "
                     "on 10 videos of another laboratory scored for floating by four people (Sturman et al. 2020); judged "
                     "on each video with the threshold chosen on the other nine, its floating time was within 10 s of "
                     "the people's mean on average and it agreed with the people's majority on 93.8% of 1-second "
                     "moments (each person agreed with the other three on 89.2%); another set-up (camera, cylinder, "
                     "water, frame rate) may need another threshold.")
    else:
        parts.append("Vole's default (0.30 body sizes per second on the motion inside the mouse) was checked on 16 mice of "
                     "another laboratory scored by one person (iMOSS): with the threshold for each mouse chosen on the "
                     "others, immobile time was 8.2 s from the person's on average. The kind of movement measured had "
                     "been chosen on the same mice, so the error on a new set-up is probably larger; another camera, "
                     "lighting or frame rate may need another threshold.")
    cites = _citations(records)
    if cites:
        parts.append("Measures follow " + "; ".join(cites) + ".")
    return " ".join(parts)


def _finder_words(records: list[dict[str, Any]]) -> list[str]:
    """Sentences for videos where the animal was found by the learned finder, or the band watched for hands was
    narrowed (both chosen by the software, from frames spread across the video)."""
    n = len(records)
    out = []
    learned = [r for r in records if ((r.get("tracker") or {}).get("params") or {}).get("finder") == "learned"]
    if learned:
        where = "every video" if len(learned) == n else f"{len(learned)} of the {n} videos"
        by_user = all(((r.get("tracker") or {}).get("finder") or {}).get("why") == "set by the user" for r in learned)
        why = ("the experimenter chose it" if by_user else
               "the software chose it because, on frames spread across the video, the difference from the apparatus "
               "without the animal showed too little of the animal")
        out.append(
            f"In {where} the animals were found instead by a small neural network trained on pictures in which "
            "people had outlined every mouse (DAMM; Kaul et al. 2024), which gives for each pixel how likely it is "
            f"part of a mouse's body (tail excluded); {why}.")
    narrowed = [r for r in records if (r.get("tracker") or {}).get("band_narrowed")]
    if narrowed:
        where = "every video" if len(narrowed) == n else f"{len(narrowed)} of the {n} videos"
        out.append(
            f"In {where} something appeared just beyond the floor's edge on most of the frames used to learn the "
            "empty apparatus, which the software took to be part of the set-up rather than hands, so only a band "
            "of 0.2 body lengths around the floor was watched for hands reaching in.")
    return out


def _pose_words(records: list[dict[str, Any]]) -> list[str]:
    """The pose model's points, where they came from and where the measures used them (none without a model; the
    paragraph never said a pose model had been used before 2026-12-03)."""
    poses = [(r.get("tracker") or {}).get("pose_model") for r in records]
    poses = [m for m in poses if m]
    if not poses:
        return []
    from vole.pose.general import NAME as GENERAL
    from vole.pose.general import points_in_words

    n = len(records)
    where = "every video" if len(poses) == n else f"{len(poses)} of the {n} videos"
    words = points_in_words(list(poses[0].get("points") or []))
    count, _, listed = words.partition(" on each animal: ")
    if all(m.get("file") == f"{GENERAL}.onnx" for m in poses):
        model = ("Vole's general top-view mouse pose model (a convolutional network trained on labelled frames from "
                 "several laboratories; its card names the data and the error measured on laboratories it never saw)")
    else:
        files = ", ".join(sorted({str(m.get("file")) for m in poses}))
        frames = {m.get("trained_frames") for m in poses} - {None}
        model = f"a pose model trained in Vole ({files}" + (
            f", on {_range([float(f) for f in frames], '.0f')} labelled frames)" if frames else ")")
    text = (f"In {where}, {count} on each animal ({listed}) were found by {model}, run on a square crop around each "
            "animal's tracked body centre in every frame where the animal was found.")
    shares = [100 * float(m["nose_from_model_share"]) for m in poses if m.get("nose_from_model_share") is not None]
    score = {m.get("min_score") for m in poses} - {None}
    if shares and len(score) == 1:
        text += (f" The nose and tail base used by the measures were the model's where its score was at least "
                 f"{score.pop():g} (the nose in {_range(shares, '.1f', '%')} of the frames with the animal found), "
                 "and otherwise those of the outline.")
    return [text]


def _default_rule(assay_id: str | None) -> dict[str, Any] | None:
    """The immobility rule a test comes with."""
    from vole.measures import forced_swim, freezing, tail_suspension

    make = {"tail_suspension": tail_suspension, "forced_swim": forced_swim, "freezing": freezing}.get(assay_id or "")
    return make().immobility_rule.to_dict() if make is not None else None


def methods_text(records: dict[str, Any] | list[dict[str, Any]], hand_scoring: dict[str, Any] | None = None) -> str:
    """A methods paragraph for one or several analysed videos, from their run records. ``hand_scoring`` is the
    study's agreement with scoring by hand (``vole.scoring.agreement_across``), where there is any."""
    if isinstance(records, dict):
        records = [records]
    if not records:
        return ""
    n = len(records)
    if all((r.get("assay") or {}).get("id") in ("tail_suspension", "forced_swim", "freezing") for r in records):
        return _tail_suspension_text(records, hand_scoring)
    parts: list[str] = [_intro(records)]

    same_pol, polarity = _same(records, "tracker", "polarity")
    same_len, length = _same(records, "tracker", "animal_length_cm")
    _, tracker = _same(records, "tracker", "name")
    if tracker == "classical":
        contrast = {"dark": "darker than", "light": "lighter than"}.get(polarity, "different from")
        text = ("In every frame the animal was detected by comparing the image with a model of the "
                "apparatus without the animal, estimated from frames spread across the same video")
        if same_pol:
            text += f" (animal {contrast} the floor"
            text += f"; expected body length {length:g} cm)" if same_len and length else ")"
        text += (". The body centre was computed from the detected outline with the tail excluded. "
                 "Frames in which no plausible animal was present were recorded as not found and "
                 "were not given a position.")
        parts.append(text)
    elif tracker == "classical_multi":
        animals = sorted({int((r.get("tracker") or {}).get("n_animals") or 0) for r in records})
        how_many = f"{animals[0]}" if len(animals) == 1 else "two to four"
        parts.append(
            f"{how_many.capitalize()} animals shared the apparatus. In every frame they were detected by comparing "
            "the image with a model of the apparatus without the animals, estimated from frames spread across the "
            "same video; a detected region holding several touching animals was divided among them around the "
            "positions predicted from their previous movement, and each animal kept its name from frame to frame "
            "by the best overall match of predicted and detected positions. The body centre was computed from each "
            "outline with the tail excluded; animals not visible were recorded as not found. Periods in which two "
            "or more animals touched or passed close enough for their names to be confused were recorded as "
            "contacts; where neither the frame-to-frame match, the animals' movement across the contact nor their "
            "appearance made the names certain, the contact was listed for the experimenter to check.")
        learned = [r.get("learned_identity") for r in records if (r.get("learned_identity") or {}).get("used")]
        if learned:
            parts.append(
                f"In {_n_videos(len(learned)) if len(learned) != n else 'every video'}, what each animal looks like "
                "was learned from the video itself, following the contrastive method of idtracker.ai (Torrents, Costa "
                "and de Polavieja 2025): pictures of each animal alone, aligned to its body, were mapped by a small "
                "neural network trained so that pictures from one stretch between contacts lay close together and "
                "pictures of animals seen at the same moment lay far apart; the pictures were then grouped into one "
                "group per animal. Before deciding anything, these groups had to agree with the contacts the "
                "frame-to-frame match was certain of (which were not used in training). A contact was then decided "
                "by the groups when every stretch entering and leaving it was assigned with a probability of at least "
                "0.99 and lay clearly nearer its own group than any other; where the groups had not also agreed on "
                "stretches known to be one animal at least 20 s apart, they could only confirm names kept, never "
                "exchange them" + (" (in " + _n_videos(sum(1 for r in learned if r.get("mode") == "confirm"))
                                   + " this was the case)" if any(r.get("mode") == "confirm" for r in learned) else "")
                + ".")
        contacts = [r.get("contacts") for r in records if r.get("contacts")]
        if contacts:
            found = sum(c["found"] for c in contacts)
            listed = sum(c["listed"] for c in contacts)
            left = sum(c["still_to_check"] for c in contacts)
            exchanged = sum(c.get("exchanges_made", 0) for c in contacts)
            text = (f"Over {'the video' if n == 1 else f'the {n} videos'} there were {found} contacts, {listed} of "
                    "them listed for checking")
            if not listed:
                text += "."
            elif left:
                text += (f"; {left} listed contact{'s' if left != 1 else ''} had not been checked when these numbers "
                         "were computed, so measures attributed to individual animals may belong to another animal.")
            else:
                text += ("; the experimenter checked every listed contact" + (
                    f" and exchanged the names {exchanged} time{'s' if exchanged != 1 else ''} where the software had "
                    "given them the wrong way round." if exchanged else " and found the names right."))
            parts.append(text)
    if tracker in ("classical", "classical_multi"):
        parts.extend(_finder_words(records))
    parts.extend(_pose_words(records))
    parts.extend(_import_words(records))
    if tracker == "manual":
        parts.append("The position of the animal was marked by hand and filled in on a straight line "
                     "between marked frames.")
    parts.append("All times were taken from the timestamp stored with each video frame, not from the "
                 "nominal frame rate.")

    same_w, width = _same(records, "video", "width")
    same_h, height = _same(records, "video", "height")
    if same_w and same_h and width and height:
        parts.append(f"Videos were {width} x {height} pixels." if n > 1 else
                     f"The video was {width} x {height} pixels.")
    scales = [r["arena"]["px_per_cm"] for r in records if r.get("arena", {}).get("px_per_cm")]
    if len(scales) == n:
        parts.append("Zones were placed by hand on the floor of the apparatus in a frame of the video, "
                     f"and the image was calibrated at {_range(scales, '.2f')} pixels per cm from one "
                     "known dimension of the apparatus.")
        spread = max(_spread(r) for r in records)
        if spread > 1.15:
            parts.append(f"The camera was at a slant (up to {spread:.1f} times as many pixels per cm at one side of the "
                         "floor as at the other); the zones were laid out in perspective, but distances and speeds were "
                         "computed with one mean scale and are approximate.")
    else:
        parts.append("Zones were placed by hand on the floor of the apparatus in a frame of the video. "
                     "The image was not calibrated, so distances are in pixels.")

    same_assay, assay_name = _same(records, "assay", "name")
    durations = [r["analysis"].get("duration_s") for r in records]
    sources = {r["analysis"].get("start_source") for r in records}
    assay_words = f"{assay_name}: the" if same_assay and assay_name else "The"
    if all(d is not None for d in durations):
        window = f"{assay_words} analysis covered {_range([d / 60.0 for d in durations], 'g')} min"
    else:
        window = f"{assay_words} analysis ran to the end of the video"
    if sources == {"found by the software"}:
        window += (" from the start of the test, which the software took as the first moment the animal "
                   "was in the apparatus with nothing else in view.")
    elif sources == {"set by the user"}:
        window += " from the start of the test, which was set by the experimenter."
    elif sources == {"start of the video"}:
        window += " from the first frame of the video."
    else:
        window += (" from the start of the test, found by the software and, where needed, moved by the "
                   "experimenter (the run records say which).")
    covered = [(r["analysis"].get("window_s") or [None, None]) for r in records]
    covered = [(w[1] - w[0]) / 60.0 for w in covered if w[0] is not None and w[1] is not None]
    if (all(d is not None for d in durations) and len(covered) == n
            and any(c < d / 60.0 - 1.0 / 60.0 for c, d in zip(covered, durations, strict=True))):
        window += (" The video ended sooner" if n == 1 else " Videos that ended sooner were analysed to their end") + (
            f": {_range(covered, '.1f')} min were analysed.")
    parts.append(window)

    social = all((r.get("assay") or {}).get("id") == "social_interaction" for r in records)
    same_rule, rule = _same(records, "assay", "zone_rule")
    if social:
        sr = (records[0].get("assay") or {}).get("social_rule") or {}
        parts.append(
            f"Two animals were in contact when their body outlines (tail excluded) were at most "
            f"{sr.get('contact_cm', 1.0):g} cm apart or overlapped; sniffing was scored when an animal's nose was within "
            f"{sr.get('nose_cm', 2.0):g} cm of the other's nose, tail base or body outline; an approach was a contact "
            f"reached within {sr.get('approach_within_s', 3.0):g} s of the body centres being at least "
            f"{sr.get('approach_from_cm', 10.0):g} cm apart, credited to the animal that moved at least twice as far "
            "towards the other. Time in contact, contacts, distance between animals and time apart do not depend on "
            "which animal is which; the measures of each animal do.")
    elif same_rule and rule:
        parts.append(_zone_rule_words(rule))
    else:
        parts.append("The rule for being in a zone differed between videos; see the run records.")
    if all((r.get("assay") or {}).get("id") == "y_maze_alternation" for r in records):
        parts.append(Y_MAZE_ALTERNATION_WORDS)
    if not social and all((r.get("arena") or {}).get("kind") == "open_field" for r in records):
        shares = {_note(r["arena"].get("notes", ""), "centre_share") for r in records}
        if len(shares) == 1 and None not in shares:
            parts.append(f"The centre was the square in the middle of the floor holding "
                         f"{100 * float(shares.pop()):.0f}% of the floor area, laid out on the plane of the floor "
                         "from its four corners in the picture; the rest of the floor was counted as near the walls.")
        else:
            parts.append("The size of the centre differed between videos; see the run records.")
    if all((r.get("arena") or {}).get("kind") == "place_preference" for r in records):
        parts.append(_place_preference_words(records))
    same_motion, motion = _same(records, "assay", "motion_rule")
    if same_motion and motion:
        parts.append(_motion_words(motion))

    found = [100 * r["quality"]["found_share"] for r in records
             if r.get("quality", {}).get("found_share") is not None]
    if found:
        if tracker == "classical_multi":  # the record's quality is the least-found animal's
            who = "The least-found animal" + (f" of each of the {n} videos" if n > 1 else "")
            text = f"{who} had a position in {_range(found, '.1f', '%')} of the analysis window"
        else:
            text = f"The animal had a position in {_range(found, '.1f', '%')} of the analysis window of {_n_videos(n)}"
        doubt = [100 * r["quality"]["doubtful_share"] for r in records
                 if r.get("quality", {}).get("doubtful_share") is not None]
        if doubt:
            text += f"; the software marked {_range(doubt, '.1f', '%')} of it as worth checking"
        parts.append(text + ".")

    corrected = [(r["quality"].get("corrected_frames", 0), r["quality"].get("interpolated_frames", 0),
                  len(r.get("corrections") or [])) for r in records if r.get("quality")]
    n_corrected_videos = sum(1 for _, _, k in corrected if k)
    if n_corrected_videos:
        frames = sum(a + b for a, b, k in corrected if k)
        parts.append(f"Tracking was corrected by hand in {n_corrected_videos} of {n} "
                     f"video{'s' if n != 1 else ''} ({frames} frames in all, each marked as corrected or "
                     "filled in in the exported frame tables; the corrections are listed in the run records).")
    else:
        parts.append("No position was corrected by hand.")

    checked = [r["validation"] for r in records if r.get("validation")]
    checked = [v for v in checked if v[RANDOM]["n_both"]]
    if checked:
        n_frames = sum(v[RANDOM]["n_both"] for v in checked)
        key, unit, fmt = ("error_cm", " cm", ".2f") if all(v[RANDOM]["error_cm"] for v in checked) else (
            "error_px", " pixels", ".1f")
        medians = [v[RANDOM][key]["median"] for v in checked]
        same = sum(v[RANDOM]["zone"]["n_same"] for v in checked)
        compared = sum(v[RANDOM]["zone"]["n_compared"] for v in checked)
        text = (f"Tracking was checked in {len(checked)} of {n} video{'s' if n != 1 else ''} against "
                f"the experimenter's own marks, made without seeing the tracking, on {n_frames} frames "
                f"drawn at random from the analysis window: the median distance between the tracked "
                f"body centre and the mark was {_range(medians, fmt, unit)}")
        if compared:
            text += f", and the two lay in the same zone on {same} of {compared} frames"
        parts.append(text + ". A sample of this size estimates the typical error and cannot exclude "
                     "rare or local failures.")
    else:
        parts.append("The tracking was not checked against marks made by hand.")
    scored = _hand_scoring_words(hand_scoring, "video was" if hand_scoring and hand_scoring.get("n_videos") == 1
                                 else "videos were")
    if scored:
        parts.append(scored)

    cites = _citations(records)
    if cites:
        parts.append("Measures follow " + "; ".join(cites) + ".")
    return " ".join(parts)


def _place_preference_words(records: list[dict[str, Any]]) -> str:
    """How many compartments the box had and how the paired side was given."""
    counts = {_note(r["arena"].get("notes", ""), "compartments") for r in records}
    box = (f"The box was divided into {counts.pop()} compartments along its length, laid out on the plane of "
           "the floor from its four corners in the picture." if len(counts) == 1 and None not in counts
           else "The number of compartments differed between videos; see the run records.")
    sides = [((r["arena"].get("roles") or {}).get("paired") or [None])[0] for r in records]
    given = sum(1 for s in sides if s)
    if given == len(records):
        counts = ", ".join(f"{sides.count(side)} {side}" for side in ("left", "right") if sides.count(side))
        paired = f"The drug-paired side was given for each animal ({counts}, as seen in the picture)."
    elif given:
        paired = (f"The drug-paired side was given for {given} of {len(records)} animals; the others have no "
                  "paired-side measures.")
    else:
        paired = "No drug-paired side was given, so only time in each compartment was measured."
    return f"{box} {paired}"
