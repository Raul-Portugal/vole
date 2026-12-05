"""The Validate step of the compartment tests (tail suspension, forced swim, freezing): score one
mouse at a time by hand as still or moving, see how the software's still and moving compare with
the person's, second by second, and watch the whole video for that mouse with both drawn as strips
and the moments where they differ."""

from __future__ import annotations

import math
import time

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QKeyEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from vole.scoring import IMMOBILE, MIN_VIDEOS_FOR_AGREEMENT, MOBILE

from . import theme
from .page_arena import VideoChooser
from .session import Session, format_duration
from .stretches import MIN_DIFFERENCE_S, WATCH_SPEEDS
from .threads import FrameDecoder
from .widgets import FrameView, Legend, Page, ZoneLanes, card, label, polygon

MOVING = "#E69F00"  # as the Review step draws a moving mouse
NOT_FOUND = "#D55E00"
CROP_MARGIN_PX = 6  # picture pixels around a mouse's compartment


def still_colours() -> dict[str, str]:
    """The colours of still and moving, as on the Review step: still in the accent of the theme."""
    return {IMMOBILE: theme.current().accent, MOBILE: MOVING}


def compartment_view(arena, animal: int, width: int, height: int) -> QRectF | None:  # noqa: ANN001
    """The part of the picture that holds one mouse's compartment (picture pixels), with a small
    margin, inside the picture; None if the arena has no such compartment."""
    polys = list(arena.zones.values()) if arena is not None else []
    if not 0 <= animal < len(polys):
        return None
    poly = np.asarray(polys[animal], float)
    x0, y0 = np.maximum(poly.min(axis=0) - CROP_MARGIN_PX, 0.0)
    x1, y1 = np.minimum(poly.max(axis=0) + CROP_MARGIN_PX, (float(width), float(height)))
    return QRectF(float(x0), float(y0), float(x1 - x0), float(y1 - y0))


def _upper(text: str) -> str:
    return text[:1].upper() + text[1:]


def mouse_comparison_words(comparison: dict, still: str) -> str:
    """One mouse's scoring by hand against the software's, in plain sentences."""
    t0, t1 = comparison["window_s"]
    share, kappa = comparison["agreement_share"], comparison["kappa"]
    if math.isnan(share):
        return "Nothing you scored falls inside this mouse's window, so there is nothing to compare."
    lab = comparison["labels"].get(IMMOBILE, {})
    hand, soft = float(lab.get("manual_s", 0.0)), float(lab.get("automatic_s", 0.0))
    text = (f"Over the {format_duration(t1 - t0)} you scored: {still} {hand:.1f} s by you, {soft:.1f} s by "
            f"the software ({soft - hand:+.1f} s). You and the software agreed on whether the mouse was "
            f"{still} {100 * share:.1f}% of the time")
    text += f" (Cohen's kappa {kappa:.2f})." if not math.isnan(kappa) else "."
    return text


def across_mice_words(agreement: dict | None, still: str) -> str:
    """The agreement across every mouse scored by hand, in plain sentences; empty under two mice."""
    if agreement is None or int(agreement["n_videos"]) < 2:
        return ""
    n = int(agreement["n_videos"])
    lab = agreement["labels"].get(IMMOBILE)
    if n < MIN_VIDEOS_FOR_AGREEMENT or lab is None:
        return (f"{n} mice scored by hand. Agreement across mice (intraclass correlation, limits of agreement) "
                f"needs at least {MIN_VIDEOS_FOR_AGREEMENT} scored mice.")
    s = lab["seconds"]
    text = f"Across the {n} mice you scored, time {still}: "
    text += (f"intraclass correlation {s['icc_a1']:.2f}" if not math.isnan(s["icc_a1"])
             else "intraclass correlation not defined (the values do not vary)")
    text += (f", the software minus you {s['bias']:+.1f} s on average, 95% limits of agreement "
             f"{s['lower']:+.1f} to {s['upper']:+.1f} s.")
    if n < 10:
        text += f" With only {n} mice these figures are rough."
    return text


LIMIT_WORDS = ("This is one person's scoring of the stretch they scored: it shows how the software matches "
               "you there. Score a few mice, from more than one video, before relying on the setting for "
               "your own set-up.")


class TstValidatePage(Page):
    def __init__(self, session: Session) -> None:
        super().__init__("Validate", "Check the software's still and moving against your own eyes, one mouse "
                                     "at a time.", scroll=False)
        self.session = session
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.key: str | None = None
        self._analysis = None  # the analysis on show (a new run or a new threshold replaces it)
        self.decoder: FrameDecoder | None = None
        self.watching = False
        self.timeline = None  # the mouse's ZoneTimeline while watching
        self.shown_frame: int | None = None
        self._wanted: int | None = None
        self._difference_sel: int | None = None
        self.speed = 1.0
        self.playing = False
        self._play_t0 = self._play_wall0 = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(15)
        self._timer.timeout.connect(self._tick)
        self.dialog = None  # the scoring window while it is open

        row = QHBoxLayout()
        row.setSpacing(16)
        left = QVBoxLayout()
        left.setSpacing(8)
        self.view = FrameView()
        self.view.overlays.append(self._draw_overlay)
        left.addWidget(self.view, 1)
        self.view_words = label("", "")
        self.view_words.setTextFormat(Qt.TextFormat.RichText)
        left.addWidget(self.view_words)
        self.hidden_words = label("The software's result for this mouse stays hidden until you choose to watch the "
                                  "whole video, so that it cannot sway your scoring.", "muted")
        left.addWidget(self.hidden_words)
        self.player = QWidget()
        controls = QHBoxLayout(self.player)
        controls.setContentsMargins(0, 0, 0, 0)
        self.play_button = QPushButton("Play")
        self.play_button.setFixedWidth(80)
        self.play_button.setToolTip("Play or pause (Space)")
        self.play_button.clicked.connect(self.toggle_play)
        self.speed_button = QPushButton("1×")
        self.speed_button.setFixedWidth(48)
        self.speed_button.setToolTip("Playing speed")
        self.speed_button.clicked.connect(self.next_speed)
        self.step_back = QPushButton("◀")
        self.step_fwd = QPushButton("▶")
        for b, n in ((self.step_back, -1), (self.step_fwd, 1)):
            b.setFixedWidth(38)
            b.setToolTip("Previous frame (Left)" if n < 0 else "Next frame (Right)")
            b.clicked.connect(lambda _=False, k=n: self.step(k))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self.watch_frame)
        self.time_label = label("", "muted", wrap=False)
        self.time_label.setMinimumWidth(150)
        for w in (self.play_button, self.speed_button, self.step_back, self.step_fwd):
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            controls.addWidget(w)
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.time_label)
        left.addWidget(self.player)
        self.lanes = ZoneLanes()
        self.lanes.seek.connect(self.watch_time)
        self.lanes.setToolTip("Top strip: the software's still and moving for this mouse, paler where it was not "
                              "found. Once you have scored the mouse: your scoring, and in red where the two "
                              "differ. The shaded ends lie outside the mouse's window. Click to go there.")
        left.addWidget(self.lanes)
        self.legend_widget = QWidget()
        self.legend_holder = QVBoxLayout(self.legend_widget)
        self.legend_holder.setContentsMargins(0, 0, 0, 0)
        left.addWidget(self.legend_widget)
        row.addLayout(left, 1)

        side_inner = QWidget()
        side = QVBoxLayout(side_inner)
        side.setContentsMargins(0, 0, 6, 0)
        side.setSpacing(12)
        vids, vl = card(margins=14)
        vl.addWidget(label("Video and mouse", "sectionTitle"))
        self.chooser = VideoChooser()
        self.chooser.combo.currentIndexChanged.connect(lambda _: self._open())
        vl.addWidget(self.chooser)
        self.mouse_combo = QComboBox()
        self.mouse_combo.setToolTip("The mouse to score and to look at")
        self.mouse_combo.currentIndexChanged.connect(lambda _: self._show_mouse())
        vl.addWidget(self.mouse_combo)
        self.mouse_words = label("", "muted")
        vl.addWidget(self.mouse_words)
        side.addWidget(vids)

        side.addWidget(self._score_card())
        side.addWidget(self._watch_card())
        side.addStretch(1)
        self.side_scroll = scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(side_inner)
        scroll.setFixedWidth(340)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        row.addWidget(scroll)
        self.body_layout.addLayout(row, 1)

        self.status = label("", "muted")
        self.bar.addWidget(self.status, 1)
        self.next_button = QPushButton("Continue")
        self.next_button.setObjectName("primary")
        self.bar.addWidget(self.next_button)
        session.changed.connect(self._session_changed)
        self._set_watching(False)

    def _score_card(self) -> QWidget:
        box, sl = card(margins=14)
        sl.addWidget(label("Score this mouse by hand", "sectionTitle"))
        self.score_intro = label("", "")
        sl.addWidget(self.score_intro)
        self.score_advice = label("Do it before watching the software's result, so that it cannot sway you.",
                                  "muted")
        sl.addWidget(self.score_advice)
        self.score_button = QPushButton("Score this mouse by hand")
        self.score_button.clicked.connect(self.score_by_hand)
        sl.addWidget(self.score_button)
        self.score_words = label("", "")
        sl.addWidget(self.score_words)
        self.limit_words = label(LIMIT_WORDS, "muted")
        sl.addWidget(self.limit_words)
        self.forget_button = QPushButton("Forget my scoring of this mouse")
        self.forget_button.clicked.connect(lambda: self.set_score(None))
        sl.addWidget(self.forget_button)
        self.across_words = label("", "")
        sl.addWidget(self.across_words)
        self.suggest_button = QPushButton("Suggest a threshold from my scoring")
        self.suggest_button.setToolTip("Try every threshold and find the one under which the software agrees best "
                                       "with the mice you scored by hand")
        self.suggest_button.clicked.connect(self.suggest_threshold)
        sl.addWidget(self.suggest_button)
        self.suggest_words = label("", "")
        sl.addWidget(self.suggest_words)
        self.use_button = QPushButton("")
        self.use_button.clicked.connect(self.use_suggestion)
        sl.addWidget(self.use_button)
        self.suggestion = None
        return box

    def _watch_card(self) -> QWidget:
        box, wl = card(margins=14)
        wl.addWidget(label("Watch the whole video", "sectionTitle"))
        self.watch_intro = label("Play the video for this mouse with the software's still or moving on every "
                                 "frame, and your own scoring beside it once you have scored the mouse.", "muted")
        wl.addWidget(self.watch_intro)
        self.watch_button = QPushButton("Watch the whole video")
        self.watch_button.clicked.connect(lambda: self.watch(not self.watching))
        wl.addWidget(self.watch_button)
        self.watch_box = QWidget()
        bl = QVBoxLayout(self.watch_box)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(6)
        self.watch_note = label("", "muted")
        bl.addWidget(self.watch_note)
        self.diff_box = QWidget()
        dl = QVBoxLayout(self.diff_box)
        dl.setContentsMargins(0, 6, 0, 0)
        dl.setSpacing(6)
        dl.addWidget(label("You and the software", "sectionTitle"))
        self.diff_words = label("", "")
        dl.addWidget(self.diff_words)
        nav = QHBoxLayout()
        self.prev_diff = QPushButton("‹ Previous")
        self.next_diff = QPushButton("Next ›")
        self.prev_diff.setToolTip("Go to the previous stretch where you and the software disagree (key P)")
        self.next_diff.setToolTip("Go to the next stretch where you and the software disagree (key D)")
        self.prev_diff.clicked.connect(lambda: self.jump_difference(-1))
        self.next_diff.clicked.connect(lambda: self.jump_difference(1))
        nav.addWidget(self.prev_diff)
        nav.addWidget(self.next_diff)
        dl.addLayout(nav)
        skip = label(f"Next and Previous skip differences shorter than {MIN_DIFFERENCE_S:.0f} s.", "muted")
        skip.setToolTip("Short differences are expected: a key is pressed a moment after the mouse starts or "
                        "stops, and the software smooths movement over a short time.")
        dl.addWidget(skip)
        bl.addWidget(self.diff_box)
        wl.addWidget(self.watch_box)
        return box

    # ------------------------------------------------------------------ opening
    def refresh(self) -> None:
        self.chooser.set_items([(v.key, v.name) for v, _ in self.session.done_results()])
        r = self._result()
        if self.chooser.key() != self.key or (r is not None and r.analysis is not self._analysis):
            self._open()
        else:
            self._show_mouse()
        self._fill_legend()
        self._update_bar()
        self.setFocus()

    def _fill_legend(self) -> None:
        """The colour key under the strips (the colours follow the theme; "differ" once scored)."""
        while self.legend_holder.count():
            w = self.legend_holder.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        c = still_colours()
        items = [(c[IMMOBILE], _upper(self.session.assay.still)), (c[MOBILE], "Moving"),
                 (theme.STATE_COLOURS["none"], "Mouse not found")]
        if self.timeline is not None and self.timeline.hand is not None:
            items.append((NOT_FOUND, "You and the software differ"))
        self.legend_holder.addWidget(Legend(items))

    def _session_changed(self, what: str) -> None:
        if not self.isVisible() or self.key is None:
            return
        if what in ("measures", "assay", "subjects", "results"):
            self.refresh()
        elif what == "manual":
            self._show_score()
            self._refresh_timeline()
            self._update_bar()

    def _result(self):  # noqa: ANN202
        return self.session.results.get(self.key) if self.key else None

    def animal(self) -> int:
        return max(self.mouse_combo.currentIndex(), 0)

    def _open(self) -> None:
        key = self.chooser.key()
        entry = self.session.video(key) if key else None
        r = self.session.results.get(key) if key else None
        if entry is None or r is None or r.analysis is None:
            return
        same_video = key == self.key
        self.key, self._analysis = key, r.analysis
        names = [n for n, _ in r.analysis.results_by_animal]
        chosen = self.mouse_combo.currentIndex()
        self.mouse_combo.blockSignals(True)
        self.mouse_combo.clear()
        self.mouse_combo.addItems(names)
        self.mouse_combo.setCurrentIndex(chosen if same_video and 0 <= chosen < len(names) else 0)
        self.mouse_combo.blockSignals(False)
        if not same_video or self.decoder is None:
            self.pause()
            if self.decoder is not None:
                self.decoder.stop()
            self.decoder = FrameDecoder(entry.path, entry.index, self)
            self.decoder.frame_ready.connect(self._show_frame)
            self.decoder.start()
            self.shown_frame = self._wanted = None
            self.view.set_image(None)
            self.slider.blockSignals(True)
            self.slider.setRange(0, entry.index.n_frames - 1)
            self.slider.blockSignals(False)
        self._show_mouse(go_to_start=not same_video)

    def _window(self) -> tuple[float, float] | None:
        r = self._result()
        if r is None or r.analysis is None:
            return None
        by_animal = r.analysis.results_by_animal
        k = self.animal()
        if not 0 <= k < len(by_animal):
            return None
        w = by_animal[k][1].window_s
        return float(w[0]), float(w[1])

    def mouse_name(self) -> str:
        r = self._result()
        k = self.animal()
        if r is None or r.analysis is None or k >= len(r.analysis.results_by_animal):
            return ""
        return r.analysis.results_by_animal[k][0]

    def crop(self) -> QRectF | None:
        """The part of the picture on show: the chosen mouse's compartment."""
        entry = self.session.video(self.key) if self.key else None
        if entry is None:
            return None
        return compartment_view(self.session.arena(self.key), self.animal(), entry.index.width, entry.index.height)

    def _show_mouse(self, go_to_start: bool = True) -> None:
        window = self._window()
        if window is None:
            return
        name = self.mouse_name()
        w0, w1 = window
        still = self.session.assay.still
        self.view.set_view(self.crop())
        self.mouse_words.setText(f"Measured from {format_duration(w0)} to {format_duration(w1)} of the video "
                                 f"({w1 - w0:.0f} s), from the moment {name} was {self.session.assay.placed}. "
                                 "The picture shows only its compartment.")
        key = self.session.immobility_scoring_scheme().behaviours[0].key
        self.score_intro.setText(f"Score a few minutes of {name} by hand, pressing {key} when it is {still} and M "
                                 "when it moves; Vole compares your scoring with its own, second by second.")
        self._show_score()
        self._refresh_timeline()
        if go_to_start or self._wanted is None:  # a moment into the window: the hands are gone
            self._request(self._frame_of(min(w0 + 10.0, (w0 + w1) / 2)))
        else:
            self.view.update()

    # ------------------------------------------------------------------ scoring by hand
    def make_score_dialog(self):  # noqa: ANN201
        """The scoring window on the chosen mouse's compartment, over its window (None if no video
        is on show)."""
        from .score_by_hand import ScoreByHandDialog

        entry = self.session.video(self.key) if self.key else None
        window = self._window()
        if entry is None or window is None:
            return None
        name = self.mouse_name()
        still = self.session.assay.still
        scheme = self.session.immobility_scoring_scheme()
        key = scheme.behaviours[0].key
        dialog = ScoreByHandDialog(
            entry.path, entry.index, window, scheme=scheme, parent=self, colours=still_colours(),
            crop=self.crop(), subject=f"{name}, compartment {self.animal() + 1}, in {entry.name}",
            intro=(f"Play the video and press {key} each time the mouse becomes {still} and M each time it starts "
                   "moving. Your scoring is then compared with the software's, second by second."),
            question=f"Is the mouse {still}?", prompt=f"Press {key} or M to say whether the mouse is {still}")
        dialog.resize(1100, 720)
        return dialog

    def score_by_hand(self) -> None:
        """Open the scoring window for the chosen mouse; keep the scoring if the user finishes."""
        self.pause()
        dialog = self.make_score_dialog()
        if dialog is None:
            return
        self.dialog = dialog  # for tests: the open scoring window
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.layer is not None:
            self.set_score(dialog.layer)
        self.dialog = None
        self.setFocus()

    def set_score(self, layer) -> None:  # noqa: ANN001
        self.suggestion = None  # a suggestion from the scoring before: ask again
        self.suggest_words.setVisible(False)
        self.use_button.setVisible(False)
        if self.key is not None:
            self.session.set_mouse_score(self.key, self.animal(), layer)

    def _show_score(self) -> None:
        r = self._result()
        k = self.animal()
        scored = r is not None and k in r.mouse_scores
        c = r.mouse_comparisons.get(k) if r is not None else None
        still = self.session.assay.still
        self.score_button.setText("Score this mouse again" if scored else "Score this mouse by hand")
        self.score_advice.setVisible(not scored)
        self.forget_button.setVisible(scored)
        self.score_words.setVisible(c is not None)
        self.limit_words.setVisible(c is not None and not self.watching)
        if c is not None:
            self.score_words.setText(mouse_comparison_words(c, still))
        across = across_mice_words(self.session.mouse_score_agreement(), still)
        self.across_words.setText(across)
        self.across_words.setVisible(bool(across))

    def suggest_threshold(self) -> None:
        """Work out the threshold that best matches the user's scoring and say how well it does."""
        from vole.calibration import MIN_SCORED_S, suggestion_words

        self.suggestion = s = self.session.threshold_suggestion()
        if s is None:
            self.suggest_words.setText(f"Not enough to go on: score at least {MIN_SCORED_S:.0f} s of a mouse "
                                       "(the time around each change you mark is left out), on videos analysed "
                                       "with this version.")
        else:
            self.suggest_words.setText(suggestion_words(s, self.session.assay.still))
        self.suggest_words.setVisible(True)
        self.use_button.setText(f"Use {s.threshold:g}" if s is not None else "")
        self.use_button.setVisible(s is not None and s.threshold != s.current)

    def use_suggestion(self) -> None:
        """Measure every video again with the suggested threshold (kept with the study and in the run records)."""
        if self.suggestion is not None:
            self.session.set_immobility(threshold=self.suggestion.threshold)
            self.suggest_words.setText(f"Now using {self.suggestion.threshold:g}; every video was measured again.")
            self.use_button.setVisible(False)

    def _update_bar(self) -> None:
        n = sum(len(r.mouse_scores) for _, r in self.session.done_results())
        self.suggest_button.setVisible(n > 0)
        if n == 0:
            self.suggest_words.setVisible(False)
            self.use_button.setVisible(False)
        self.status.setText("No mouse scored by hand yet. Scoring is optional." if n == 0 else
                            f"{n} mouse scored by hand." if n == 1 else f"{n} mice scored by hand.")

    # ------------------------------------------------------------------ the whole video
    def watch(self, on: bool = True) -> None:
        """Show (or hide) the software's still and moving for the chosen mouse over the whole video."""
        self._set_watching(on)
        self._refresh_timeline()
        self.view.update()
        self.setFocus()

    def _set_watching(self, on: bool) -> None:
        if not on:
            self.pause()
        self.watching = on
        self.watch_button.setText("Hide the software's result" if on else "Watch the whole video")
        for w in (self.player, self.lanes, self.legend_widget, self.watch_box, self.view_words):
            w.setVisible(on)
        for w in (self.hidden_words, self.watch_intro, self.score_intro, self.mouse_words):  # room for the strips' words
            w.setVisible(not on)
        self._show_score()

    def _refresh_timeline(self) -> None:
        self.timeline = self.session.immobility_timeline(self.key, self.animal()) if self.key else None
        self.lanes.set_timeline(self.timeline if self.watching else None, colours=still_colours())
        tl = self.timeline
        scored = tl is not None and tl.hand is not None
        self.diff_box.setVisible(scored)
        if scored:
            every = tl.differences()
            long = tl.differences(MIN_DIFFERENCE_S)
            if tl.scored_s is None:
                self.diff_words.setText("Your scoring does not cover this mouse's window.")
            elif not every:
                self.diff_words.setText("You agree on every frame you scored.")
            else:
                secs = sum(d["stop_s"] - d["start_s"] for d in every)
                n = len(every)
                self.diff_words.setText(
                    f"You disagree in {n} stretch{'es' if n != 1 else ''}, {secs:.1f} s in all; {len(long)} "
                    f"of them last {MIN_DIFFERENCE_S:.0f} s or more. They are red on the bottom strip.")
            self.prev_diff.setEnabled(bool(long))
            self.next_diff.setEnabled(bool(long))
        self.watch_note.setText("Under the video: the software's still and moving, paler where the mouse was not "
                                "found; the shaded ends lie outside its window.")
        self.watch_note.setVisible(not scored)  # once scored, the strips' titles and colour key say it
        self._fill_legend()
        self._update_watch_words()

    def _index(self):  # noqa: ANN202
        entry = self.session.video(self.key) if self.key else None
        return entry.index if entry else None

    def _frame_of(self, t: float) -> int:
        index = self._index()
        return index.frame_at_time(t) if index is not None else 0

    def watch_frame(self, frame: int) -> None:
        index = self._index()
        if index is None:
            return
        frame = min(max(int(frame), 0), index.n_frames - 1)
        if frame != self._wanted:
            self._request(frame)

    def watch_time(self, t: float) -> None:
        self.watch_frame(self._frame_of(t))

    def step(self, n: int) -> None:
        self.pause()
        self.watch_frame((self._wanted or 0) + n)

    def toggle_play(self) -> None:
        if self.playing:
            self.pause()
        else:
            self.play()

    def play(self) -> None:
        index = self._index()
        if index is None or not self.watching:
            return
        self.playing = True
        self._play_t0 = float(index.time_s[self._wanted or 0])
        self._play_wall0 = time.monotonic()
        self.play_button.setText("Pause")
        self._timer.start()

    def pause(self) -> None:
        self.playing = False
        self._timer.stop()
        self.play_button.setText("Play")

    def next_speed(self) -> None:
        i = WATCH_SPEEDS.index(self.speed) if self.speed in WATCH_SPEEDS else 1
        self.speed = WATCH_SPEEDS[(i + 1) % len(WATCH_SPEEDS)]
        self.speed_button.setText(f"{self.speed:g}×")
        if self.playing:
            self.play()  # restart the clock at the new speed from the frame on show

    def _tick(self) -> None:
        index = self._index()
        if index is None or not self.isVisible():
            self.pause()
            return
        t = self._play_t0 + (time.monotonic() - self._play_wall0) * self.speed
        if t >= float(index.time_s[-1]):
            self.watch_frame(index.n_frames - 1)
            self.pause()
            return
        self.watch_frame(index.frame_at_time(t))

    def jump_difference(self, direction: int) -> None:
        """Go to the start of the next (or previous) stretch, at least MIN_DIFFERENCE_S long, where the
        hand scoring and the software disagree."""
        tl = self.timeline
        if tl is None or not self.watching:
            return
        from .stretches import lead_in, step

        self.pause()
        diffs = tl.differences(MIN_DIFFERENCE_S)
        index = self._index()
        here = self._wanted if self._wanted is not None else 0
        now = float(index.time_s[here]) if index is not None and diffs else 0.0
        k = step([d["start_s"] for d in diffs], [d["stop_s"] for d in diffs], self._difference_sel, now, direction)
        if k is None or index is None:
            self.status.setText("No more differences after this point." if direction > 0 else
                                "No differences before this point.")
            return
        self._difference_sel = k
        # a second before the difference begins, so both sides of it are seen
        self.watch_frame(index.frame_at_time(lead_in(diffs[k]["start_s"])))
        self.status.setText(f"Difference {k + 1} of {len(diffs)}, shown from a second before it.")

    def _words_for(self, lab) -> str:  # noqa: ANN001
        return {IMMOBILE: self.session.assay.still, MOBILE: "moving"}.get(lab, "—")

    def state_at(self, frame: int | None) -> tuple[str | None, str | None, bool]:
        """The software's label and the hand's (None where not scored) at a video frame, and whether
        the mouse was found there."""
        tl = self.timeline
        row = tl.row_at(frame) if tl is not None and frame is not None else None
        if row is None:
            return None, None, False
        hand = None
        if tl.hand is not None and tl.scored_s is not None and tl.scored_s[0] <= tl.time_s[row] < tl.scored_s[1]:
            hand = tl.hand[row]
        return tl.software[row], hand, bool(tl.found[row])

    def _update_watch_words(self) -> None:
        index = self._index()
        frame = self.shown_frame
        if index is not None and frame is not None:
            t = float(index.time_s[frame])
            self.time_label.setText(f"{format_duration(t)} / {format_duration(index.timing().duration_s)}")
            self.lanes.set_position(t)
        tl = self.timeline
        if not self.watching or tl is None or frame is None:
            return
        row = tl.row_at(frame)
        name = self.mouse_name()
        if row is None:
            self.view_words.setText(f"{name}   ·   this frame was not analysed")
            return
        soft, hand, found = self.state_at(frame)
        if not tl.window_s[0] <= tl.time_s[row] < tl.window_s[1]:
            self.view_words.setText(f"{name}   ·   outside its window: this moment does not count")
            return
        words = f"{name}   ·   Software: <b>{self._words_for(soft) if found else 'not found'}</b>"
        if tl.hand is not None:
            if tl.scored_s is not None and tl.scored_s[0] <= tl.time_s[row] < tl.scored_s[1]:
                words += f"   ·   You: <b>{self._words_for(hand)}</b>"
                words += (f'   ·   <b style="color:{NOT_FOUND};">different</b>' if hand != soft
                          else "   ·   the same")
            else:
                words += "   ·   You: not scored here"
        self.view_words.setText(words)

    def _request(self, frame: int) -> None:
        self._wanted = frame
        if self.decoder is not None:
            self.decoder.request(frame)
        self.view.update()

    def _show_frame(self, frame: int, image: QImage) -> None:
        self.shown_frame = frame
        self.view.set_image(image)
        self.slider.blockSignals(True)
        self.slider.setValue(frame)
        self.slider.blockSignals(False)
        self._update_watch_words()

    def _draw_overlay(self, p: QPainter, s: float) -> None:
        """While watching: the chosen mouse's compartment outlined in the colour of its state."""
        arena = self.session.arena(self.key)
        if not self.watching or arena is None:
            return
        polys = list(arena.zones.values())
        k = self.animal()
        if not 0 <= k < len(polys):
            return
        soft, _, found = self.state_at(self.shown_frame)
        colour = still_colours().get(soft, theme.STATE_COLOURS["none"]) if found else theme.STATE_COLOURS["none"]
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(colour), 3.0 / s))
        p.drawPolygon(polygon(polys[k]))

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if self.watching and key == Qt.Key.Key_Space:
            self.toggle_play()
        elif self.watching and key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            self.step(-1 if key == Qt.Key.Key_Left else 1)
        elif self.watching and key in (Qt.Key.Key_D, Qt.Key.Key_P):
            self.jump_difference(1 if key == Qt.Key.Key_D else -1)
        else:
            super().keyPressEvent(event)

    def hideEvent(self, event) -> None:  # noqa: ANN001
        self.pause()
        super().hideEvent(event)

    def shutdown(self) -> None:
        self.pause()
        if self.decoder is not None:
            self.decoder.stop()
            self.decoder = None
            self.key = None
            self._analysis = None
