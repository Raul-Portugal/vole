"""Tail suspension (and the other compartment tests): the Review step (the other steps have a
compartment form inside their own page; Validate is ``page_tst_validate``). Review shows, for each
mouse of a video, when it was found, when it was immobile, its analysis window and how much it
moved; there are no corrections in this version."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from vole.measures.immobility import BORDER_SHARE, borderline, signal_words

from . import theme
from .page_arena import VideoChooser
from .session import Session, format_duration
from .threads import FrameDecoder
from .widgets import FrameView, Legend, Page, card, label, polygon, qcolor

NO_CORRECTIONS = ("Fixing the tracking by hand is not part of this version. If a mouse is not found or the "
                  "outline is wrong, change the compartments or the colour choice and run again.")
FOUND = "#3A9E7A"
LOST = "#D55E00"
THRESHOLD = "#E69F00"


def plain_warnings(result) -> list[str]:  # noqa: ANN001
    """The warnings of one mouse's result that apply to tail suspension (no distance is measured,
    so the missing scale does not matter)."""
    return [w for w in result.warnings if "no scale" not in w]


class ImmobilityTimeline(QWidget):
    """The whole video for one mouse: a strip for found / not found, a strip for immobile / moving,
    and the movement rate against the threshold. The analysis window is the unshaded part. Click
    or drag to move through the video."""

    seek = Signal(float)
    STRIP = 14
    GAP = 6
    PLOT = 74

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.time_s = np.zeros(0)
        self.found = np.zeros(0, bool)
        self.immobile = np.zeros(0, bool)
        self.rate = np.zeros(0)
        self.threshold = 0.0
        self.window: tuple[float, float] | None = None
        self.position = 0.0
        self.setFixedHeight(2 * self.STRIP + 2 * self.GAP + self.PLOT + 8)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Top strip: green where the mouse is found, red where it is not. Second strip: "
                        "immobile stretches. Below: how much of the mouse's body changed per second, "
                        "against the threshold (dashed). The unshaded part is the analysis window. "
                        "Click to go there.")

    def set_data(self, time_s, found, immobile, rate, threshold: float, window) -> None:  # noqa: ANN001
        self.time_s = np.asarray(time_s, float)
        self.found = np.asarray(found, bool)
        self.immobile = np.asarray(immobile, bool)
        self.rate = np.asarray(rate, float)
        self.threshold = float(threshold)
        self.window = (float(window[0]), float(window[1])) if window is not None else None
        self.update()

    def set_position(self, t: float) -> None:
        self.position = float(t)
        self.update()

    def _span(self) -> tuple[float, float]:
        if len(self.time_s) == 0:
            return 0.0, 1.0
        return float(self.time_s[0]), float(self.time_s[-1]) + 1e-9

    def _x(self, t: float) -> float:
        a, b = self._span()
        return (t - a) / (b - a) * self.width()

    def _columns(self) -> np.ndarray:
        a, b = self._span()
        w = max(self.width(), 1)
        return np.clip(((self.time_s - a) / (b - a) * w).astype(int), 0, w - 1)

    def _strip(self, p: QPainter, y: float, on: np.ndarray, known: np.ndarray, on_colour: str, off_colour: str,
               unknown_colour: str) -> None:
        w = max(self.width(), 1)
        if len(self.time_s) == 0:
            p.fillRect(QRectF(0, y, w, self.STRIP), QColor(unknown_colour))
            return
        col = self._columns()
        has_on = np.zeros(w, bool)
        has_off = np.zeros(w, bool)
        has_known = np.zeros(w, bool)
        np.logical_or.at(has_on, col, on & known)
        np.logical_or.at(has_off, col, ~on & known)
        np.logical_or.at(has_known, col, known)
        seen = np.zeros(w, bool)
        seen[col] = True
        idx = np.maximum.accumulate(np.where(seen, np.arange(w), 0))  # empty columns take the left one
        has_on, has_off, has_known = has_on[idx], has_off[idx], has_known[idx]
        colours = (QColor(unknown_colour), QColor(off_colour), QColor(on_colour))
        for x in range(w):
            c = colours[2] if has_on[x] else colours[1] if has_known[x] and has_off[x] else colours[0]
            p.fillRect(QRectF(x, y, 1, self.STRIP), c)

    def paintEvent(self, event) -> None:  # noqa: ANN001
        t = theme.current()
        p = QPainter(self)
        w = self.width()
        y1 = 2.0
        y2 = y1 + self.STRIP + self.GAP
        y3 = y2 + self.STRIP + self.GAP
        known = np.ones_like(self.found)
        # found / not found
        self._strip(p, y1, self.found, known, FOUND, LOST, t.sunken)
        # immobile / moving (only where the mouse was found)
        self._strip(p, y2, self.immobile, self.found, t.accent, t.sunken, t.sunken)
        # movement against the threshold
        plot = QRectF(0, y3, w, self.PLOT)
        p.fillRect(plot, QColor(t.sunken))
        if len(self.time_s) and np.isfinite(self.rate).any():
            top = max(self.threshold * 2.0, float(np.nanpercentile(self.rate, 99)), 1e-6)
            col = self._columns()
            per = np.full(max(w, 1), np.nan)
            ok = np.isfinite(self.rate)
            np.fmax.at(per, col[ok], self.rate[ok])
            pen = QPen(QColor(t.text), 1.2)
            p.setPen(pen)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            path = QPainterPath()
            started = False
            for x in range(len(per)):
                if not np.isfinite(per[x]):
                    started = False
                    continue
                y = plot.bottom() - min(per[x] / top, 1.0) * (self.PLOT - 4) - 2
                if started:
                    path.lineTo(QPointF(x + 0.5, y))
                else:
                    path.moveTo(QPointF(x + 0.5, y))
                    started = True
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
            ty = plot.bottom() - min(self.threshold / top, 1.0) * (self.PLOT - 4) - 2
            dash = QPen(QColor(THRESHOLD), 1.6, Qt.PenStyle.DashLine)
            p.setPen(dash)
            p.drawLine(QPointF(0, ty), QPointF(w, ty))
        # the window
        if self.window is not None and len(self.time_s):
            x0, x1 = self._x(self.window[0]), self._x(self.window[1])
            shade = QColor(t.window)
            shade.setAlpha(170)
            height = y3 + self.PLOT - y1
            p.fillRect(QRectF(0, y1, max(x0, 0), height), shade)
            p.fillRect(QRectF(x1, y1, max(w - x1, 0), height), shade)
            p.setPen(QPen(QColor(t.text), 2))
            p.drawLine(QPointF(x0, 0), QPointF(x0, self.height()))
            p.drawLine(QPointF(x1, 0), QPointF(x1, self.height()))
        x = self._x(self.position)
        p.setPen(QPen(QColor(t.accent), 3))
        p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
        p.end()

    def _seek_to(self, x: float) -> None:
        a, b = self._span()
        self.seek.emit(a + min(max(x / max(self.width(), 1), 0.0), 1.0) * (b - a))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._seek_to(event.position().x())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._seek_to(event.position().x())


def timeline_legend() -> Legend:
    t = theme.current()
    return Legend([(FOUND, "Mouse found"), (LOST, "Not found"), (t.accent, "Immobile"),
                   (THRESHOLD, "Threshold of movement")])


class TstReviewPage(Page):
    def __init__(self, session: Session) -> None:
        super().__init__("Review", "Look at each mouse over the whole video: when it was found, when it was "
                                   "still, and which stretch of the video was measured.", scroll=False)
        self.session = session
        self.key: str | None = None
        self._analysis = None  # the analysis on show (a new run or a new threshold replaces it)
        self.decoder: FrameDecoder | None = None
        self.current = 0
        self._requested = -1

        row = QHBoxLayout()
        row.setSpacing(16)
        left = QVBoxLayout()
        left.setSpacing(8)
        self.view = FrameView()
        self.view.overlays.append(self._draw_overlay)
        left.addWidget(self.view, 1)
        controls = QHBoxLayout()
        self.back_button = QPushButton("◀")
        self.fwd_button = QPushButton("▶")
        for b, step in ((self.back_button, -1), (self.fwd_button, 1)):
            b.setFixedWidth(38)
            b.setToolTip("Previous frame" if step < 0 else "Next frame")
            b.clicked.connect(lambda _=False, s=step: self.seek_frame(self.current + s))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self.seek_frame)
        self.time_label = label("", "muted", wrap=False)
        self.time_label.setMinimumWidth(150)
        controls.addWidget(self.back_button)
        controls.addWidget(self.fwd_button)
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.time_label)
        left.addLayout(controls)
        self.timeline = ImmobilityTimeline()
        self.timeline.seek.connect(self.seek_time)
        left.addWidget(self.timeline)
        self.legend_holder = QVBoxLayout()
        self.legend_holder.setContentsMargins(0, 0, 0, 0)
        left.addLayout(self.legend_holder)
        row.addLayout(left, 1)

        side_inner = QWidget()
        side = QVBoxLayout(side_inner)
        side.setContentsMargins(0, 0, 6, 0)
        side.setSpacing(12)
        vids, vl = card(margins=14)
        vl.addWidget(label("Video", "sectionTitle"))
        self.chooser = VideoChooser()
        self.chooser.combo.currentIndexChanged.connect(lambda _: self._open())
        vl.addWidget(self.chooser)
        side.addWidget(vids)

        mouse, ml = card(margins=14)
        ml.addWidget(label("Mouse", "sectionTitle"))
        self.mouse_combo = QComboBox()
        self.mouse_combo.currentIndexChanged.connect(lambda _: self._show_mouse())
        ml.addWidget(self.mouse_combo)
        self.window_words = label("", "")
        ml.addWidget(self.window_words)
        self.quality = label("", "muted")
        ml.addWidget(self.quality)
        self.rate_words = label("", "muted")
        ml.addWidget(self.rate_words)
        self.border_words = label("", "muted")
        self.border_words.setToolTip("Time on which the movement was close to the threshold: a small change of the "
                                     "threshold moves it between still and moving. Mice with much of it are the "
                                     "ones to check by hand on Validate.")
        ml.addWidget(self.border_words)
        side.addWidget(mouse)
        self.warning = label("", "warning")
        self.warning.setVisible(False)
        side.addWidget(self.warning)
        fixes, fl = card(margins=14)
        fl.addWidget(label("Fixing the tracking", "sectionTitle"))
        fl.addWidget(label(NO_CORRECTIONS, "muted"))
        side.addWidget(fixes)
        side.addStretch(1)
        self.side_scroll = scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(side_inner)
        scroll.setFixedWidth(340)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        row.addWidget(scroll)
        self.body_layout.addLayout(row, 1)

        self.status = label("Click the timeline to see the video at that moment.", "muted")
        self.bar.addWidget(self.status, 1)
        self.next_button = QPushButton("Continue")
        self.next_button.setObjectName("primary")
        self.bar.addWidget(self.next_button)
        session.changed.connect(self._session_changed)

    # ------------------------------------------------------------------ opening
    def refresh(self) -> None:
        self.chooser.set_items([(v.key, v.name) for v, _ in self.session.done_results()])
        r = self._result()
        if self.chooser.key() != self.key or (r is not None and r.analysis is not self._analysis):
            self._open()
        else:
            self._show_mouse()
        while self.legend_holder.count():
            w = self.legend_holder.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.legend_holder.addWidget(timeline_legend())

    def _session_changed(self, what: str) -> None:
        if what in ("measures", "assay", "subjects") and self.key is not None and self.isVisible():
            self.refresh()

    def _result(self):  # noqa: ANN202
        return self.session.results.get(self.key) if self.key else None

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
            if self.decoder is not None:
                self.decoder.stop()
            self.decoder = FrameDecoder(entry.path, entry.index, self)
            self.decoder.frame_ready.connect(self._show_frame)
            self.decoder.start()
            self.slider.blockSignals(True)
            self.slider.setRange(0, entry.index.n_frames - 1)
            self.slider.blockSignals(False)
        self._show_mouse()
        if not same_video:
            first = min((w for w in self._windows()), default=0.0)
            self.seek_time(first)

    def _windows(self) -> list[float]:
        r = self._result()
        if r is None or r.analysis is None:
            return []
        return [float(res.window_s[0]) for _, res in r.analysis.results_by_animal]

    def _show_mouse(self) -> None:
        r = self._result()
        k = max(self.mouse_combo.currentIndex(), 0)
        if r is None or r.analysis is None:
            return
        imm = self.session.immobility_of(self.key, k)
        if imm is None:
            return
        tracks = r.analysis.tracks
        name, result = r.analysis.results_by_animal[k]
        w0, w1 = result.window_s
        self.timeline.set_data(tracks.time_s, imm.known, imm.immobile, imm.rate, imm.rule.threshold, (w0, w1))
        self.window_words.setText(f"Measured from {format_duration(w0)} to {format_duration(w1)} of the video "
                                  f"({w1 - w0:.0f} s), from the moment {name} was {self.session.assay.placed}.")
        animals = r.analysis.record.get("animals") or []
        quality = animals[k]["quality"] if k < len(animals) else {}
        found = quality.get("found_share")
        inside = (tracks.time_s >= w0) & (tracks.time_s < w1)
        immobile_share = float(imm.immobile[inside & imm.known].sum()) / max(int(inside.sum()), 1)
        self.quality.setText(
            (f"Found in {100 * found:.1f}% of its window. " if found is not None else "")
            + f"{self.session.assay.still.capitalize()} for {100 * immobile_share:.0f}% of the window, in {len(imm.bouts)} stretches.")
        self.rate_words.setText(f"The line shows {signal_words(imm.rule.signal)[2]}; below the dashed "
                                f"line ({imm.rule.threshold:g}) counts as still.")
        b = borderline(tracks, imm.rule, k, w0, w1)
        still = self.session.assay.still
        self.border_words.setText(f"{b['near_s']:.0f} s of the window were close to the threshold (within "
                                  f"{100 * BORDER_SHARE:.0f}%): with {b['low']:.3g} instead the mouse would be {still} "
                                  f"for {b['low_s']:.0f} s, with {b['high']:.3g} for {b['high_s']:.0f} s (now "
                                  f"{result.values.get('immobile_time', float('nan')):.0f} s).")
        released = (tracks.attrs.get("released_s") or [None] * tracks.n_individuals)[k]
        presence = (tracks.attrs.get("presence_starts_s") or [None] * tracks.n_individuals)[k]
        if released is not None and presence is not None and result.window_s[0] == released:
            self.window_words.setText(f"Measured from {format_duration(w0)} to {format_duration(w1)} of the video "
                                      f"({w1 - w0:.0f} s), from the moment {name} was let go: it was in view from "
                                      f"{format_duration(presence)}, held by a hand or a shelf until then.")
        warnings = plain_warnings(result)
        if found is not None and found < 0.95:
            warnings.append(f"{name} was not found in {(1 - found) * 100:.1f}% of its window. Look at the red "
                            "stretches of the timeline.")
        self.warning.setText("\n".join(warnings))
        self.warning.setVisible(bool(warnings))
        self.view.update()

    # ------------------------------------------------------------------ frames
    def _index(self):  # noqa: ANN202
        entry = self.session.video(self.key) if self.key else None
        return entry.index if entry else None

    def seek_frame(self, frame: int) -> None:
        index = self._index()
        if index is None or self.decoder is None:
            return
        frame = min(max(int(frame), 0), index.n_frames - 1)
        if frame != self._requested:
            self._requested = frame
            self.decoder.request(frame)

    def seek_time(self, t: float) -> None:
        index = self._index()
        if index is not None:
            self.seek_frame(index.frame_at_time(t))

    def _show_frame(self, frame: int, image: QImage) -> None:
        self.current = frame
        self.view.set_image(image)
        self.slider.blockSignals(True)
        self.slider.setValue(frame)
        self.slider.blockSignals(False)
        index = self._index()
        if index is not None:
            t = float(index.time_s[frame])
            self.time_label.setText(f"{format_duration(t)} / {format_duration(index.timing().duration_s)}")
            self.timeline.set_position(t)

    def _state_at_frame(self, frame: int) -> list[str]:
        """For each mouse at the frame on show: "still", "moving" or "not found"."""
        r = self._result()
        if r is None or r.analysis is None:
            return []
        tracks = r.analysis.tracks
        i = int(np.searchsorted(tracks.frame, frame))
        i = min(max(i, 0), tracks.n_frames - 1)
        out = []
        for k in range(len(r.analysis.results_by_animal)):
            imm = self.session.immobility_of(self.key, k)
            if imm is None or not imm.known[i]:
                out.append("not found")
            else:
                out.append("still" if imm.immobile[i] else "moving")
        return out

    def _draw_overlay(self, p: QPainter, s: float) -> None:
        arena = self.session.arena(self.key)
        r = self._result()
        if arena is None or r is None or r.analysis is None:
            return
        names = [n for n, _ in r.analysis.results_by_animal]
        states = self._state_at_frame(self.current)
        chosen = self.mouse_combo.currentIndex()
        accent = QColor(theme.current().accent)
        f = QFont(self.view.font())
        f.setBold(True)
        f.setPixelSize(max(int(round(15 / s)), 4))
        m = QFontMetricsF(f)
        for k, poly in enumerate(arena.zones.values()):
            colour = {"still": accent, "moving": QColor("#E69F00"), "not found": QColor(LOST)}.get(
                states[k] if k < len(states) else "not found", QColor("#9E9E9E"))
            p.setBrush(qcolor(colour.name(), 25))
            p.setPen(QPen(colour, (3.5 if k == chosen else 1.6) / s))
            p.drawPolygon(polygon(poly))
            if k < len(names):
                x0, y0 = poly.min(axis=0)
                path = QPainterPath()  # the name, and under it whether the mouse is still
                path.addText(QPointF(x0 + 4 / s, y0 + 16 / s + m.capHeight() / 2), f, names[k])
                path.addText(QPointF(x0 + 4 / s, y0 + 36 / s + m.capHeight() / 2), f,
                             states[k] if k < len(states) else "")
                edge = QPen(QColor(0, 0, 0, 220), 3.5 / s)
                edge.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                p.strokePath(path, edge)
                p.fillPath(path, QColor("#FFFFFF"))

    def shutdown(self) -> None:
        if self.decoder is not None:
            self.decoder.stop()
            self.decoder = None
            self.key = None
            self._analysis = None

    def pause(self) -> None:
        """Nothing plays on this page; the window asks every Review page to pause when it is left."""
