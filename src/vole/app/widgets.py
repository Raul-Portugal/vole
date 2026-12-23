"""Reusable pieces: the video display, the maze editor, the timeline strip, page layout."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QPolygonF,
    QValidator,
)
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .arena_fit import MazeFit

Overlay = Callable[[QPainter, float], None]  # painter in picture pixels, screen px per picture px


# ---------------------------------------------------------------------------- numbers
class NumberBox(QDoubleSpinBox):
    """A box for a number with decimals that takes both decimal signs. Qt's own reads the sign that is not the
    computer's as a separator of thousands, so 37.5 typed on a computer set to a comma became 375 without a word.
    No number asked for here needs a separator of thousands."""

    def _read(self, text: str) -> str:
        point = self.locale().decimalPoint()
        for sign in ".,":
            if sign != point:
                text = text.replace(sign, point)
        return text

    def validate(self, text: str, pos: int):  # noqa: ANN201 - what Qt expects: (state, text, position)
        head, tail = self.prefix(), self.suffix()
        inner = text[len(head):] if head and text.startswith(head) else text
        rest = ""
        if tail and inner.endswith(tail):
            inner, rest = inner[: -len(tail)], tail
        kept = (head if head and text.startswith(head) else "") + self._read(inner) + rest
        if self._read(inner).count(self.locale().decimalPoint()) > 1:
            return QValidator.State.Invalid, text, pos
        return super().validate(kept, pos)

    def valueFromText(self, text: str) -> float:  # noqa: N802 - Qt's name
        head, tail = self.prefix(), self.suffix()
        inner = text[len(head):] if head and text.startswith(head) else text
        inner = inner[: -len(tail)] if tail and inner.endswith(tail) else inner
        return super().valueFromText(head + self._read(inner) + tail)


# ---------------------------------------------------------------------------- page layout
def label(text: str, name: str = "", wrap: bool = True) -> QLabel:
    lab = QLabel(text)
    if name:
        lab.setObjectName(name)
    lab.setWordWrap(wrap)
    lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return lab


def card(layout_cls: type = QVBoxLayout, margins: int = 16, spacing: int = 10) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("card")
    lay = layout_cls(frame)
    lay.setContentsMargins(margins, margins, margins, margins)
    lay.setSpacing(spacing)
    return frame, lay


class Page(QWidget):
    """A step's page: a title, one line saying what to do, a body, and a bottom bar."""

    def __init__(self, title: str, intro: str, scroll: bool = True) -> None:
        super().__init__()
        self.setObjectName("page")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        head = QWidget()
        head.setObjectName("pageBody")
        hl = QVBoxLayout(head)
        hl.setContentsMargins(32, 24, 32, 8)
        hl.setSpacing(4)
        self.title = label(title, "pageTitle")
        self.intro = label(intro, "pageIntro")
        hl.addWidget(self.title)
        hl.addWidget(self.intro)
        outer.addWidget(head)
        self.body = QWidget()
        self.body.setObjectName("pageBody")
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(32, 12, 32, 12)
        self.body_layout.setSpacing(14)
        if scroll:
            area = QScrollArea()
            area.setWidgetResizable(True)
            area.setWidget(self.body)
            area.setFrameShape(QFrame.Shape.NoFrame)
            outer.addWidget(area, 1)
        else:
            outer.addWidget(self.body, 1)
        bar = QWidget()
        bar.setObjectName("pageBody")
        self.bar = QHBoxLayout(bar)
        self.bar.setContentsMargins(32, 10, 32, 18)
        self.bar.setSpacing(10)
        outer.addWidget(bar)

    def refresh(self) -> None:
        """Bring the page up to date with the session (called when the page is shown)."""


# ---------------------------------------------------------------------------- drawing helpers
def qcolor(hex_colour: str, alpha: int = 255) -> QColor:
    c = QColor(hex_colour)
    c.setAlpha(alpha)
    return c


def polygon(points: np.ndarray) -> QPolygonF:
    return QPolygonF([QPointF(float(x), float(y)) for x, y in np.asarray(points, float)])


def zone_group(arena, zone: str) -> str:
    for group, members in arena.groups.items():
        if zone in members:
            return group
    return ""


def zone_colour(arena, zone: str) -> str:
    """A zone's colour: by its own name in a Y-maze (each arm its own) and in a built test (by its
    place in the test's list of zones), else by its group."""
    custom = theme.zone_colours_for(arena)
    if custom is not None:
        return custom.get(zone, "#9E9E9E")
    if getattr(arena, "kind", "") == "y_maze" and zone in theme.ZONE_COLOURS:
        return theme.ZONE_COLOURS[zone]
    return theme.GROUP_COLOURS.get(zone_group(arena, zone), "#9E9E9E")


def zone_outlines(arena, name: str) -> list[np.ndarray]:  # noqa: ANN001
    """``Arena.outlines``, and the same for the band along the walls of the boxes that are open fields
    with things in them (an object box, a hole-board): only its outer edge, not the cut to the centre."""
    poly = arena.zones[name]
    if getattr(arena, "kind", "") in ("object_box", "hole_board") and name == "wall" and len(poly) == 10:
        return [poly[:4]]
    return arena.outlines(name) if hasattr(arena, "outlines") else [poly]


def draw_arena(p: QPainter, arena, scale: float, fill_alpha: int = 50) -> None:
    background = getattr(arena, "background", "")
    # the background zone (the whole floor around drawn zones) first, so the zones show on top of it
    for name in sorted(arena.zones, key=lambda n: n != background):
        poly = arena.zones[name]
        colour = zone_colour(arena, name)
        p.setBrush(QBrush(qcolor(colour, fill_alpha)))
        pen = QPen(qcolor(colour, 235), 2.0 / scale)
        pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
        lines = zone_outlines(arena, name)
        if len(lines) == 1 and lines[0] is poly:
            p.setPen(pen)
            p.drawPolygon(polygon(poly))
            continue
        p.setPen(Qt.PenStyle.NoPen)  # a band: fill it, then draw only its real edges
        p.drawPolygon(polygon(poly))
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for line in lines:
            p.drawPolygon(polygon(line))
    if getattr(arena, "layers", None):
        draw_layers(p, arena, scale)


def draw_layers(p: QPainter, arena, scale: float) -> None:
    """The zones that overlap the main ones (a water maze's platform, the zone around it, the inner
    edge of the band along the wall) as thin lines with a dark edge, readable on any water. Only
    the shapes are drawn, never the band around them or its cut (``vole.plots.layer_outlines``)."""
    from vole.plots import layer_outlines

    p.setBrush(Qt.BrushStyle.NoBrush)
    for layer, name, poly in layer_outlines(arena):
        style = Qt.PenStyle.DashLine if name in theme.LAYER_DASHED else Qt.PenStyle.SolidLine
        colour = theme.LAYER_COLOURS.get(name) or theme.LAYER_COLOURS.get(layer, "#9E9E9E")
        for pen in (QPen(QColor(0, 0, 0, 150), 3.6 / scale, style), QPen(QColor(colour), 1.8 / scale, style)):
            p.setPen(pen)
            p.drawPolygon(polygon(poly))


def draw_animal(p: QPainter, scale: float, outline: np.ndarray | None, centre, nose) -> None:
    """Body outline, body centre and nose, where the tracker reported them."""
    if outline is not None and len(outline) >= 3:
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#39D0D8"), 2.0 / scale))
        p.drawPolygon(polygon(outline))
    if centre is not None and np.all(np.isfinite(centre)):
        r = 5.0 / scale
        p.setPen(QPen(QColor("#FFFFFF"), 1.5 / scale))
        p.setBrush(QColor("#39D0D8"))
        p.drawEllipse(QPointF(float(centre[0]), float(centre[1])), r, r)
    if nose is not None and np.all(np.isfinite(nose)):
        r = 4.0 / scale
        p.setPen(QPen(QColor("#FFFFFF"), 1.5 / scale))
        p.setBrush(QColor("#FF4D6D"))
        p.drawEllipse(QPointF(float(nose[0]), float(nose[1])), r, r)


# the colours of a pose model's points (colour-blind safe, Okabe-Ito order), by the point's place in
# the list of the tracks' extra points; the nose keeps the tracker's red
# Okabe-Ito, then four more so that the general model's 10 points beside the nose each have their own (two pairs
# shared a colour with 8, 2026-12-03)
POINT_COLOURS = ("#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#FFFFFF",
                 "#9467BD", "#8C564B", "#BCBD22", "#17BECF")
PLAIN_POINTS = ("body_centre",)  # drawn by draw_animal already


def pose_point_names(keypoints: list[str], pose: bool) -> list[str]:
    """The points to draw beside the outline: with a pose model or imported points, every point but
    the body centre; with the tracker alone, none (its nose is drawn by draw_animal)."""
    return [k for k in keypoints if k not in PLAIN_POINTS] if pose else []


def point_colour(name: str, names: list[str]) -> str:
    if name == "nose":
        return "#FF4D6D"
    others = [n for n in names if n != "nose"]
    return POINT_COLOURS[others.index(name) % len(POINT_COLOURS)] if name in others else "#FFFFFF"


def draw_points(p: QPainter, scale: float, names: list[str], xy: np.ndarray) -> None:
    """A pose model's points: each a dot in its own colour, ringed in white."""
    for name, pt in zip(names, xy, strict=True):
        if not np.all(np.isfinite(pt)):
            continue
        r = 4.0 / scale
        p.setPen(QPen(QColor("#FFFFFF"), 1.5 / scale))
        p.setBrush(QColor(point_colour(name, names)))
        p.drawEllipse(QPointF(float(pt[0]), float(pt[1])), r, r)


def points_legend(names: list[str]) -> Legend:
    # six to a line: the general model's 11 points in one line were cut to slivers (2026-12-03)
    return Legend([(point_colour(n, names), n.replace("_", " ")) for n in names], per_row=6)


def draw_corrected(p: QPainter, scale: float, centre, filled: bool = True) -> None:
    """A body centre set by the user (filled) or filled in between corrections (ring only)."""
    if centre is None or not np.all(np.isfinite(centre)):
        return
    blue = QColor(theme.STATE_COLOURS["corrected"])
    c = QPointF(float(centre[0]), float(centre[1]))
    if filled:
        r = 6.0 / scale
        p.setPen(QPen(QColor("#FFFFFF"), 1.5 / scale))
        p.setBrush(blue)
        p.drawEllipse(c, r, r)
    else:
        r = 5.5 / scale
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#FFFFFF"), 4.0 / scale))
        p.drawEllipse(c, r, r)
        p.setPen(QPen(blue, 2.5 / scale))
        p.drawEllipse(c, r, r)


def draw_cross(p: QPainter, scale: float, x: float, y: float, colour: str = "#FFFFFF", size: float = 7.0) -> None:
    """A cross with a dark edge (readable on light and dark floors): a mark made by the user."""
    r = size / scale
    lines = ((QPointF(x - r, y - r), QPointF(x + r, y + r)), (QPointF(x - r, y + r), QPointF(x + r, y - r)))
    for pen in (QPen(QColor(0, 0, 0, 200), 4.5 / scale), QPen(QColor(colour), 2.2 / scale)):
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        for a, b in lines:
            p.drawLine(a, b)


class Legend(QWidget):
    """Small coloured squares with words: what the colours on the picture mean."""

    def __init__(self, items: list[tuple[str, str]], per_row: int = 0) -> None:
        """``per_row``: at most this many to a line (0: all on one line)."""
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)
        lay = None
        for k, (colour, words) in enumerate(items):
            if lay is None or (per_row and k % per_row == 0):
                if lay is not None:
                    lay.addStretch(1)
                lay = QHBoxLayout()
                lay.setContentsMargins(0, 0, 0, 0)
                lay.setSpacing(16)
                outer.addLayout(lay)
            box = QLabel()
            box.setFixedSize(12, 12)
            box.setStyleSheet(f"background: {colour}; border-radius: 3px;")
            row = QHBoxLayout()
            row.setSpacing(6)
            row.addWidget(box)
            text = QLabel(words)
            text.setObjectName("muted")
            row.addWidget(text)
            lay.addLayout(row)
        if lay is not None:
            lay.addStretch(1)


def zone_legend(kind: str = "plus_maze", zone_names: list[str] | None = None) -> Legend:
    """What the zone colours mean, for a template (``"plus_maze"``, ``"y_maze"`` ...) or, for a
    test built in the builder (``"custom"``), for its ``zone_names`` in the test's order."""
    if kind == "custom":
        return Legend(theme.custom_legend(list(zone_names or [])))
    return Legend(theme.LEGENDS[kind])


# ---------------------------------------------------------------------------- video display
class FrameView(QWidget):
    """Shows one video frame, scaled to fit, with overlays drawn in picture coordinates.

    With picking on (:meth:`set_picking`), the cursor is a cross and a left click, or a drag
    ended where the mouse is released, emits ``picked(x, y)`` in picture pixels."""

    picked = Signal(float, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._image: QImage | None = None
        self._view: QRectF | None = None  # the part of the picture to show; None = all
        self.overlays: list[Overlay] = []
        self.message = ""
        self.picking = False
        self._pressed = False
        self.setMinimumSize(320, 200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_picking(self, on: bool) -> None:
        self.picking = bool(on)
        self._pressed = False
        self.setCursor(Qt.CursorShape.CrossCursor if self.picking else Qt.CursorShape.ArrowCursor)

    def pick_at(self, pos: QPointF) -> bool:
        """Emit ``picked`` for a widget position, if picking is on and it lies on the picture."""
        if not self.picking or self._image is None:
            return False
        x, y = self.to_picture(pos)
        src = self._source()
        if not (src.left() <= x <= src.right() and src.top() <= y <= src.bottom()):
            return False
        self.picked.emit(float(x), float(y))
        return True

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self.picking and event.button() == Qt.MouseButton.LeftButton:
            self._pressed = True
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self.picking and self._pressed and event.button() == Qt.MouseButton.LeftButton:
            self._pressed = False
            self.pick_at(event.position())
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def sizeHint(self) -> QSize:
        return QSize(640, 400)

    def set_image(self, image: QImage | None) -> None:
        self._image = image
        self.update()

    def image(self) -> QImage | None:
        return self._image

    def set_view(self, rect: QRectF | None) -> None:
        self._view = rect
        self.update()

    def _source(self) -> QRectF:
        if self._view is not None:
            return self._view
        if self._image is None:
            return QRectF(0, 0, 1, 1)
        return QRectF(0, 0, self._image.width(), self._image.height())

    def _transform(self) -> tuple[float, float, float]:
        """Scale and offset from picture pixels to widget pixels."""
        src = self._source()
        s = min(self.width() / max(src.width(), 1), self.height() / max(src.height(), 1))
        ox = (self.width() - src.width() * s) / 2 - src.x() * s
        oy = (self.height() - src.height() * s) / 2 - src.y() * s
        return s, ox, oy

    def to_picture(self, pos: QPointF) -> tuple[float, float]:
        s, ox, oy = self._transform()
        return (pos.x() - ox) / s, (pos.y() - oy) / s

    def to_widget(self, x: float, y: float) -> QPointF:
        s, ox, oy = self._transform()
        return QPointF(x * s + ox, y * s + oy)

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(theme.current().video_bg))
        if self._image is not None:
            s, ox, oy = self._transform()
            p.save()
            p.translate(ox, oy)
            p.scale(s, s)
            p.setClipRect(self._source())
            p.drawImage(QPointF(0, 0), self._image)
            for overlay in self.overlays:
                overlay(p, s)
            p.restore()
        if self.message:
            p.setPen(QColor("#E7E9EC"))
            f = QFont(self.font())
            f.setPointSizeF(11)
            p.setFont(f)
            p.drawText(self.rect().adjusted(20, 20, -20, -20),
                       Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.message)
        p.end()


class ArenaEditor(FrameView):
    """A video frame with the maze (plus maze or Y-maze) drawn over it and handles to drag it into
    place. A Y-maze has its arm letters written on the arms."""

    fit_changed = Signal()
    line_changed = Signal()
    HIT_PX = 13

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.fit: MazeFit | None = None
        # a line of known length to take the scale from: [[x, y], [x, y]] and its length (None: none)
        self.scale_line: list[list[float]] | None = None
        self.scale_line_cm: float = 0.0
        self._drag: str | None = None
        self._offset = (0.0, 0.0)
        # words written under a handle of the same name, e.g. {"object_2": "novel"}: the per-video
        # choice of the video on show (which object is novel or moved, which cup holds the stranger)
        self.tags: dict[str, str] = {}
        self.setMouseTracking(True)
        self.overlays.append(self._draw_fit)
        self.overlays.append(self._draw_scale_line)

    def set_scale_line(self, line: list | None, cm: float = 0.0) -> None:
        self.scale_line = [list(map(float, line[0])), list(map(float, line[1]))] if line else None
        self.scale_line_cm = cm
        self.update()

    def _draw_scale_line(self, p: QPainter, s: float) -> None:
        if not self.scale_line:
            return
        a, b = QPointF(*self.scale_line[0]), QPointF(*self.scale_line[1])
        p.setPen(QPen(QColor(0, 0, 0, 170), 4.0 / s))
        p.drawLine(a, b)
        p.setPen(QPen(QColor("#FFD54F"), 2.0 / s, Qt.PenStyle.DashLine))
        p.drawLine(a, b)
        r = 6.0 / s
        p.setPen(QPen(QColor("#000000"), 1.5 / s))
        p.setBrush(QColor("#FFD54F"))
        for pt in (a, b):
            p.drawRect(QRectF(pt.x() - r, pt.y() - r, 2 * r, 2 * r))
        if self.scale_line_cm:
            f = p.font()
            f.setPointSizeF(max(8.0, 10.0 / s))
            p.setFont(f)
            text = f"{self.scale_line_cm:g} cm"
            mid = QPointF((a.x() + b.x()) / 2 + 8 / s, (a.y() + b.y()) / 2 - 8 / s)
            path = QPainterPath()
            path.addText(mid, f, text)
            p.strokePath(path, QPen(QColor(0, 0, 0, 220), 3.5 / s))
            p.fillPath(path, QColor("#FFD54F"))

    def set_fit(self, fit: MazeFit | None) -> None:
        self.fit = fit
        self.update()

    def set_tags(self, tags: dict[str, str]) -> None:
        self.tags = dict(tags)
        self.update()

    def handle_at(self, pos: QPointF) -> str | None:
        """The handle under a widget position, or ``"centre"`` inside the maze, or ``None``. The ends of
        a scale line come first (``"line_a"``, ``"line_b"``)."""
        if self.scale_line:
            for name, (x, y) in zip(("line_a", "line_b"), self.scale_line, strict=True):
                w = self.to_widget(x, y)
                if ((w.x() - pos.x()) ** 2 + (w.y() - pos.y()) ** 2) ** 0.5 <= self.HIT_PX:
                    return name
        if self.fit is None:
            return None
        best, best_d = None, float(self.HIT_PX)
        for name, (x, y) in self.fit.handles().items():
            w = self.to_widget(x, y)
            d = ((w.x() - pos.x()) ** 2 + (w.y() - pos.y()) ** 2) ** 0.5
            if d <= best_d:
                best, best_d = name, d
        if best is not None:
            return best
        px, py = self.to_picture(pos)
        if self.fit.kind == "custom":  # drawn zones: a click elsewhere adds a corner; only the cross moves all
            return None
        if self.fit.kind == "compartments":  # anywhere in the box moves it
            inside = self.fit.left <= px <= self.fit.right and self.fit.top <= py <= self.fit.bottom
            return "centre" if inside else None
        arena = self.fit.to_arena()
        for name in arena.zone_names:
            if arena.signed_distance(name, np.array([[px, py]]))[0] >= 0:
                return "centre"  # anywhere on the maze moves the whole maze
        return None

    def press(self, pos: QPointF) -> bool:
        name = self.handle_at(pos)
        if name in ("line_a", "line_b"):
            hx, hy = self.scale_line[0 if name == "line_a" else 1]
            px, py = self.to_picture(pos)
            self._drag, self._offset = name, (hx - px, hy - py)
            return True
        if name is None and self.fit is not None and self.fit.kind == "custom":
            return self._add_corner(pos)
        if name is None or self.fit is None:
            return False
        hx, hy = self.fit.handles()[name]
        px, py = self.to_picture(pos)
        self._drag, self._offset = name, (hx - px, hy - py)
        return True

    def _add_corner(self, pos: QPointF) -> bool:
        """Drawn zones: a click on the picture away from every handle adds a corner to the selected
        zone, and holding the button down drags that new corner."""
        if self._image is None or not self.fit.selected:
            return False
        px, py = self.to_picture(pos)
        src = self._source()
        if not (src.left() <= px <= src.right() and src.top() <= py <= src.bottom()):
            return False
        zone = self.fit.selected
        if not self.fit.click(px, py):
            return False
        n = len(self.fit.floor) if zone == "elsewhere" else len(self.fit.zones[zone])
        self._drag, self._offset = f"{zone}:{n - 1}", (0.0, 0.0)
        self.update()
        self.fit_changed.emit()
        return True

    def move(self, pos: QPointF) -> None:
        if self._drag in ("line_a", "line_b") and self.scale_line:
            px, py = self.to_picture(pos)
            self.scale_line[0 if self._drag == "line_a" else 1] = [px + self._offset[0], py + self._offset[1]]
            self.update()
            self.line_changed.emit()
            return
        if self._drag is None or self.fit is None:
            return
        px, py = self.to_picture(pos)
        self.fit.drag(self._drag, px + self._offset[0], py + self._offset[1])
        self.update()
        self.fit_changed.emit()

    def release(self) -> None:
        self._drag = None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.press(event.position()):
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag is not None:
            self.move(event.position())
            return
        name = self.handle_at(event.position())
        cursors = {"centre": Qt.CursorShape.SizeAllCursor, "rotation": Qt.CursorShape.CrossCursor}
        self.setCursor(cursors.get(name or "", Qt.CursorShape.PointingHandCursor if name else
                                   Qt.CursorShape.ArrowCursor))
        tips = {"centre": "Drag to move the whole maze", "rotation": "Drag to turn the maze",
                "width": "Drag to change the arm width"}
        other = "Drag to set where this arm ends" if name else ""
        kind = self.fit.kind if self.fit is not None else ""
        if kind == "compartments":
            tips = {"centre": "Drag to move the whole box", "gap": "Drag to change the width of the walls "
                    "between compartments", "top_left": "Drag to move the top left corner",
                    "bottom_right": "Drag to move the bottom right corner"}
            other = ""
        elif kind in ("open_field", "light_dark"):
            tips = {"centre": "Drag to move the whole box", "tl": "Drag to the top left corner of the floor",
                    "tr": "Drag to the top right corner of the floor",
                    "br": "Drag to the bottom right corner of the floor",
                    "bl": "Drag to the bottom left corner of the floor",
                    "door": "Drag onto the wall between the light and dark compartments"}
            other = ""
        elif kind == "t_maze":
            tips = {"centre": "Drag to move the whole maze", "rotation": "Drag to turn the maze",
                    "width": "Drag to change the arm width", "left": "Drag to where the left goal arm ends",
                    "right": "Drag to where the right goal arm ends", "down": "Drag to where the start arm ends"}
            other = ""
        elif kind == "barnes_maze":
            tips = {"centre": "Drag to move the whole table with its target hole",
                    "edge": "Drag to the outer edge of the table",
                    "target": "Drag onto the middle of the target hole (the one with the escape tunnel)"}
            other = ""
        elif kind == "place_preference":
            tips = {"centre": "Drag to move the whole box", "tl": "Drag to the top left corner of the floor",
                    "tr": "Drag to the top right corner of the floor",
                    "br": "Drag to the bottom right corner of the floor",
                    "bl": "Drag to the bottom left corner of the floor",
                    "door": "Drag onto the wall between the two compartments",
                    "door_l": "Drag onto the wall between the left compartment and the centre",
                    "door_r": "Drag onto the wall between the centre and the right compartment"}
            other = ""
        elif kind in ("object_box", "three_chamber", "hole_board"):
            tips = {"centre": "Drag to move the whole box", "tl": "Drag to the top left corner of the floor",
                    "tr": "Drag to the top right corner of the floor",
                    "br": "Drag to the bottom right corner of the floor",
                    "bl": "Drag to the bottom left corner of the floor",
                    "object_1": "Drag onto the middle of object 1", "object_2": "Drag onto the middle of object 2",
                    "object_1_size": "Drag onto the edge of object 1 to set its size",
                    "object_2_size": "Drag onto the edge of object 2 to set its size",
                    "cup_left": "Drag onto the middle of the cup in the left chamber",
                    "cup_right": "Drag onto the middle of the cup in the right chamber",
                    "cup_size": "Drag onto the edge of a cup to set the size of both cups"}
            other = ""
        elif kind == "zero_maze":
            tips = {"centre": "Drag to move the whole ring", "outer": "Drag to the outer edge of the track",
                    "inner": "Drag to the inner edge of the track",
                    "squash": "Drag to squash or stretch the ring top to bottom",
                    "rotation": "Drag to turn the boundaries between quarters"}
            other = ""
        elif kind == "water_maze":
            tips = {"centre": "Drag to move the whole pool with its platform",
                    "edge": "Drag to the edge of the water", "platform": "Drag onto the middle of the platform"}
            other = ""
        elif kind == "custom":
            tips = {"centre": "Drag to move the whole drawing, every zone and the scale line",
                    "scale_a": "Drag onto one end of something whose real length you know",
                    "scale_b": "Drag onto the other end of something whose real length you know"}
            if name and ":" in name:
                zone = name.rpartition(":")[0]
                other = ("Drag to move this corner of the whole floor" if zone == "elsewhere" else
                         f"Drag to move this corner of {theme.zone_words(zone)}")
            elif name is None and self.fit.selected:
                sel = self.fit.selected
                other = ("Click to add a corner to the whole floor" if sel == "elsewhere" else
                         f"Click to add a corner to {theme.zone_words(sel)}")
                self.setCursor(Qt.CursorShape.CrossCursor)
        self.setToolTip(tips.get(name or "", other))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self.release()

    def _draw_fit(self, p: QPainter, s: float) -> None:
        if self.fit is None:
            return
        accent = QColor(theme.current().accent)
        handles = self.fit.handles()
        if self.fit.kind == "compartments":
            self._draw_compartments(p, s, accent, handles)
            return
        if self.fit.kind == "custom":
            self._draw_custom(p, s, accent, handles)
            return
        draw_arena(p, self.fit.to_arena(), s, fill_alpha=45)
        if self.fit.kind == "three_chamber":  # the two walls between chambers, white over a dark edge
            for a, b in self.fit.wall_lines():
                for pen in (QPen(QColor(0, 0, 0, 170), 5.0 / s), QPen(QColor("#FFFFFF"), 2.4 / s)):
                    p.setPen(pen)
                    p.drawLine(QPointF(*a), QPointF(*b))
        if "rotation" in handles:
            cx, cy = self.fit.centre
            rx, ry = handles["rotation"]
            p.setPen(QPen(QColor(255, 255, 255, 160), 1.2 / s, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(cx, cy), QPointF(rx, ry))
        self._draw_letters(p, s)
        for name in self.fit.handle_names:
            x, y = handles[name]
            r = 7.0 / s
            p.setPen(QPen(QColor("#FFFFFF"), 2.0 / s))
            p.setBrush(accent)
            if name in ("width", "door", "door_l", "door_r", "inner", "platform", "target", "object_1_size",
                        "object_2_size", "cup_size"):
                p.drawRect(QRectF(x - r * 0.8, y - r * 0.8, r * 1.6, r * 1.6))
            elif name == "squash":
                p.drawPolygon(QPolygonF([QPointF(x, y - r * 1.1), QPointF(x + r * 1.1, y),
                                         QPointF(x, y + r * 1.1), QPointF(x - r * 1.1, y)]))
            elif name == "rotation":
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(accent, 3.0 / s))
                p.drawEllipse(QPointF(x, y), r, r)
                path = QPainterPath()
                path.moveTo(x + r, y - r * 0.6)
                path.lineTo(x + r, y + r * 0.2)
                path.lineTo(x + r * 0.3, y)
                p.drawPath(path)
            elif name == "centre":
                p.drawEllipse(QPointF(x, y), r * 1.2, r * 1.2)
                p.setPen(QPen(QColor("#FFFFFF"), 1.5 / s))
                p.drawLine(QPointF(x - r * 0.7, y), QPointF(x + r * 0.7, y))
                p.drawLine(QPointF(x, y - r * 0.7), QPointF(x, y + r * 0.7))
            else:
                p.drawEllipse(QPointF(x, y), r, r)
        self._draw_names(p, s, handles)

    def _draw_names(self, p: QPainter, s: float, handles: dict) -> None:
        """The objects' numbers (1, 2) beside their middle handles, and the per-video choice
        (``tags``) under them, white with a dark edge so they read on any floor."""
        names = {"object_1": "1", "object_2": "2"} if self.fit.kind == "object_box" else {}
        radius = {n: r for n, (_, _, r) in zip(("object_1", "object_2"), self.fit.objects, strict=True)} if (
            self.fit.kind == "object_box") else {}
        if self.fit.kind == "three_chamber":  # the cups' radius on screen, roughly: the share of the width
            corners = np.asarray(self.fit.corners, float)
            width = (np.hypot(*(corners[3] - corners[0])) + np.hypot(*(corners[2] - corners[1]))) / 2
            radius = dict.fromkeys(("cup_left", "cup_right"), self.fit.cup_radius_frac * width)
        f = QFont(self.font())
        f.setBold(True)
        f.setPixelSize(max(int(round(20 / s)), 4))
        small = QFont(f)
        small.setPixelSize(max(int(round(14 / s)), 4))
        for name in set(names) | set(self.tags):
            if name not in handles:
                continue
            x, y = handles[name]
            r = radius.get(name, 0.0)
            # the number above the circle, the choice below it, both clear of its outline
            for text, font, above in ((names.get(name, ""), f, True), (self.tags.get(name, ""), small, False)):
                if not text:
                    continue
                m = QFontMetricsF(font)
                base = y - r - 5.0 / s if above else y + r + 5.0 / s + m.capHeight()
                path = QPainterPath()
                path.addText(QPointF(x - m.horizontalAdvance(text) / 2, base), font, text)
                edge = QPen(QColor(0, 0, 0, 220), 4.0 / s)
                edge.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                p.strokePath(path, edge)
                p.fillPath(path, QColor("#FFFFFF"))

    def _draw_compartments(self, p: QPainter, s: float, accent: QColor, handles: dict) -> None:
        """Tail suspension: the compartments as numbered rectangles and the four handles."""
        arena = self.fit.to_arena()
        colour = "#E69F00"  # orange: readable on the cream background and on dark walls
        f = QFont(self.font())
        f.setBold(True)
        f.setPixelSize(max(int(round(22 / s)), 4))
        m = QFontMetricsF(f)
        for k, name in enumerate(arena.zone_names, start=1):
            poly = arena.zones[name]
            p.setBrush(QBrush(qcolor(colour, 40)))
            pen = QPen(qcolor(colour, 235), 2.0 / s)
            pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
            p.setPen(pen)
            p.drawPolygon(polygon(poly))
            x0, y0 = poly.min(axis=0)
            x1 = poly.max(axis=0)[0]
            path = QPainterPath()
            text = str(k)
            path.addText(QPointF((x0 + x1) / 2 - m.horizontalAdvance(text) / 2, y0 + 30 / s + m.capHeight() / 2),
                         f, text)
            edge = QPen(QColor(0, 0, 0, 220), 4.0 / s)
            edge.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.strokePath(path, edge)
            p.fillPath(path, QColor("#FFFFFF"))
        for name in self.fit.handle_names:
            x, y = handles[name]
            r = 7.0 / s
            p.setPen(QPen(QColor("#FFFFFF"), 2.0 / s))
            p.setBrush(accent)
            if name == "gap":
                p.drawRect(QRectF(x - r * 0.8, y - r * 0.8, r * 1.6, r * 1.6))
            elif name == "centre":
                p.drawEllipse(QPointF(x, y), r * 1.2, r * 1.2)
                p.setPen(QPen(QColor("#FFFFFF"), 1.5 / s))
                p.drawLine(QPointF(x - r * 0.7, y), QPointF(x + r * 0.7, y))
                p.drawLine(QPointF(x, y - r * 0.7), QPointF(x, y + r * 0.7))
            else:
                p.drawEllipse(QPointF(x, y), r, r)

    def _draw_custom(self, p: QPainter, s: float, accent: QColor, handles: dict) -> None:
        """Drawn zones: the outline of the whole floor, each zone in its own colour (a zone with one
        or two corners as a dashed line), the selected zone thicker, every corner as a small handle,
        the cross that moves everything, and the dashed scale line with its real length."""
        fit = self.fit
        colours = theme.custom_zone_colours(fit.zone_names)
        selected = fit.selected
        names = ["elsewhere", *fit.zone_names]

        def points(zone: str) -> list[tuple[float, float]]:
            return fit.floor if zone == "elsewhere" else fit.zones.get(zone, [])

        f = QFont(self.font())
        f.setBold(True)
        f.setPixelSize(max(int(round(15 / s)), 4))
        m = QFontMetricsF(f)
        for zone in names:
            pts = points(zone)
            if not pts:
                continue
            floor = zone == "elsewhere"
            colour = QColor("#FFFFFF") if floor else QColor(colours[zone])
            width = (3.6 if zone == selected else 2.0) / s
            poly = QPolygonF([QPointF(x, y) for x, y in pts])
            if len(pts) >= 3:
                if zone == selected:  # a dark edge under the selected zone: it reads on any floor
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.setPen(QPen(QColor(0, 0, 0, 140), width + 2.5 / s))
                    p.drawPolygon(poly)
                p.setBrush(Qt.BrushStyle.NoBrush if floor else QBrush(qcolor(colours[zone], 70)))
                pen = QPen(colour, width)
                pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
                p.setPen(pen)
                p.drawPolygon(poly)
            elif len(pts) == 2:
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(colour, width, Qt.PenStyle.DashLine))
                p.drawPolyline(poly)
            if len(pts) >= 3 and not floor:  # the zone's name in its middle
                xs, ys = zip(*pts, strict=True)
                text = theme.zone_words(zone)
                path = QPainterPath()
                path.addText(QPointF(sum(xs) / len(xs) - m.horizontalAdvance(text) / 2,
                                     sum(ys) / len(ys) + m.capHeight() / 2), f, text)
                edge = QPen(QColor(0, 0, 0, 220), 3.5 / s)
                edge.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                p.strokePath(path, edge)
                p.fillPath(path, QColor("#FFFFFF"))
        # the scale line: dashed, white over a dark edge, its real length beside it
        a, b = QPointF(*fit.scale_a), QPointF(*fit.scale_b)
        p.setPen(QPen(QColor(0, 0, 0, 170), 4.0 / s))
        p.drawLine(a, b)
        p.setPen(QPen(QColor("#FFFFFF"), 2.0 / s, Qt.PenStyle.DashLine))
        p.drawLine(a, b)
        if fit.scale_cm:
            text = f"{fit.scale_cm:g} cm"
            mid = QPointF((a.x() + b.x()) / 2, (a.y() + b.y()) / 2)
            path = QPainterPath()
            path.addText(QPointF(mid.x() - m.horizontalAdvance(text) / 2, mid.y() - 8 / s), f, text)
            edge = QPen(QColor(0, 0, 0, 220), 3.5 / s)
            p.strokePath(path, edge)
            p.fillPath(path, QColor("#FFFFFF"))
        for name in fit.handle_names:
            x, y = handles[name]
            p.setPen(QPen(QColor("#FFFFFF"), 1.6 / s))
            if name == "centre":
                r = 7.0 / s
                p.setBrush(accent)
                p.drawEllipse(QPointF(x, y), r * 1.2, r * 1.2)
                p.setPen(QPen(QColor("#FFFFFF"), 1.5 / s))
                p.drawLine(QPointF(x - r * 0.7, y), QPointF(x + r * 0.7, y))
                p.drawLine(QPointF(x, y - r * 0.7), QPointF(x, y + r * 0.7))
            elif name in ("scale_a", "scale_b"):
                r = 5.5 / s
                p.setBrush(accent)
                p.drawRect(QRectF(x - r, y - r, 2 * r, 2 * r))
            else:
                zone = name.rpartition(":")[0]
                r = (5.5 if zone == selected else 4.0) / s
                p.setBrush(QColor("#FFFFFF") if zone == "elsewhere" else QColor(colours.get(zone, "#9E9E9E")))
                p.setPen(QPen(QColor(0, 0, 0, 200) if zone == "elsewhere" else QColor("#FFFFFF"), 1.6 / s))
                p.drawEllipse(QPointF(x, y), r, r)

    def _draw_letters(self, p: QPainter, s: float) -> None:
        """A Y-maze's arm letters, white with a dark edge so they read on any floor."""
        letters = getattr(self.fit, "letter_points", None)
        if letters is None:
            return
        f = QFont(self.font())
        f.setBold(True)
        f.setPixelSize(max(int(round(22 / s)), 4))  # about 22 screen pixels high whatever the zoom
        for arm, (x, y) in letters().items():
            path = QPainterPath()
            text = arm.upper()
            m = QFontMetricsF(f)
            path.addText(QPointF(x - m.horizontalAdvance(text) / 2, y + m.capHeight() / 2), f, text)
            pen = QPen(QColor(0, 0, 0, 220), 4.0 / s)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.strokePath(path, pen)
            p.fillPath(path, QColor("#FFFFFF"))


# ---------------------------------------------------------------------------- timeline
# FrameState -> severity, worst wins where several frames share a pixel column:
# not found > worth a look > corrected or filled in > found
_SEVERITY = {0: 0, 1: 1, 4: 2, 5: 2, 2: 3, 3: 4}
_SEVERITY_COLOUR = {0: "none", 1: "good", 2: "corrected", 3: "doubtful", 4: "not_found"}


STRIP_TITLE_W = 74  # the left column of strips' titles, shared so that one moment is one x position


class Timeline(QWidget):
    """A strip coloured by how sure the tracker was over time, with the analysis window marked.
    Click or drag to move through the video. With a ``title`` the strip leaves the same left
    column for it as :class:`ZoneLanes`, so strips drawn one above the other line up."""

    seek = Signal(float)

    def __init__(self, parent: QWidget | None = None, title: str = "") -> None:
        super().__init__(parent)
        self.title = title
        self.gutter = STRIP_TITLE_W if title else 0
        self.time_s = np.zeros(0)
        self.severity = np.zeros(0, int)
        self.window: tuple[float, float] | None = None
        self.stretch: tuple[float | None, float | None] = (None, None)  # a marked stretch, in seconds
        self.position = 0.0
        self._cache: QImage | None = None
        self.setFixedHeight(34)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Green: animal found. Yellow: found, worth a look. Red: not found. Blue: corrected "
                        "by you or filled in between your corrections. The shaded ends lie outside the "
                        "analysis window. Click to go there.")

    def set_stretch(self, start: float | None, end: float | None) -> None:
        self.stretch = (start, end)
        self.update()

    def set_data(self, time_s: np.ndarray, state: np.ndarray, window: tuple[float, float] | None) -> None:
        self.time_s = np.asarray(time_s, float)
        lut = np.zeros(256, int)
        for k, v in _SEVERITY.items():
            lut[k] = v
        self.severity = lut[np.asarray(state, np.uint8)]
        self.window = window
        self._cache = None
        self.update()

    def set_window(self, window: tuple[float, float] | None) -> None:
        self.window = window
        self.update()

    def set_position(self, t: float) -> None:
        self.position = t
        self.update()

    def _span(self) -> tuple[float, float]:
        if len(self.time_s) == 0:
            return 0.0, 1.0
        return float(self.time_s[0]), float(self.time_s[-1]) + 1e-9

    def _x(self, t: float) -> float:
        a, b = self._span()
        return self.gutter + (t - a) / (b - a) * max(self.width() - self.gutter, 1)

    def _strip(self) -> QImage:
        w = max(self.width() - self.gutter, 1)
        if self._cache is not None and self._cache.width() == w:
            return self._cache
        img = QImage(w, 1, QImage.Format.Format_RGB32)
        img.fill(QColor(theme.STATE_COLOURS["none"]))
        if len(self.time_s):
            a, b = self._span()
            col = np.clip(((self.time_s - a) / (b - a) * w).astype(int), 0, w - 1)
            worst = np.zeros(w, int)
            np.maximum.at(worst, col, self.severity)
            # columns no frame fell into take their left neighbour (videos shorter than the strip)
            have = np.zeros(w, bool)
            have[col] = True
            idx = np.where(have, np.arange(w), 0)
            np.maximum.accumulate(idx, out=idx)
            worst = worst[idx]
            colours = {k: QColor(theme.STATE_COLOURS[v]).rgb() for k, v in _SEVERITY_COLOUR.items()}
            for x in range(w):
                img.setPixel(x, 0, colours[int(worst[x])])
        self._cache = img
        return img

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        t = theme.current()
        g = self.gutter
        bar = QRectF(g, 8, self.width() - g, self.height() - 16)
        if self.title:
            p.setPen(QColor(t.muted))
            p.drawText(QRectF(0, 0, g - 6, self.height()),
                       int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter), self.title)
        p.drawImage(bar, self._strip())
        if self.window is not None and len(self.time_s):
            x0, x1 = self._x(self.window[0]), self._x(self.window[1])
            shade = QColor(t.window)
            shade.setAlpha(170)
            p.fillRect(QRectF(g, 8, max(x0 - g, 0), bar.height()), shade)
            p.fillRect(QRectF(x1, 8, max(self.width() - x1, 0), bar.height()), shade)
            p.setPen(QPen(QColor(t.text), 2))
            p.drawLine(QPointF(x0, 2), QPointF(x0, self.height() - 2))
            p.drawLine(QPointF(x1, 2), QPointF(x1, self.height() - 2))
        self._paint_stretch(p, t)
        x = self._x(self.position)
        p.setPen(QPen(QColor(t.accent), 3))
        p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
        p.end()

    def _paint_stretch(self, p: QPainter, t: theme.Theme) -> None:
        """The marked stretch: a tinted band with a bracket above and below; one end alone is a
        bracket on its own."""
        a, b = self.stretch
        if (a is None and b is None) or not len(self.time_s):
            return
        h = self.height()
        ends = [x for x in (a, b) if x is not None]
        x0, x1 = self._x(min(ends)), self._x(max(ends))
        x1 = max(x1, x0 + 2)
        colour = QColor(t.text)
        if a is not None and b is not None:
            band = QColor(t.text)
            band.setAlpha(70)
            p.fillRect(QRectF(x0, 8, x1 - x0, h - 16), band)
        pen = QPen(colour, 2)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        p.setPen(pen)
        tick = 5.0
        if a is not None and b is not None:
            for y, dy in ((1.0, 1.0), (h - 1.0, -1.0)):
                p.drawLine(QPointF(x0, y), QPointF(x1, y))
                p.drawLine(QPointF(x0, y), QPointF(x0, y + dy * tick))
                p.drawLine(QPointF(x1, y), QPointF(x1, y + dy * tick))
        else:
            x = x0
            direction = 1.0 if a is not None else -1.0  # the bracket opens towards the rest of the stretch
            for y, dy in ((1.0, 1.0), (h - 1.0, -1.0)):
                p.drawLine(QPointF(x, y), QPointF(x + direction * tick, y))
                p.drawLine(QPointF(x, y), QPointF(x, y + dy * tick))

    def _seek_to(self, x: float) -> None:
        a, b = self._span()
        w = max(self.width() - self.gutter, 1)
        self.seek.emit(a + min(max((x - self.gutter) / w, 0.0), 1.0) * (b - a))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """A click on a red or yellow mark (or within a few pixels of one: they are often one pixel wide) goes
        to a second before that stretch begins; anywhere else, to the moment clicked."""
        from .stretches import block_start, lead_in

        x = event.position().x()
        if len(self.time_s):
            a, b = self._span()
            w = max(self.width() - self.gutter, 1)
            t = a + min(max((x - self.gutter) / w, 0.0), 1.0) * (b - a)
            start = block_start(self.time_s, self.severity >= 3, t, tolerance_s=3.0 * (b - a) / w)
            if start is not None:
                self.seek.emit(lead_in(start, a))
                return
        self._seek_to(x)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._seek_to(event.position().x())

    def resizeEvent(self, event) -> None:  # noqa: ANN001
        self._cache = None
        super().resizeEvent(event)


def state_legend() -> Legend:
    c = theme.STATE_COLOURS
    return Legend([(c["good"], "Found"), (c["doubtful"], "Worth a look"), (c["not_found"], "Not found"),
                   (c["corrected"], "Corrected by you")])


class ZoneLanes(QWidget):
    """Where the animal was over the whole video, as coloured strips one above the other: the
    software's zone, the hand scoring's (if any) and where the two differ. Paler where the animal
    was not found (the zone is the last one it was seen in). Click or drag to move through the video."""

    seek = Signal(float)
    LANE_H = 14
    GAP = 4
    TITLE_W = STRIP_TITLE_W

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.time_s = np.zeros(0)
        self.lanes: list[tuple[str, list[tuple[int, int, str]]]] = []  # title, runs (first, last, colour)
        self.window: tuple[float, float] | None = None
        self.position = 0.0
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._resize()

    def _resize(self) -> None:
        n = max(len(self.lanes), 1)
        self.setFixedHeight(n * self.LANE_H + (n - 1) * self.GAP + 8)

    @staticmethod
    def _runs(keys: list) -> list[tuple[int, int, Any]]:
        runs: list[tuple[int, int, Any]] = []
        for i, k in enumerate(keys):
            if runs and runs[-1][2] == k:
                runs[-1] = (runs[-1][0], i, k)
            else:
                runs.append((i, i, k))
        return runs

    def set_timeline(self, timeline, titles: tuple[str, str, str] = ("Software", "You", "Differ"),  # noqa: ANN001
                     colours: dict[str, str] | None = None) -> None:
        """Show a :class:`vole.scoring.ZoneTimeline` (None clears the strips). ``colours`` gives
        the colour of each label where it is not the usual one (the zones of a built test:
        :func:`theme.zone_colours_for`)."""
        colours = colours or {}
        self.lanes = []
        if timeline is None:
            self.time_s = np.zeros(0)
        else:
            self.time_s = np.asarray(timeline.time_s, float)
            self.window = timeline.window_s
            none = theme.STATE_COLOURS["none"]

            def colour(lab, found=True) -> str:  # noqa: ANN001
                c = QColor((colours.get(lab) or theme.label_colour(lab, none)) if lab is not None else none)
                if not found:
                    c = QColor(c.red() // 2 + 64, c.green() // 2 + 64, c.blue() // 2 + 64)
                return c.name()

            soft = [colour(lab, bool(f)) for lab, f in zip(timeline.software, timeline.found, strict=True)]
            self.lanes.append((titles[0], self._runs(soft)))
            if timeline.hand is not None:
                inside = np.zeros(len(self.time_s), bool)
                if timeline.scored_s is not None:
                    inside = (self.time_s >= timeline.scored_s[0]) & (self.time_s < timeline.scored_s[1])
                hand = [colour(lab) if ok and lab is not None else "" for lab, ok in
                        zip(timeline.hand, inside, strict=True)]
                self.lanes.append((titles[1], self._runs(hand)))
                differ = ["#D55E00" if d else "" for d in timeline.differs()]
                self.lanes.append((titles[2], self._runs(differ)))
        self._resize()
        self.update()

    def set_position(self, t: float) -> None:
        self.position = t
        self.update()

    def _span(self) -> tuple[float, float]:
        if len(self.time_s) == 0:
            return 0.0, 1.0
        return float(self.time_s[0]), float(self.time_s[-1]) + 1e-9

    def _x(self, t: float) -> float:
        a, b = self._span()
        w = max(self.width() - self.TITLE_W, 1)
        return self.TITLE_W + (t - a) / (b - a) * w

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        t = theme.current()
        n = len(self.time_s)
        for li, (title, runs) in enumerate(self.lanes):
            y = 4 + li * (self.LANE_H + self.GAP)
            p.setPen(QColor(t.muted))
            p.drawText(QRectF(0, y - 2, self.TITLE_W - 6, self.LANE_H + 4),
                       int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter), title)
            bg = QColor(t.text)
            bg.setAlpha(25)
            p.fillRect(QRectF(self.TITLE_W, y, self.width() - self.TITLE_W, self.LANE_H), bg)
            for a, b, c in runs:
                if not c:
                    continue
                x0 = self._x(float(self.time_s[a]))
                x1 = self._x(float(self.time_s[b + 1])) if b + 1 < n else float(self.width())
                p.fillRect(QRectF(x0, y, max(x1 - x0, 1.0), self.LANE_H), QColor(c))
        if self.window is not None and n:
            shade = QColor(t.window)
            shade.setAlpha(150)
            x0, x1 = self._x(self.window[0]), self._x(self.window[1])
            h = self.height()
            p.fillRect(QRectF(self.TITLE_W, 0, max(x0 - self.TITLE_W, 0), h), shade)
            p.fillRect(QRectF(x1, 0, max(self.width() - x1, 0), h), shade)
        if n:
            x = self._x(self.position)
            p.setPen(QPen(QColor(t.accent), 3))
            p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
        p.end()

    def _seek_to(self, x: float) -> None:
        a, b = self._span()
        w = max(self.width() - self.TITLE_W, 1)
        self.seek.emit(a + min(max((x - self.TITLE_W) / w, 0.0), 1.0) * (b - a))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._seek_to(event.position().x())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._seek_to(event.position().x())
