"""Step 7: the measures, pictures, the effect of the entry rule, and export."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
)

from .page_arena import VideoChooser
from .page_review import not_found_warning, window_quality
from .session import Session
from .threads import run_in_thread, to_qimage
from .widgets import Page, card, label

DECIMALS = {"count": 0, "s": 1, "%": 1, "cm": 1, "cm/s": 2}
PICTURE_FRAME = 30  # the frame the pictures are drawn on (as in eval/tools/epm_real.py)


def format_value(value: float | None, unit: str) -> str:
    """A measure for display: rounded to suit its unit; missing values are an empty string."""
    if value is None:
        return ""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(v):
        return ""
    return f"{v:,.{DECIMALS.get(unit, 2)}f}"


def rule_comparison(tracks, arena, definition, start_s: float | None) -> list[tuple[str, dict[str, float]]]:  # noqa: ANN001
    """Open- and closed-arm entries and open-arm time under three entry rules, same tracks."""
    from vole.measures import ZoneRule, compute_assay

    depth = definition.zone_rule.entry_depth_cm if definition.zone_rule.point != "body_share" else 2.0
    depth = depth or 2.0
    rules = [
        ("Body centre crosses the line", ZoneRule(entry_depth_cm=0.0)),
        (f"Body centre at least {depth:g} cm into the arm", ZoneRule(entry_depth_cm=depth)),
        ("At least 80% of the body in the arm", ZoneRule(point="body_share", body_share=0.8)),
    ]
    out = []
    for name, rule in rules:
        r = compute_assay(tracks, arena, replace(definition, zone_rule=rule), start_s=start_s)
        out.append((name, {k: r.values[k] for k in ("open_entries", "closed_entries", "open_time")}))
    return out


def make_pictures(video: Path, index, arena, tracks, result) -> tuple[np.ndarray, np.ndarray]:  # noqa: ANN001
    """The path picture and the heat map (BGR) for one analysed video."""
    from vole.plots import result_heatmap_picture, result_path_picture
    from vole.video import VideoReader

    with VideoReader(video, index=index) as reader:
        frame = reader.read(min(PICTURE_FRAME, reader.n_frames - 1), "bgr")
    return (result_path_picture(frame, arena, tracks, result),
            result_heatmap_picture(frame, arena, tracks, result))


def crop_to_arena(img: np.ndarray, arena, margin: int = 16) -> np.ndarray:  # noqa: ANN001
    pts = np.concatenate(list(arena.zones.values()))
    h, w = img.shape[:2]
    x0, y0 = np.floor(pts.min(axis=0)).astype(int) - margin
    x1, y1 = np.ceil(pts.max(axis=0)).astype(int) + margin
    return img[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)]


def export_all(session: Session, out_dir: Path) -> list[Path]:
    """Write the measure tables for all videos, and per video the frame table, run record and the
    two pictures. Runs off the window's thread."""
    from vole.export import write_frames_csv, write_long_csv, write_run_record, write_wide_csv

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arena = session.arena()
    done = session.done_results()
    results = {v.name: r.analysis.result for v, r in done}
    written = [write_long_csv(out_dir / "measures_long.csv", results),
               write_wide_csv(out_dir / "measures_wide.csv", results)]
    for v, r in done:
        a = r.analysis
        stem = v.path.stem
        written.append(write_frames_csv(out_dir / f"{stem}_frames.csv", r.tracks, arena, a.result))
        written.append(write_run_record(out_dir / f"{stem}_run.json", a.record))
        path_img, heat_img = make_pictures(v.path, v.index, arena, r.tracks, a.result)
        for suffix, img in (("path", path_img), ("heatmap", heat_img)):
            target = out_dir / f"{stem}_{suffix}.png"
            ok, buf = cv2.imencode(".png", img)
            if not ok:
                raise OSError(f"the picture {target.name} could not be encoded")
            target.write_bytes(buf.tobytes())
            written.append(target)
    return written


class ResultsPage(Page):
    def __init__(self, session: Session) -> None:
        super().__init__("Results", "The measures for each video. Point at a measure to see exactly how it "
                                    "is defined. Export saves everything for Excel, Prism or R.")
        self.session = session
        self.key: str | None = None
        self._pictures: dict[str, tuple] = {}
        self._comparisons_running: set[str] = set()

        top = QHBoxLayout()
        top.addWidget(label("Video", "sectionTitle", wrap=False))
        self.chooser = VideoChooser()
        self.chooser.combo.currentIndexChanged.connect(lambda _: self._show())
        top.addWidget(self.chooser, 1)
        top.addSpacing(20)
        self.export_button = QPushButton("Export results")
        self.export_button.setObjectName("primary")
        self.export_button.clicked.connect(self.export)
        self.open_button = QPushButton("Open folder")
        self.open_button.clicked.connect(self.open_folder)
        top.addWidget(self.open_button)
        top.addWidget(self.export_button)
        self.body_layout.addLayout(top)

        self.warning = label("", "warning")
        self.warning.setVisible(False)
        self.body_layout.addWidget(self.warning)

        row = QHBoxLayout()
        row.setSpacing(14)
        measures, ml = card()
        ml.addWidget(label("Measures", "sectionTitle"))
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Measure", "Value", "Unit"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setShowGrid(False)
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        head = self.table.horizontalHeader()
        head.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        head.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        head.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._explain)
        ml.addWidget(self.table)
        self.explain = label("Select a measure to see its definition.", "muted")
        self.explain.setMinimumHeight(60)
        ml.addWidget(self.explain)
        ml.addStretch(1)
        row.addWidget(measures, 5)

        pics, pl = card()
        pl.addWidget(label("Path and time spent", "sectionTitle"))
        pr = QHBoxLayout()
        self.path_pic = QLabel()
        self.heat_pic = QLabel()
        for pic in (self.path_pic, self.heat_pic):
            pic.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pic.setMinimumSize(260, 200)
            pr.addWidget(pic, 1)
        pl.addLayout(pr)
        pl.addWidget(label("Left: the path of the body centre during the analysis window, coloured by zone "
                           "(orange open, blue closed, purple centre). Right: where the animal spent its "
                           "time; brighter means longer.", "muted"))
        pl.addSpacing(8)
        pl.addWidget(label("Settings behind these numbers", "sectionTitle"))
        self.notes = label("", "muted")
        pl.addWidget(self.notes)
        pl.addStretch(1)
        row.addWidget(pics, 6)
        self.body_layout.addLayout(row)


        rules, rl = card()
        rl.addWidget(label("How the entry rule changes these numbers", "sectionTitle"))
        rl.addWidget(label("The same tracking, scored three ways. The rule you chose is marked.", "muted"))
        self.rules_table = QTableWidget(3, 4)
        self.rules_table.setHorizontalHeaderLabels(["Entry rule", "Open-arm entries", "Closed-arm entries",
                                                    "Open-arm time (s)"])
        self.rules_table.verticalHeader().setVisible(False)
        self.rules_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.rules_table.setShowGrid(False)
        self.rules_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.rules_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        rh = self.rules_table.horizontalHeader()
        rh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in (1, 2, 3):
            rh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        rl.addWidget(self.rules_table)
        self.body_layout.addWidget(rules)

        self.body_layout.addStretch(1)

        self.status = label("", "muted")
        self.bar.addWidget(self.status, 1)
        session.changed.connect(self._session_changed)

    # ------------------------------------------------------------------ showing
    def refresh(self) -> None:
        self.chooser.set_items([(v.key, v.name) for v, _ in self.session.done_results()])
        self._show()
        folder = self.session.out_dir
        self.status.setText(f"Results folder: {folder}" if folder else "")

    def _session_changed(self, what: str) -> None:
        if what in ("measures", "results", "assay"):
            self._pictures.clear()
            if self.isVisible():
                self._show()

    def _show(self) -> None:
        key = self.chooser.key()
        self.key = key
        r = self.session.results.get(key) if key else None
        entry = self.session.video(key) if key else None
        if r is None or r.analysis is None or entry is None:
            self.table.setRowCount(0)
            return
        result = r.analysis.result
        measures = result.definition.measures
        self.table.setRowCount(len(measures))
        for i, m in enumerate(measures):
            tip = m.definition + (f"\n\nSource: {m.citation}" if m.citation else "")
            for c, text in enumerate((m.label, format_value(result.values.get(m.id), m.unit), m.unit)):
                item = QTableWidgetItem(text)
                item.setToolTip(tip)
                if c == 1:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(i, c, item)
        self.table.resizeRowsToContents()
        height = self.table.horizontalHeader().height() + sum(
            self.table.rowHeight(i) for i in range(self.table.rowCount())) + 4
        self.table.setFixedHeight(height)

        warnings = list(result.warnings)
        missing, _ = window_quality(r)
        w = not_found_warning(missing)
        if w:
            warnings.insert(0, w)
        self.warning.setText("\n".join(warnings))
        self.warning.setVisible(bool(warnings))
        w0, w1 = result.window_s
        s = self.session
        self.notes.setText(
            f"Analysis window: {w0:.2f} s to {w1:.2f} s of the video ({s.duration_min:g} min from the start "
            f"of the test).\nAn entry counts when {s.entry_rule_words()}.\n"
            f"Scale: {s.fit.px_per_cm:.2f} pixels per cm, from {s.fit.arm_length_cm:g} cm arms.\n"
            f"{result.definition.notes}")
        self._show_pictures(key, entry, r)
        self._show_rules(key, r)

    def _explain(self) -> None:
        rows = {i.row() for i in self.table.selectedIndexes()}
        r = self.session.results.get(self.key) if self.key else None
        if not rows or r is None or r.analysis is None:
            return
        m = r.analysis.result.definition.measures[min(rows)]
        cite = f"<br><span style='color:gray'>Source: {m.citation}</span>" if m.citation else ""
        self.explain.setTextFormat(Qt.TextFormat.RichText)
        self.explain.setText(f"<b>{m.label}</b>: {m.definition}{cite}")

    def _show_pictures(self, key: str, entry, r) -> None:  # noqa: ANN001
        if key in self._pictures:
            self._set_pictures(*self._pictures[key])
            return
        self.path_pic.setText("Drawing…")
        self.heat_pic.setText("")
        arena = self.session.arena()
        analysis = r.analysis

        def work():
            path_img, heat_img = make_pictures(entry.path, entry.index, arena, r.tracks, analysis.result)
            return tuple(to_qimage(cv2.cvtColor(crop_to_arena(i, arena), cv2.COLOR_BGR2RGB))
                         for i in (path_img, heat_img))

        def done(images) -> None:  # noqa: ANN001
            self._pictures[key] = images
            if self.key == key:
                self._set_pictures(*images)

        run_in_thread(work, done, lambda e, _tb: self.path_pic.setText(f"The pictures could not be drawn: {e}"))

    def _set_pictures(self, path_img, heat_img) -> None:  # noqa: ANN001
        for pic, img in ((self.path_pic, path_img), (self.heat_pic, heat_img)):
            pic.setPixmap(QPixmap.fromImage(img).scaled(
                270, 320, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def _show_rules(self, key: str, r) -> None:  # noqa: ANN001
        if r.comparison is not None:
            self._fill_rules(r.comparison)
            return
        for row in range(3):
            for c in range(4):
                self.rules_table.setItem(row, c, QTableWidgetItem("…" if c else "Working it out…"))
        if key in self._comparisons_running:
            return
        self._comparisons_running.add(key)
        arena, definition, start = self.session.arena(), self.session.definition(), r.analysis.result.window_s[0]
        tracks = r.tracks

        def done(rows) -> None:  # noqa: ANN001
            self._comparisons_running.discard(key)
            r.comparison = rows
            if self.key == key:
                self._fill_rules(rows)

        def failed(e: BaseException, _tb: str) -> None:
            self._comparisons_running.discard(key)

        run_in_thread(lambda: rule_comparison(tracks, arena, definition, start), done, failed)

    def _fill_rules(self, rows) -> None:  # noqa: ANN001
        chosen = 2 if self.session.entry_rule == "share" else 1
        for i, (name, values) in enumerate(rows):
            cells = [name + ("  (your choice)" if i == chosen else ""),
                     format_value(values["open_entries"], "count"),
                     format_value(values["closed_entries"], "count"),
                     format_value(values["open_time"], "s")]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if i == chosen:
                    f = item.font()
                    f.setBold(True)
                    item.setFont(f)
                self.rules_table.setItem(i, c, item)
        self.rules_table.resizeRowsToContents()
        h = self.rules_table.horizontalHeader().height() + sum(self.rules_table.rowHeight(i) for i in range(3)) + 4
        self.rules_table.setFixedHeight(h)

    # ------------------------------------------------------------------ export
    def export(self) -> None:
        out = self.session.out_dir or self.session.default_out_dir()
        if out is None:
            return
        self.export_button.setEnabled(False)
        self.status.setText("Exporting…")

        def done(paths: list[Path]) -> None:
            self.export_button.setEnabled(True)
            self.status.setText(f"Saved {len(paths)} files to {out}")
            self.exported = paths

        def failed(e: BaseException, _tb: str) -> None:
            self.export_button.setEnabled(True)
            self.status.setText(f"Export failed: {e}. Check that the folder is writable and that no file "
                                "is open in another program, then try again.")

        run_in_thread(lambda: export_all(self.session, Path(out)), done, failed)

    def open_folder(self) -> None:
        out = self.session.out_dir
        if out is not None and Path(out).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(out)))
