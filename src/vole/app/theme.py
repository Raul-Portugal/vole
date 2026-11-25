"""Colours and the style sheet: quiet neutrals, one accent, light and dark."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QGuiApplication, QPalette
from PySide6.QtWidgets import QApplication

# Data colours (not part of the interface accent): zone groups and frame states.
# Exposed places orange, sheltered ones blue, the same in every test.
GROUP_COLOURS = {"open": "#E69F00", "closed": "#0072B2", "centre": "#CC79A7",
                 "wall": "#0072B2", "light": "#E69F00", "dark": "#0072B2",
                 # a water maze: the target quadrant in its own colour, the others as two
                 "target": "#009E73", "adjacent": "#0072B2", "opposite": "#E69F00",
                 # a place-preference box: the two sides told apart, the centre as elsewhere
                 "left": "#E69F00", "right": "#0072B2",
                 "start": "#8A9099"}  # a T-maze's start arm: neutral grey
GROUP_WORDS = {"open": "Open arms", "closed": "Closed arms", "centre": "Centre",
               "wall": "Near the walls", "light": "Light compartment", "dark": "Dark compartment",
               "target": "Target quadrant", "adjacent": "Adjacent quadrants", "opposite": "Opposite quadrant",
               "left": "Left compartment", "right": "Right compartment"}
# Thin lines of the zones that overlap the main ones (a water maze's platform, the zone around it
# and the inner edge of the band along the wall), by the zone whose outline is drawn; the same
# colours as vole.plots.LAYER_COLOURS_BGR.
LAYER_COLOURS = {"platform": "#D55E00", "near_platform": "#D55E00", "open_water": "#CC79A7",
                 "target_hole": "#D55E00",
                 # the tests explored with the nose: objects, cups and holes, by their layer (light grey,
                 # as vole.plots.OTHER_COLOUR_BGR, with a dark edge so they read on any floor)
                 "objects": "#C8C8C8", "cups": "#C8C8C8", "holes": "#C8C8C8"}
LAYER_DASHED = {"near_platform", "open_water"}  # drawn dashed; the platform's own edge is solid
# A Y-maze's arms are told apart, so each has its own colour (Okabe & Ito, as above); its centre
# keeps the centre colour. The same colours are used by vole.plots for the pictures.
ZONE_COLOURS = {"arm_a": "#E69F00", "arm_b": "#0072B2", "arm_c": "#009E73"}
ZONE_WORDS = {"arm_a": "Arm A", "arm_b": "Arm B", "arm_c": "Arm C"}
LEGENDS = {"plus_maze": [(GROUP_COLOURS[g], GROUP_WORDS[g]) for g in ("open", "closed", "centre")],
           "y_maze": [*((ZONE_COLOURS[z], ZONE_WORDS[z]) for z in ("arm_a", "arm_b", "arm_c")),
                      (GROUP_COLOURS["centre"], "Centre")],
           "compartments": [("#E69F00", "A compartment: one mouse in each")],
           "open_field": [(GROUP_COLOURS["centre"], "Centre"), (GROUP_COLOURS["wall"], "Near the walls")],
           "zero_maze": [(GROUP_COLOURS["open"], "Open quarters"), (GROUP_COLOURS["closed"], "Closed quarters")],
           "light_dark": [(GROUP_COLOURS["light"], "Light compartment"),
                          (GROUP_COLOURS["dark"], "Dark compartment")],
           "water_maze": [(GROUP_COLOURS["target"], "Target quadrant"), (GROUP_COLOURS["adjacent"], "Adjacent"),
                          (GROUP_COLOURS["opposite"], "Opposite"), (LAYER_COLOURS["platform"], "Platform"),
                          (LAYER_COLOURS["open_water"], "Wall band")],
           "barnes_maze": [(GROUP_COLOURS["target"], "Target quadrant"), (GROUP_COLOURS["adjacent"], "Adjacent"),
                           (GROUP_COLOURS["opposite"], "Opposite"), (LAYER_COLOURS["target_hole"], "Target hole"),
                           ("#C8C8C8", "Holes")],
           "t_maze": [(GROUP_COLOURS["left"], "Left arm"), (GROUP_COLOURS["right"], "Right arm"),
                      (GROUP_COLOURS["start"], "Start arm"), (GROUP_COLOURS["centre"], "Junction")],
           "place_preference": [(GROUP_COLOURS["left"], "Left compartment"), (GROUP_COLOURS["centre"], "Centre"),
                                (GROUP_COLOURS["right"], "Right compartment")],
           "object_box": [(GROUP_COLOURS["centre"], "Centre"), (GROUP_COLOURS["wall"], "Near the walls"),
                          (LAYER_COLOURS["objects"], "Objects 1 and 2 (grey circles)")],
           "three_chamber": [(GROUP_COLOURS["left"], "Left chamber"), (GROUP_COLOURS["centre"], "Centre chamber"),
                             (GROUP_COLOURS["right"], "Right chamber"), (LAYER_COLOURS["cups"], "Cups (grey circles)")],
           "hole_board": [(GROUP_COLOURS["centre"], "Centre"), (GROUP_COLOURS["wall"], "Near the walls"),
                          (LAYER_COLOURS["holes"], "Holes (grey circles)")]}
DARK_TEXT_ON = {"#E69F00", "#F0E442", "#56B4E9", "#4CBAC3"}  # fills light enough to need dark text on them
# (the last is the dark theme's accent, the colour of "still" in a compartment test)


def label_colour(lab: str, default: str = "#9E9E9E") -> str:
    """The colour of a zone group (``open``), a Y-maze zone (``arm_a``) or a scoring label."""
    return ZONE_COLOURS.get(lab) or GROUP_COLOURS.get(lab) or default


# A test built in the test builder: its zones take these colours in the order the test names them
# (Okabe & Ito, cycling), and the rest of the floor ("elsewhere") is neutral grey. The same colours
# as vole.plots.CUSTOM_COLOURS_BGR, so the pictures match the screens.
CUSTOM_PALETTE = ("#E69F00", "#0072B2", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#F0E442")
ELSEWHERE_COLOUR = "#8A9099"
ELSEWHERE = "elsewhere"  # vole.measures.builder.FLOOR_ZONE


def custom_zone_colours(zone_names) -> dict[str, str]:  # noqa: ANN001 - any iterable of names
    """The colour of each zone of a built test, by its place in the test's list of zones."""
    names = [z for z in zone_names if z != ELSEWHERE]
    out = {z: CUSTOM_PALETTE[i % len(CUSTOM_PALETTE)] for i, z in enumerate(names)}
    out[ELSEWHERE] = ELSEWHERE_COLOUR
    return out


def zone_words(zone: str) -> str:
    """A built test's zone in words: ``novel_object`` -> "novel object"."""
    return "Elsewhere on the floor" if zone == ELSEWHERE else zone.replace("_", " ")


def custom_legend(zone_names) -> list[tuple[str, str]]:  # noqa: ANN001
    """The colour key of a built test's zones, the rest of the floor last."""
    colours = custom_zone_colours(zone_names)
    return [(colours[z], zone_words(z)) for z in [*[z for z in zone_names if z != ELSEWHERE], ELSEWHERE]]


def zone_colours_for(arena) -> dict[str, str] | None:  # noqa: ANN001 - vole.arena.Arena
    """Colours by zone name for an arena whose zones are coloured by their own names (a built
    test), else ``None`` (use :func:`label_colour`)."""
    if arena is None or getattr(arena, "kind", "") != "custom":
        return None
    return custom_zone_colours(arena.zone_names)
# Animals sharing an arena (the social test): one colour per animal, kept with its name; unlike the
# open field's zone colours (purple centre, blue walls) and bright enough to read on a video frame.
ANIMAL_COLOURS = ("#E69F00", "#56B4E9", "#F0E442", "#009E73")


def animal_colour(i: int) -> str:
    return ANIMAL_COLOURS[i % len(ANIMAL_COLOURS)]


STATE_COLOURS = {"good": "#3A9E7A", "doubtful": "#E2B33C", "not_found": "#D55E00", "none": "#8A9099",
                 "corrected": "#56B4E9"}  # corrected by the user, or filled in between corrections


@dataclass(frozen=True)
class Theme:
    name: str
    window: str
    surface: str
    sunken: str
    border: str
    text: str
    muted: str
    accent: str
    accent_text: str
    accent_soft: str
    warning_bg: str
    warning_text: str
    error_text: str
    video_bg: str


LIGHT = Theme(
    name="light", window="#F4F5F7", surface="#FFFFFF", sunken="#ECEEF1", border="#DDE1E6",
    text="#1C2026", muted="#5E6773", accent="#0F7C86", accent_text="#FFFFFF", accent_soft="#DCEFF0",
    warning_bg="#FFF4DA", warning_text="#6B4A00", error_text="#B3261E", video_bg="#1E2125",
)
DARK = Theme(
    name="dark", window="#16181C", surface="#1F2227", sunken="#262A30", border="#33383F",
    text="#E7E9EC", muted="#9AA3AE", accent="#4CBAC3", accent_text="#0E1A1C", accent_soft="#1E3A3D",
    warning_bg="#3A3016", warning_text="#F3D58A", error_text="#FF8A80", video_bg="#0E0F11",
)

_current: Theme = LIGHT


def current() -> Theme:
    return _current


def system_prefers_dark() -> bool:
    try:
        return QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark
    except AttributeError:
        return False


def apply(app: QApplication, choice: str = "system") -> Theme:
    """Apply ``"light"``, ``"dark"`` or ``"system"`` to the whole application."""
    global _current
    theme = (DARK if system_prefers_dark() else LIGHT) if choice == "system" else (
        DARK if choice == "dark" else LIGHT)
    _current = theme
    app.setStyle("Fusion")
    pal = QPalette()
    roles = {
        QPalette.ColorRole.Window: theme.window, QPalette.ColorRole.WindowText: theme.text,
        QPalette.ColorRole.Base: theme.surface, QPalette.ColorRole.AlternateBase: theme.sunken,
        QPalette.ColorRole.Text: theme.text, QPalette.ColorRole.Button: theme.surface,
        QPalette.ColorRole.ButtonText: theme.text, QPalette.ColorRole.Highlight: theme.accent,
        QPalette.ColorRole.HighlightedText: theme.accent_text, QPalette.ColorRole.ToolTipBase: theme.surface,
        QPalette.ColorRole.ToolTipText: theme.text, QPalette.ColorRole.PlaceholderText: theme.muted,
        QPalette.ColorRole.Link: theme.accent, QPalette.ColorRole.Mid: theme.border,
    }
    for role, colour in roles.items():
        pal.setColor(role, QColor(colour))
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, QColor(theme.muted))
    app.setPalette(pal)
    # Fusion outlines radio buttons and check boxes in a darker shade of the window colour,
    # which vanishes on a dark window: give those a lighter window colour of their own.
    marks = QPalette(pal)
    marks.setColor(QPalette.ColorRole.Window, QColor("#9AA3AE" if theme is DARK else theme.window))
    for cls in ("QRadioButton", "QCheckBox"):
        app.setPalette(marks, cls)
    app.setStyleSheet(style_sheet(theme))
    return theme


def style_sheet(t: Theme) -> str:
    return f"""
    QWidget {{ font-size: 10pt; color: {t.text}; }}
    QMainWindow, #page, #pageBody {{ background: {t.window}; }}
    QScrollArea {{ border: none; background: {t.window}; }}
    #sidebar {{ background: {t.surface}; border-right: 1px solid {t.border}; }}
    #appTitle {{ font-size: 15pt; font-weight: 600; }}
    #appSubtitle {{ color: {t.muted}; }}
    #stepButton {{ text-align: left; padding: 9px 12px; border: none; border-radius: 8px;
                   background: transparent; color: {t.text}; }}
    #stepButton:hover:enabled {{ background: {t.sunken}; }}
    #stepButton:checked {{ background: {t.accent_soft}; }}
    #stepText {{ color: {t.text}; }}
    #stepText[current="true"] {{ font-weight: 600; }}
    #stepText:disabled, #stepMark:disabled {{ color: {t.muted}; }}
    #stepMark {{ color: {t.muted}; }}
    #stepMark[done="true"] {{ color: {t.accent}; font-weight: 700; }}
    #pageTitle {{ font-size: 18pt; font-weight: 600; }}
    #pageIntro {{ color: {t.muted}; font-size: 10.5pt; }}
    #sectionTitle {{ font-size: 11.5pt; font-weight: 600; }}
    #muted {{ color: {t.muted}; }}
    #card {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: 10px; }}
    #warning {{ background: {t.warning_bg}; color: {t.warning_text}; border-radius: 8px; padding: 10px 12px; }}
    #error {{ color: {t.error_text}; }}
    #guide {{ background: {t.accent_soft}; border-bottom: 1px solid {t.border}; }}
    #guideText {{ color: {t.text}; font-size: 10.5pt; }}
    #bigNumber {{ font-size: 15pt; font-weight: 600; }}
    QPushButton {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: 7px;
                   padding: 6px 14px; min-height: 18px; }}
    QPushButton:hover:enabled {{ background: {t.sunken}; }}
    QPushButton:disabled {{ color: {t.muted}; }}
    QPushButton#primary {{ background: {t.accent}; color: {t.accent_text}; border: 1px solid {t.accent};
                           font-weight: 600; padding: 7px 18px; }}
    QPushButton#primary:hover:enabled {{ background: {t.accent}; }}
    QPushButton#primary:disabled {{ background: {t.sunken}; color: {t.muted}; border: 1px solid {t.border}; }}
    QLineEdit {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: 6px;
                 padding: 4px 8px; min-height: 20px; }}
    QSpinBox, QDoubleSpinBox, QComboBox {{ min-height: 24px; }}
    QRadioButton, QCheckBox {{ spacing: 8px; }}
    QTableWidget, QListWidget {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: 8px;
                   gridline-color: {t.border}; }}
    QTableWidget::item:selected, QListWidget::item:selected {{ background: {t.accent_soft}; color: {t.text}; }}
    QHeaderView::section {{ background: {t.sunken}; color: {t.muted}; border: none;
                   border-bottom: 1px solid {t.border}; padding: 6px 8px; font-weight: 600; }}
    QProgressBar {{ background: {t.sunken}; border: none; border-radius: 4px; height: 8px;
                   text-align: center; color: transparent; max-height: 8px; }}
    QProgressBar::chunk {{ background: {t.accent}; border-radius: 4px; }}
    QSlider::groove:horizontal {{ height: 4px; background: {t.border}; border-radius: 2px; }}
    QSlider::sub-page:horizontal {{ background: {t.accent}; border-radius: 2px; }}
    QSlider::handle:horizontal {{ background: {t.surface}; border: 2px solid {t.accent}; width: 12px;
                   height: 12px; margin: -6px 0; border-radius: 8px; }}
    QToolTip {{ background: {t.surface}; color: {t.text}; border: 1px solid {t.border}; padding: 6px; }}
    """
