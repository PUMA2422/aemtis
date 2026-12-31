"""Colours, type and the Qt style sheet shared by both windows.

One dark palette, two type families (Segoe UI Variable for text, Cascadia
Mono for numbers so counts do not jitter), and a single style sheet. Qt
renders everything at the screen's real resolution, so on a high-DPI
display (2560x1600 at 150-200 %) text and drawings stay sharp.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QColor, QFont, QFontDatabase

ASSETS = Path(__file__).resolve().parent / "assets"


def asset(name: str) -> str:
    return (ASSETS / name).as_posix()

# -- palette --------------------------------------------------------------

BACKGROUND = "#0b0f17"
SURFACE = "#121826"
SURFACE_2 = "#182032"
SURFACE_3 = "#1f2940"
BORDER = "#26314a"
BORDER_SOFT = "#1c2538"

TEXT = "#e7ecf5"
TEXT_DIM = "#9aa7bd"
TEXT_FAINT = "#5f6c84"

ACCENT = "#5b8cff"        # brand blue
ACCENT_2 = "#22d3ee"      # cyan, for the corridor and links
VIOLET = "#a78bfa"        # predictive / prediction cues

GREEN = "#22c55e"
AMBER = "#f59e0b"
RED = "#ef4444"
LAMP_OFF = "#273147"

SIGNAL = {"GREEN": GREEN, "YELLOW": AMBER, "AMBER": AMBER, "RED": RED, "OFF": LAMP_OFF}
LEVEL = {"info": TEXT_DIM, "warning": AMBER, "error": RED, "debug": TEXT_FAINT}

#: Vehicle colours, shared by the map and the legend.
VEHICLE = {
    "car": "#facc15",
    "motorcycle": "#fb7185",
    "auto_rickshaw": "#a3e635",
    "bus": "#60a5fa",
    "truck": "#cbd5e1",
    "emergency_ambulance": "#ffffff",
    "emergency_fire_engine": "#ff3b30",
}


def qcolor(hex_colour: str, alpha: int | None = None) -> QColor:
    colour = QColor(hex_colour)
    if alpha is not None:
        colour.setAlpha(alpha)
    return colour


# -- type ------------------------------------------------------------------

_SANS = ("Segoe UI Variable Text", "Segoe UI", "Inter", "Arial")
_DISPLAY = ("Segoe UI Variable Display", "Segoe UI Semibold", "Segoe UI", "Arial")
_MONO = ("Cascadia Mono", "Cascadia Code", "Consolas", "Courier New")


def _first_available(names: tuple[str, ...]) -> str:
    families = set(QFontDatabase.families())
    return next((name for name in names if name in families), names[-1])


_cache: dict[str, str] = {}


def family(kind: str) -> str:
    if kind not in _cache:
        _cache[kind] = _first_available({"sans": _SANS, "display": _DISPLAY, "mono": _MONO}[kind])
    return _cache[kind]


def font(size: float = 10, weight: int = 400, kind: str = "sans") -> QFont:
    f = QFont(family(kind))
    f.setPointSizeF(size)
    f.setWeight(QFont.Weight(weight))
    f.setHintingPreference(QFont.PreferNoHinting)  # smooth, even on high DPI
    return f


def mono(size: float = 10, weight: int = 400) -> QFont:
    return font(size, weight, "mono")


# -- style sheet -------------------------------------------------------------


def style_sheet() -> str:
    sans, mono_family = family("sans"), family("mono")
    return f"""
    * {{ font-family: "{sans}"; color: {TEXT}; }}
    QMainWindow, QWidget#Root {{ background: {BACKGROUND}; }}
    QToolTip {{ background: {SURFACE_3}; color: {TEXT}; border: 1px solid {BORDER}; padding: 6px; border-radius: 6px; }}

    QFrame#Card {{ background: {SURFACE}; border: 1px solid {BORDER_SOFT}; border-radius: 14px; }}
    QFrame#Header {{ background: transparent; }}
    QLabel#Title {{ font-size: 15pt; font-weight: 650; }}
    QLabel#Subtitle {{ color: {TEXT_FAINT}; font-size: 9pt; }}
    QLabel#Section {{ color: {TEXT_DIM}; font-size: 8.5pt; font-weight: 600; letter-spacing: 1px; }}
    QLabel#Dim {{ color: {TEXT_DIM}; }}
    QLabel#Faint {{ color: {TEXT_FAINT}; font-size: 8.5pt; }}
    QLabel#Strip {{ color: {TEXT_DIM}; font-size: 9pt; }}

    QPushButton {{
        background: {SURFACE_3}; border: 1px solid {BORDER}; border-radius: 9px;
        padding: 7px 14px; font-weight: 600; color: {TEXT};
    }}
    QPushButton:hover {{ background: #27324e; border-color: #34426a; }}
    QPushButton:pressed {{ background: #1a2338; }}
    QPushButton:disabled {{ color: {TEXT_FAINT}; background: {SURFACE_2}; border-color: {BORDER_SOFT}; }}
    QPushButton#Primary {{ background: {ACCENT}; border: none; color: white; }}
    QPushButton#Primary:hover {{ background: #6f9bff; }}
    QPushButton#Primary:disabled {{ background: #2a3a66; color: #8394bd; }}
    QPushButton#Danger {{ background: transparent; border: 1px solid #5b2a33; color: #fca5a5; }}
    QPushButton#Danger:hover {{ background: #2a1519; }}
    QPushButton#Danger:disabled {{ color: {TEXT_FAINT}; border-color: {BORDER_SOFT}; }}
    QPushButton#Warn {{ color: #fcd34d; }}
    QPushButton#Ghost {{ background: transparent; border: 1px solid {BORDER}; }}
    QPushButton#Chip {{ padding: 4px 10px; border-radius: 8px; font-weight: 600; }}
    QPushButton#Chip:checked {{ background: {ACCENT}; border-color: {ACCENT}; color: white; }}

    QComboBox {{
        background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 9px;
        padding: 6px 30px 6px 10px; min-height: 18px;
    }}
    QComboBox:hover {{ border-color: #34426a; }}
    QComboBox:disabled {{ color: {TEXT_FAINT}; }}
    QComboBox::drop-down {{ border: none; width: 28px; }}
    QComboBox::down-arrow {{ image: url("{asset('chevron-down.svg')}"); width: 12px; height: 12px; margin-right: 10px; }}
    QComboBox QAbstractItemView {{
        background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 8px;
        selection-background-color: {ACCENT}; selection-color: white; outline: none; padding: 4px;
    }}

    QCheckBox {{ spacing: 8px; color: {TEXT_DIM}; }}
    QCheckBox::indicator {{ width: 36px; height: 20px; image: url("{asset('toggle-off.svg')}"); }}
    QCheckBox::indicator:checked {{ image: url("{asset('toggle-on.svg')}"); }}
    QCheckBox:disabled {{ color: {TEXT_FAINT}; }}

    QPlainTextEdit, QTextEdit, QTextBrowser {{
        background: #0a0e16; border: 1px solid {BORDER_SOFT}; border-radius: 10px;
        padding: 8px; font-family: "{mono_family}"; font-size: 9pt; color: {TEXT_DIM};
        selection-background-color: {ACCENT};
    }}
    QScrollBar:vertical {{ background: transparent; width: 10px; margin: 4px 2px; }}
    QScrollBar::handle:vertical {{ background: {SURFACE_3}; border-radius: 4px; min-height: 30px; }}
    QScrollBar::handle:vertical:hover {{ background: #34426a; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
    QScrollBar:horizontal {{ height: 0; }}

    QSplitter::handle {{ background: transparent; }}
    QDialog {{ background: {SURFACE}; }}
    QMessageBox {{ background: {SURFACE}; }}
    """
