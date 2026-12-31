"""The dashboard's building blocks, painted with Qt.

Every widget here draws itself with anti-aliasing at the screen's real
resolution, so lamps, rings and charts stay sharp on high-DPI displays.
They only display: none of them talks to the application.
"""

from __future__ import annotations

import html
import math
import time
from collections import deque
from typing import Any

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFontMetricsF,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from gui import theme as T

DIRECTIONS = ("NORTH", "EAST", "SOUTH", "WEST")


def _painter(widget: QWidget) -> QPainter:
    painter = QPainter(widget)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    return painter


def _glow(painter: QPainter, centre: QPointF, radius: float, colour: str, strength: int = 120) -> None:
    gradient = QRadialGradient(centre, radius)
    gradient.setColorAt(0.0, T.qcolor(colour, strength))
    gradient.setColorAt(1.0, T.qcolor(colour, 0))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(gradient))
    painter.drawEllipse(centre, radius, radius)


# ---------------------------------------------------------------------------
# Containers and labels
# ---------------------------------------------------------------------------


class Card(QFrame):
    """A rounded panel with an optional small-caps section title."""

    def __init__(self, title: str | None = None, parent: QWidget | None = None, margins=(16, 14, 16, 14)):
        super().__init__(parent)
        self.setObjectName("Card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(*margins)
        self.body.setSpacing(8)
        if title:
            self.title = QLabel(title.upper())
            self.title.setObjectName("Section")
            self.body.addWidget(self.title)


class MetricTile(QWidget):
    """A small label over a value, for the strip of headline numbers."""

    def __init__(self, label: str, parent: QWidget | None = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(2)
        self.caption = QLabel(label.upper())
        self.caption.setObjectName("Section")
        self.value = QLabel("—")
        self.value.setFont(T.font(11.5, 650))
        self.value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.caption)
        layout.addWidget(self.value)
        self.setMinimumWidth(110)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set(self, text: str, colour: str | None = None, tooltip: str | None = None) -> None:
        self.value.setText(text)
        self.value.setStyleSheet(f"color: {colour or T.TEXT};")
        self.value.setToolTip(tooltip or text)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = _painter(self)
        painter.setPen(QPen(T.qcolor(T.BORDER_SOFT), 1))
        painter.setBrush(T.qcolor(T.SURFACE))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 12, 12)


class StatusChip(QWidget):
    """A slim 'CAPTION value' pill for secondary status."""

    def __init__(self, caption: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.caption = caption.upper()
        self._text = "—"
        self._colour = T.TEXT
        self.setFixedHeight(30)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set(self, text: str, colour: str | None = None) -> None:
        if text != self._text or (colour or T.TEXT) != self._colour:
            self._text, self._colour = text, colour or T.TEXT
            self.setToolTip(f"{self.caption.title()}: {text}")
            self.updateGeometry()
            self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        caption = QFontMetricsF(T.font(7.5, 700)).horizontalAdvance(self.caption)
        value = QFontMetricsF(T.font(9, 650)).horizontalAdvance(self._text)
        return QSize(int(caption + value + 34), 30)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(80, 30)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = _painter(self)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(QPen(T.qcolor(T.BORDER_SOFT), 1))
        painter.setBrush(T.qcolor(T.SURFACE))
        painter.drawRoundedRect(rect, 15, 15)
        painter.setFont(T.font(7.5, 700))
        painter.setPen(T.qcolor(T.TEXT_FAINT))
        caption_w = QFontMetricsF(T.font(7.5, 700)).horizontalAdvance(self.caption)
        painter.drawText(rect.adjusted(12, 0, 0, 0), Qt.AlignmentFlag.AlignVCenter, self.caption)
        painter.setFont(T.font(9, 650))
        painter.setPen(T.qcolor(self._colour))
        text_rect = rect.adjusted(20 + caption_w, 0, -10, 0)
        elided = QFontMetricsF(T.font(9, 650)).elidedText(self._text, Qt.TextElideMode.ElideRight, text_rect.width())
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter, elided)


class StatusPill(QWidget):
    """'RUNNING' with a softly pulsing dot; 'IDLE', 'STARTING', ... otherwise."""

    COLOURS = {"running": T.GREEN, "starting": T.AMBER, "stopping": T.AMBER, "failed": T.RED}

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._text = "idle"
        self.setFixedHeight(30)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.update)
        self._timer.start(60)

    def set_state(self, text: str) -> None:
        self._text = text
        self.setMinimumWidth(int(QFontMetricsF(T.font(9, 700)).horizontalAdvance(text.upper()) + 46))
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(int(QFontMetricsF(T.font(9, 700)).horizontalAdvance(self._text.upper()) + 46), 30)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = _painter(self)
        colour = self.COLOURS.get(self._text, T.TEXT_FAINT)
        rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        painter.setPen(QPen(T.qcolor(colour, 90), 1))
        painter.setBrush(T.qcolor(colour, 28))
        painter.drawRoundedRect(rect, rect.height() / 2, rect.height() / 2)
        centre = QPointF(rect.left() + 16, rect.center().y())
        if self._text == "running":
            phase = (math.sin(time.monotonic() * 3.0) + 1) / 2
            _glow(painter, centre, 7 + 5 * phase, colour, int(70 + 80 * phase))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(T.qcolor(colour))
        painter.drawEllipse(centre, 4, 4)
        painter.setPen(T.qcolor(colour))
        painter.setFont(T.font(9, 700))
        painter.drawText(rect.adjusted(28, 0, -10, 0), Qt.AlignmentFlag.AlignVCenter, self._text.upper())


class LogoMark(QWidget):
    """The app mark: a gradient disc with a three-light glyph."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedSize(40, 40)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = _painter(self)
        rect = QRectF(2, 2, 36, 36)
        gradient = QLinearGradient(rect.topLeft(), rect.bottomRight())
        gradient.setColorAt(0, QColor(T.ACCENT))
        gradient.setColorAt(1, QColor(T.VIOLET))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(gradient)
        painter.drawRoundedRect(rect, 11, 11)
        painter.setBrush(QColor(255, 255, 255, 235))
        for index, colour in enumerate((T.RED, T.AMBER, T.GREEN)):
            centre = QPointF(20, 11 + index * 9)
            painter.setBrush(QColor(colour))
            painter.drawEllipse(centre, 3.4, 3.4)


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------



class CountdownRing(QWidget):
    """Seconds of green left, as a ring that empties, with the stage name."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedSize(88, 88)
        self._remaining = 0.0
        self._total = 0.0
        self._colour = T.TEXT_FAINT
        self._label = "—"

    def set_state(self, remaining: float, total: float, colour: str, label: str) -> None:
        self._remaining, self._total, self._colour, self._label = remaining, max(total, remaining, 1.0), colour, label
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = _painter(self)
        rect = QRectF(9, 9, self.width() - 18, self.height() - 18)
        painter.setPen(QPen(T.qcolor(T.SURFACE_3), 8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawArc(rect, 0, 360 * 16)
        if self._remaining > 0:
            fraction = max(0.0, min(1.0, self._remaining / self._total))
            pen = QPen(T.qcolor(self._colour), 8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.drawArc(rect, 90 * 16, int(-fraction * 360 * 16))
        painter.setPen(T.qcolor(T.TEXT if self._remaining > 0 else T.TEXT_FAINT))
        painter.setFont(T.mono(14, 700))
        text = f"{self._remaining:.0f}" if self._remaining > 0 else "—"
        painter.drawText(rect.adjusted(0, -8, 0, -8), Qt.AlignmentFlag.AlignCenter, text)
        painter.setPen(T.qcolor(T.TEXT_FAINT))
        painter.setFont(T.font(7.5, 600))
        painter.drawText(rect.adjusted(4, 24, -4, 0), Qt.AlignmentFlag.AlignCenter, self._label)


class LedStrip(QWidget):
    """What the junction's signal node shows: one lamp per direction.

    The node's state (board or software twin) is drawn apart from the
    simulated signals, so a disagreement with the tabletop model is visible.
    A node in its lost-link fail-safe blinks red.
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedSize(122, 20)
        self._lamps: dict[str, str] = {}
        self._link_lost = False

    def show_lamps(self, lamps: dict[str, str], *, link_lost: bool = False) -> None:
        self._lamps, self._link_lost = dict(lamps), link_lost
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = _painter(self)
        blink = int(time.monotonic() * 2) % 2 == 0
        for index, direction in enumerate(DIRECTIONS):
            x = 7 + index * 29
            centre = QPointF(x, 10)
            colour = str(self._lamps.get(direction, "")).upper()
            if self._link_lost:
                fill = T.RED if blink else T.LAMP_OFF
            else:
                fill = T.SIGNAL.get(colour, T.LAMP_OFF) if colour else T.LAMP_OFF
            if fill != T.LAMP_OFF:
                _glow(painter, centre, 9, fill, 110)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(T.qcolor(fill))
            painter.drawEllipse(centre, 5, 5)
            painter.setPen(T.qcolor(T.TEXT_FAINT))
            painter.setFont(T.mono(7.5, 600))
            painter.drawText(QPointF(x + 9, 14), direction[0])


class ApproachRow(QWidget):
    """One approach: lamps, name, a queue bar and the numbers behind it."""

    BAR_FULL = 30  # queued vehicles for a full bar

    def __init__(self, direction: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.direction = direction
        self.setFixedHeight(36)
        self.setMinimumWidth(200)
        self._colour = "RED"
        self._queued = 0
        self._present = 0
        self._detail = ""
        self._has_data = False

    def update_from(self, colour: str, reading: Any) -> None:
        self._colour = str(colour or "RED").upper()
        if reading is None:
            self._has_data = False
        else:
            self._has_data = True
            self._queued = int(getattr(reading, "queued_count", 0))
            self._present = int(getattr(reading, "vehicle_count", 0))
            bits = []
            wait = float(getattr(reading, "max_waiting_time", 0.0))
            if wait >= 1:
                bits.append(f"wait {wait:.0f}s")
            trapped = int(getattr(reading, "trapped_count", 0) or 0)
            if trapped:
                bits.append(f"{trapped} behind incident")
            source = getattr(getattr(reading, "source", ""), "value", "")
            if getattr(reading, "from_camera", False):
                bits.append("camera")
            elif source == "EXTERNAL_API":
                bits.append("estimate")
            self._detail = " · ".join(bits)
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = _painter(self)
        width, height = self.width(), self.height()
        # lamp
        colour = T.SIGNAL.get(self._colour, T.LAMP_OFF)
        centre = QPointF(10, height / 2)
        if self._colour in ("GREEN", "YELLOW", "AMBER"):
            _glow(painter, centre, 12, colour, 120)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(T.qcolor(colour))
        painter.drawEllipse(centre, 6, 6)
        # name
        painter.setPen(T.qcolor(T.TEXT))
        painter.setFont(T.font(9.5, 650))
        painter.drawText(QRectF(26, 0, 70, height / 2 + 6), Qt.AlignmentFlag.AlignVCenter, self.direction.title())
        painter.setPen(T.qcolor(T.TEXT_FAINT))
        painter.setFont(T.font(8, 500))
        detail = painter.fontMetrics().elidedText(self._detail, Qt.TextElideMode.ElideRight, int(width - 32))
        painter.drawText(QRectF(26, height / 2 + 2, width - 30, height / 2 - 2), Qt.AlignmentFlag.AlignTop, detail)
        # bar
        left, right = 100.0, width - 74.0
        bar = QRectF(left, height / 2 - 9, max(20.0, right - left), 7)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(T.qcolor(T.SURFACE_3))
        painter.drawRoundedRect(bar, 3.5, 3.5)
        if self._has_data:
            present = min(1.0, self._present / self.BAR_FULL)
            queued = min(1.0, self._queued / self.BAR_FULL)
            painter.setBrush(T.qcolor(T.ACCENT, 70))
            painter.drawRoundedRect(QRectF(bar.left(), bar.top(), bar.width() * present, bar.height()), 3.5, 3.5)
            heat = T.GREEN if self._queued < 8 else (T.AMBER if self._queued < 16 else T.RED)
            painter.setBrush(T.qcolor(heat))
            painter.drawRoundedRect(QRectF(bar.left(), bar.top(), bar.width() * queued, bar.height()), 3.5, 3.5)
        # numbers
        painter.setFont(T.mono(9.5, 600))
        painter.setPen(T.qcolor(T.TEXT if self._queued else T.TEXT_DIM))
        text = f"{self._queued:>2} / {self._present:<2}" if self._has_data else "no data"
        painter.drawText(QRectF(width - 70, 0, 70, height / 2 + 6), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, text)


class Chip(QLabel):
    """A small rounded badge."""

    def __init__(self, text: str = "", colour: str = T.TEXT_DIM, parent: QWidget | None = None):
        super().__init__(text, parent)
        self.set(text, colour)

    def set(self, text: str, colour: str) -> None:
        self.setText(text)
        self.setVisible(bool(text))
        self.setStyleSheet(
            f"QLabel {{ color: {colour}; background: {QColor(colour).name()}22; border: 1px solid {colour}55;"
            f" border-radius: 8px; padding: 2px 8px; font-size: 8pt; font-weight: 700; }}"
        )


class JunctionCard(QFrame):
    """Everything the dashboard shows about one junction."""

    def __init__(self, junction_id: str, name: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.junction_id = junction_id
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(8)

        header = QHBoxLayout()
        badge = QLabel(junction_id)
        badge.setStyleSheet(
            f"QLabel {{ background: {T.ACCENT}22; color: {T.ACCENT}; border: 1px solid {T.ACCENT}66;"
            f" border-radius: 8px; padding: 2px 8px; font-weight: 800; }}"
        )
        title = QLabel(name)
        title.setFont(T.font(11, 650))
        title.setToolTip(name)
        title.setMinimumWidth(0)
        title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        header.addWidget(badge)
        header.addWidget(title, 1)
        outer.addLayout(header)

        top = QHBoxLayout()
        top.setSpacing(12)
        self.ring = CountdownRing()
        top.addWidget(self.ring)
        side = QVBoxLayout()
        side.setSpacing(6)
        self.stage = QLabel("starting")
        self.stage.setFont(T.font(10.5, 650))
        self.stage.setMinimumWidth(0)
        self.stage.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.alert = QLabel("")
        self.alert.setWordWrap(True)
        self.alert.setStyleSheet(f"color: {T.AMBER}; font-weight: 600; font-size: 8.5pt;")
        leds = QHBoxLayout()
        self.leds = LedStrip()
        self.leds.setToolTip("What this junction's signal node (Arduino or its software twin) is showing: N E S W")
        leds.addWidget(self.leds)
        leds.addStretch(1)
        self.node = QLabel("node: —")
        self.node.setObjectName("Faint")
        self.node.setWordWrap(True)
        self.node.setMinimumWidth(0)
        self.node.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        stage_row = QHBoxLayout()
        stage_row.setSpacing(6)
        self.mode_chip = Chip("", T.VIOLET)
        stage_row.addWidget(self.mode_chip)
        stage_row.addWidget(self.stage, 1)
        side.addLayout(stage_row)
        side.addWidget(self.alert)
        side.addLayout(leds)
        side.addWidget(self.node)
        side.addStretch(1)
        top.addLayout(side, 1)
        outer.addLayout(top)

        divider = QFrame()
        divider.setFixedHeight(1)
        divider.setStyleSheet(f"background: {T.BORDER_SOFT};")
        outer.addWidget(divider)
        columns = QHBoxLayout()
        left = QLabel("APPROACH")
        left.setObjectName("Section")
        right = QLabel("QUEUED / PRESENT")
        right.setObjectName("Section")
        columns.addWidget(left)
        columns.addStretch(1)
        columns.addWidget(right)
        outer.addLayout(columns)

        self.rows: dict[str, ApproachRow] = {}
        for direction in DIRECTIONS:
            row = ApproachRow(direction)
            self.rows[direction] = row
            outer.addWidget(row)

        self.reason = QLabel("")
        self.reason.setWordWrap(True)
        self.reason.setObjectName("Dim")
        self.reason.setStyleSheet(f"color: {T.TEXT_DIM}; font-size: 8.5pt;")
        self.reason.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.reason.setMinimumHeight(48)
        outer.addWidget(self.reason, 1)

    def update_from(self, state: Any, cycle: dict[str, Any], extra_alerts: tuple[str, ...] = ()) -> None:
        observation = state.observation
        colours = state.signal_colours or {}
        for direction, row in self.rows.items():
            reading = observation.approaches.get(direction) if observation is not None else None
            row.update_from(colours.get(direction, "RED"), reading)

        phase = state.phase_name or state.signal_state or "starting"
        remaining = float(state.green_remaining_s or state.remaining_s or 0.0)
        total = float(getattr(state.decision, "green_s", 0.0) or 0.0) if state.decision else 0.0
        upper = phase.upper()
        colour = T.AMBER if "YELLOW" in upper or upper == "AMBER" else (T.RED if "RED" in upper else T.GREEN)
        green_dirs = [d.title() for d, c in colours.items() if str(c).upper() == "GREEN"]
        # The ring already names the green approach; the line says the rest.
        self.stage.setText("" if green_dirs else phase.title())
        self.stage.setStyleSheet(f"color: {T.TEXT_DIM}; font-size: 9pt;")
        self.ring.set_state(remaining if remaining > 0 else 0.0, total, colour, phase.upper()[:12])

        mode = (cycle or {}).get("mode")
        if (cycle or {}).get("last_event") == "STOPPED":
            self.mode_chip.set("STOPPED", T.TEXT_FAINT)
        elif mode == "PRIORITY":
            self.mode_chip.set("PRIORITY MODE", T.AMBER)
        elif mode == "NORMAL":
            self.mode_chip.set("NORMAL CYCLE", T.TEXT_DIM)
        else:
            self.mode_chip.set("", T.TEXT_DIM)

        node = state.node
        if node is None:
            self.node.setText("node: not configured")
            self.leds.show_lamps({})
        elif node.state == "disabled":
            self.node.setText(f"{node.node_id} disabled — {node.detail or 'output off'}")
            self.leds.show_lamps({})
        elif node.backend == "hardware" and node.online:
            firmware = f" · fw {node.firmware}" if node.firmware else ""
            degraded = " · ACK missing" if node.state == "degraded" else ""
            self.node.setText(
                f"<span style='color:{T.AMBER if degraded else T.GREEN}'>● {node.node_id} Arduino</span>"
                f" on {node.channel or node.port}{firmware} · {node.acknowledgements}/{node.commands_sent} ack{degraded}"
            )
            self.leds.show_lamps(node.lamps, link_lost=node.link_lost)
        elif node.backend == "simulated":
            detail = node.detail.replace("software twin (", "").rstrip(")")
            self.node.setText(f"<span style='color:{T.ACCENT}'>● {node.node_id} software twin</span> — {html.escape(detail)}")
            self.leds.show_lamps(node.lamps, link_lost=node.link_lost)
        else:
            self.node.setText(f"<span style='color:{T.RED}'>● {node.node_id} offline</span> — {html.escape(node.detail or 'no hardware')}")
            self.leds.show_lamps(node.lamps, link_lost=node.link_lost)

        alerts = []
        if observation is not None:
            vehicle = getattr(observation, "emergency_vehicle", None)
            if vehicle is not None:
                eta = getattr(vehicle, "eta_s", None)
                when = f" in {eta:.0f}s" if eta else ""
                alerts.append(f"🚑 {vehicle.vehicle_class} on {vehicle.approach or '?'}{when}")
            incident = getattr(observation, "incident", None)
            if incident is not None:
                kind = getattr(incident.type, "value", str(incident.type))
                alerts.append(f"⚠ {kind} on {incident.approach or 'all approaches'}")
        alerts.extend(extra_alerts)
        self.alert.setText("   ".join(alerts))
        self.alert.setVisible(bool(alerts))

        decision = state.decision
        self.reason.setText(decision.reason if decision is not None else "")


# ---------------------------------------------------------------------------
# The corridor at a glance
# ---------------------------------------------------------------------------


class CorridorView(QWidget):
    """J5 — J6 — J7 as a live schematic.

    North is on the left (the corridor runs north to south along Wardha
    Road).  Each junction is a cross whose arms take the colour of their
    signal, with a bar for the arm's queue.  A link turns red while its
    queue reaches back to the junction upstream (spillback).  When a
    junction reports a platoon heading to its neighbour (predictive mode),
    chevrons stream along the link with the platoon's size.
    """

    #: Arm direction in the drawing (north points left).
    ARM = {"NORTH": (-1, 0), "SOUTH": (1, 0), "EAST": (0, -1), "WEST": (0, 1)}

    def __init__(self, junctions: list[tuple[str, str]], parent: QWidget | None = None):
        super().__init__(parent)
        self.junctions = junctions
        self.setMinimumHeight(170)
        self._snapshot: Any = None
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.update)
        self._timer.start(40)

    def set_snapshot(self, snapshot: Any) -> None:
        self._snapshot = snapshot
        # Animate only while a run is live; a stopped corridor stands still.
        running = bool(getattr(snapshot, "running", False))
        if running and not self._timer.isActive():
            self._timer.start(40)
        elif not running and self._timer.isActive():
            self._timer.stop()
            self.update()

    def _centres(self) -> dict[str, QPointF]:
        width, height = self.width(), self.height()
        n = max(1, len(self.junctions))
        margin = 90.0
        step = (width - 2 * margin) / max(1, n - 1)
        return {jid: QPointF(margin + i * step, height / 2 + 6) for i, (jid, _) in enumerate(self.junctions)}

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = _painter(self)
        centres = self._centres()
        snapshot = self._snapshot
        arm = 46.0
        now = time.monotonic()

        corridor = (getattr(snapshot, "corridor", None) or {}) if snapshot else {}
        spill_active = set((corridor.get("spillback") or {}).get("active") or [])
        platoons = corridor.get("platoons") or []
        cycle = corridor.get("cycle") or {}

        # compass hint, and the run's state when it is not live
        painter.setPen(T.qcolor(T.TEXT_FAINT))
        painter.setFont(T.font(8, 600))
        painter.drawText(QRectF(8, 6, 300, 16), Qt.AlignmentFlag.AlignLeft, "◀ NORTH        Wardha Road corridor        SOUTH ▶")
        status = getattr(snapshot, "simulator_status", "") if snapshot else ""
        if snapshot is not None and not snapshot.running and status in ("stopped", "ended"):
            painter.setPen(T.qcolor(T.AMBER))
            painter.drawText(QRectF(0, self.height() - 18, self.width(), 16), Qt.AlignmentFlag.AlignCenter,
                             f"RUN {status.upper()} at t = {snapshot.sim_time:,.0f} s · all signals red")

        ids = [jid for jid, _ in self.junctions]
        # links
        for a, b in zip(ids, ids[1:]):
            pa, pb = centres[a], centres[b]
            start, end = QPointF(pa.x() + arm, pa.y()), QPointF(pb.x() - arm, pb.y())
            spilled = f"{a}->{b}" in spill_active or f"{b}->{a}" in spill_active
            colour = T.RED if spilled else T.ACCENT_2
            gradient = QLinearGradient(start, end)
            gradient.setColorAt(0, T.qcolor(colour, 140))
            gradient.setColorAt(0.5, T.qcolor(colour, 60))
            gradient.setColorAt(1, T.qcolor(colour, 140))
            painter.setPen(QPen(QBrush(gradient), 10, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(start, end)
            painter.setPen(QPen(T.qcolor(T.BACKGROUND, 200), 1.2, Qt.PenStyle.DashLine))
            painter.drawLine(start, end)

        # platoons: chevrons streaming towards the receiving junction
        for item in platoons:
            source, target = item.get("from"), item.get("to")
            if source not in centres or target not in centres:
                continue
            ps, pt = centres[source], centres[target]
            direction = 1.0 if pt.x() > ps.x() else -1.0
            y = ps.y() + (-9 if direction > 0 else 9)
            x0 = ps.x() + direction * arm
            x1 = pt.x() - direction * arm
            length = abs(x1 - x0)
            vehicles = int(item.get("vehicles", 0) or 0)
            count = max(2, min(7, vehicles // 2 + 1))
            offset = (now * 60.0) % (length / count if count else length)
            painter.setPen(QPen(T.qcolor(T.VIOLET, 230), 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            for k in range(count):
                d = offset + k * length / count
                x = x0 + direction * d
                painter.drawLine(QPointF(x - direction * 5, y - 4), QPointF(x, y))
                painter.drawLine(QPointF(x - direction * 5, y + 4), QPointF(x, y))
            mid = QPointF((x0 + x1) / 2, y + (-14 if direction > 0 else 16))
            painter.setFont(T.font(8, 700))
            painter.setPen(T.qcolor(T.VIOLET))
            painter.drawText(QRectF(mid.x() - 60, mid.y() - 8, 120, 16), Qt.AlignmentFlag.AlignCenter,
                             f"{vehicles} veh → {target}")

        # junctions
        junctions = getattr(snapshot, "junctions", {}) if snapshot else {}
        for jid, name in self.junctions:
            centre = centres[jid]
            state = junctions.get(jid)
            colours = (state.signal_colours if state else {}) or {}
            observation = state.observation if state else None
            for direction, (dx, dy) in self.ARM.items():
                colour = T.SIGNAL.get(str(colours.get(direction, "RED")).upper(), T.LAMP_OFF)
                tip = QPointF(centre.x() + dx * arm, centre.y() + dy * arm)
                painter.setPen(QPen(T.qcolor(T.SURFACE_3), 9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                painter.drawLine(centre, tip)
                painter.setPen(QPen(T.qcolor(colour), 3.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                inner = QPointF(centre.x() + dx * 14, centre.y() + dy * 14)
                painter.drawLine(inner, tip)
                if str(colours.get(direction, "")).upper() == "GREEN":
                    _glow(painter, QPointF(centre.x() + dx * 22, centre.y() + dy * 22), 16, T.GREEN, 90)
                # queue bar beside the arm
                queued = 0
                if observation is not None and direction in observation.approaches:
                    queued = int(observation.approaches[direction].queued_count)
                if queued:
                    frac = min(1.0, queued / 30.0)
                    heat = T.GREEN if queued < 8 else (T.AMBER if queued < 16 else T.RED)
                    painter.setPen(QPen(T.qcolor(heat, 220), 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                    ox, oy = (-dy * 9, dx * 9)
                    a = QPointF(tip.x() + ox, tip.y() + oy)
                    b = QPointF(tip.x() + ox - dx * arm * 0.8 * frac, tip.y() + oy - dy * arm * 0.8 * frac)
                    painter.drawLine(a, b)
            mode = (cycle.get(jid) or {}).get("mode")
            ring = T.AMBER if mode == "PRIORITY" else T.ACCENT
            _glow(painter, centre, 22, ring, 70)
            painter.setPen(QPen(T.qcolor(ring), 2))
            painter.setBrush(T.qcolor(T.SURFACE))
            painter.drawEllipse(centre, 15, 15)
            painter.setPen(T.qcolor(T.TEXT))
            painter.setFont(T.font(9, 800))
            painter.drawText(QRectF(centre.x() - 15, centre.y() - 15, 30, 30), Qt.AlignmentFlag.AlignCenter, jid)
            painter.setPen(T.qcolor(T.TEXT_DIM))
            painter.setFont(T.font(8.5, 600))
            painter.drawText(QRectF(centre.x() - 90, centre.y() + arm + 6, 180, 16), Qt.AlignmentFlag.AlignCenter, name)


# ---------------------------------------------------------------------------
# Queue trend
# ---------------------------------------------------------------------------


class TrendChart(QWidget):
    """Queued vehicles per junction over the last minutes of simulated time."""

    COLOURS = (T.ACCENT, T.ACCENT_2, T.VIOLET, T.GREEN)

    def __init__(self, junction_ids: list[str], window_s: float = 600.0, parent: QWidget | None = None):
        super().__init__(parent)
        self.ids = junction_ids
        self.window_s = window_s
        self.setMinimumHeight(150)
        self._series: dict[str, deque] = {jid: deque(maxlen=2000) for jid in junction_ids}
        self._last_t: float | None = None

    def reset(self) -> None:
        for series in self._series.values():
            series.clear()
        self._last_t = None
        self.update()

    def add(self, sim_time: float, queues: dict[str, int]) -> None:
        if self._last_t is not None and sim_time < self._last_t:
            self.reset()  # a new run
        if self._last_t is not None and sim_time - self._last_t < 2.0:
            return
        self._last_t = sim_time
        for jid in self.ids:
            self._series[jid].append((sim_time, float(queues.get(jid, 0))))
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = _painter(self)
        rect = QRectF(self.rect()).adjusted(34, 24, -10, -22)
        points = [p for series in self._series.values() for p in series]
        painter.setFont(T.font(8, 600))
        # legend
        x = rect.left()
        for index, jid in enumerate(self.ids):
            colour = self.COLOURS[index % len(self.COLOURS)]
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(T.qcolor(colour))
            painter.drawRoundedRect(QRectF(x, 6, 14, 6), 3, 3)
            painter.setPen(T.qcolor(T.TEXT_DIM))
            painter.drawText(QPointF(x + 18, 13), jid)
            x += 54
        if not points:
            painter.setPen(T.qcolor(T.TEXT_FAINT))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "queues appear here once a run starts")
            return
        t_max = max(p[0] for p in points)
        t_min = max(min(p[0] for p in points), t_max - self.window_s)
        span = max(30.0, t_max - t_min)
        y_max = max(10.0, max(p[1] for p in points if p[0] >= t_min) * 1.15)
        # grid
        painter.setPen(QPen(T.qcolor(T.BORDER_SOFT), 1))
        painter.setFont(T.mono(7.5))
        for k in range(4):
            y = rect.bottom() - rect.height() * k / 3
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            painter.setPen(T.qcolor(T.TEXT_FAINT))
            painter.drawText(QRectF(0, y - 7, 30, 14), Qt.AlignmentFlag.AlignRight, f"{y_max * k / 3:.0f}")
            painter.setPen(QPen(T.qcolor(T.BORDER_SOFT), 1))
        painter.setPen(T.qcolor(T.TEXT_FAINT))
        painter.drawText(QRectF(rect.left(), rect.bottom() + 4, 120, 14), Qt.AlignmentFlag.AlignLeft,
                         f"−{span / 60:.0f} min")
        painter.drawText(QRectF(rect.right() - 120, rect.bottom() + 4, 120, 14), Qt.AlignmentFlag.AlignRight, "now")

        def to_xy(t: float, v: float) -> QPointF:
            return QPointF(rect.left() + rect.width() * (t - (t_max - span)) / span,
                           rect.bottom() - rect.height() * min(1.0, v / y_max))

        for index, jid in enumerate(self.ids):
            data = [p for p in self._series[jid] if p[0] >= t_max - span]
            if len(data) < 2:
                continue
            colour = self.COLOURS[index % len(self.COLOURS)]
            path = QPainterPath(to_xy(*data[0]))
            for t, v in data[1:]:
                path.lineTo(to_xy(t, v))
            area = QPainterPath(path)
            area.lineTo(to_xy(data[-1][0], 0))
            area.lineTo(to_xy(data[0][0], 0))
            area.closeSubpath()
            gradient = QLinearGradient(rect.topLeft(), rect.bottomLeft())
            gradient.setColorAt(0, T.qcolor(colour, 60))
            gradient.setColorAt(1, T.qcolor(colour, 0))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(gradient))
            painter.drawPath(area)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(T.qcolor(colour), 2))
            painter.drawPath(path)
            last = to_xy(*data[-1])
            _glow(painter, last, 8, colour, 160)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(T.qcolor(colour))
            painter.drawEllipse(last, 3, 3)


# ---------------------------------------------------------------------------
# Text panes
# ---------------------------------------------------------------------------


class EventLog(QTextBrowser):
    """Decisions and system events, newest at the bottom, colour-coded."""

    MAX_ROWS = 300

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setOpenLinks(False)
        self._key: tuple[int, str] | None = None
        self.document().setDefaultStyleSheet(
            f"body {{ color: {T.TEXT_DIM}; }} .t {{ color: {T.TEXT_FAINT}; }}"
        )

    def update_from(self, events: tuple[dict[str, Any], ...]) -> None:
        if not events:
            return
        newest = events[-1]
        key = (len(events), str(newest.get("time")))
        if key == self._key:
            return
        self._key = key
        bar = self.verticalScrollBar()
        at_bottom = bar.value() >= bar.maximum() - 4
        rows = []
        for event in events[-self.MAX_ROWS:]:
            stamp = str(event.get("time", ""))[11:19]
            level = str(event.get("level", "info"))
            colour = T.LEVEL.get(level, T.TEXT_DIM)
            message = str(event.get("message", ""))
            junction = event.get("junction_id")
            if junction and message.startswith(f"{junction} "):
                message = message[len(junction) + 1:]  # the badge already says it
            badge = ""
            if junction:
                badge = (f"<span style='color:{T.ACCENT}; background:{T.ACCENT}22; font-weight:700;'>"
                         f"&nbsp;{html.escape(str(junction))}&nbsp;</span> ")
            if event.get("prediction") or message.startswith("Early green") or "Early green (prediction)" in message:
                colour = T.VIOLET
            rows.append(
                f"<div style='margin:0 0 3px 0'><span class='t'>{stamp}</span>&nbsp;&nbsp;{badge}"
                f"<span style='color:{colour}'>{html.escape(message)}</span></div>"
            )
        self.setHtml("".join(rows))
        if at_bottom or self._key[0] <= 2:
            bar.setValue(bar.maximum())


class WhyPanel(QTextBrowser):
    """The latest decision, explained: the reason, then every option weighed."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._last: str | None = None
        self.setPlaceholderText("The reason for the latest signal decision appears here.")

    def show_decision(self, decision: Any) -> None:
        if decision is None:
            return
        key = f"{decision.junction_id}{decision.sim_time}{decision.reason}"
        if key == self._last:
            return
        self._last = key
        scores = sorted((decision.competing_scores or {}).items(), key=lambda kv: kv[1], reverse=True)
        best = max([decision.score] + [v for _, v in scores] + [1.0])
        bars = []
        for name, value in [(decision.movement, decision.score)] + scores:
            width = max(2, int(160 * max(0.0, value) / best))
            chosen = name == decision.movement
            colour = T.GREEN if chosen else T.TEXT_FAINT
            bars.append(
                f"<tr><td style='color:{T.TEXT if chosen else T.TEXT_DIM}; padding-right:10px'>{html.escape(name)}</td>"
                f"<td><div style='background:{colour}; width:{width}px; height:8px;'></div></td>"
                f"<td style='color:{T.TEXT_DIM}; padding-left:8px'>{value:.1f}</td></tr>"
            )
        reason = html.escape(decision.reason)
        if reason.startswith("Early green (prediction)"):
            reason = f"<span style='color:{T.VIOLET}; font-weight:700'>Early green (prediction)</span>{reason[24:]}"
        influence = (f"<p style='color:{T.ACCENT_2}'>Neighbour influence: {html.escape(decision.influenced_by)}</p>"
                     if decision.influenced_by else "")
        self.setHtml(
            f"<p style='color:{T.TEXT}; font-size:10.5pt; font-weight:700'>{html.escape(decision.junction_id)} → "
            f"{html.escape(decision.movement)} <span style='color:{T.TEXT_FAINT}; font-weight:400'>"
            f"&nbsp; t = {decision.sim_time:.0f} s · source {html.escape(decision.source.value)}</span></p>"
            f"<p style='color:{T.TEXT_DIM}; line-height:140%'>{reason}</p>{influence}"
            f"<p style='color:{T.TEXT_FAINT}; margin-top:8px'>OPTIONS WEIGHED</p><table>{''.join(bars)}</table>"
        )
