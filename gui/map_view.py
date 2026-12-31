"""The map window: the simulated traffic over the real map of the corridor.

A separate window from the dashboard.  Drawn with Qt at the screen's real
resolution and with anti-aliasing, it shows:

* the OpenStreetMap map around Variety Square, Jhansi Rani Square and
  Panchsheel Talkies Square (optionally darkened to match the dashboard);
* every simulated lane, and the signal at every stop line in the colour the
  controller set;
* every vehicle, coloured by class and moving smoothly between engine
  frames; emergency vehicles pulse; incidents are marked where they block a
  lane;
* platoons a junction is releasing towards its neighbour (predictive mode),
  as chevrons streaming along the link;
* live-traffic probes, when live traffic is in use;
* a floating heads-up card, a legend, a scale bar and the OSM attribution.

Drag to pan, scroll to zoom around the cursor, double-click to zoom in.
The window only *reads* (the latest engine frame and the state store), so
it can be opened and closed at any time.
"""

from __future__ import annotations

import logging
import math
import queue
import time
from typing import Any, Callable

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QWidget

from controller.settings import Settings
from controller.state_store import StateStore
from gui import theme as T
from gui.map_tiles import (  # re-exported for callers of the old module
    ATTRIBUTION,
    TILE,
    TileCache,
    describe_tiles,
    latlon_to_pixel,
    metres_per_pixel,
    pixel_to_latlon,
)

__all__ = ["MapWindow", "run_with_map", "describe_tiles", "latlon_to_pixel", "metres_per_pixel"]

LOGGER = logging.getLogger(__name__)

SIGNAL_FILL = {"G": T.GREEN, "g": "#86efac", "y": T.AMBER, "r": T.RED, "s": T.RED}

#: Drawn width of each vehicle class, metres.
WIDTH_M = {
    "car": 1.8,
    "motorcycle": 0.8,
    "auto_rickshaw": 1.4,
    "bus": 2.5,
    "truck": 2.5,
    "emergency_ambulance": 2.0,
    "emergency_fire_engine": 2.5,
}
#: Label detail on the map, cycled by the "Labels" button (or the L key):
#: full names and readings, short ids only, or no labels at all.
LABEL_MODES = ("full", "short", "none")

LEGEND = (
    ("car", T.VEHICLE["car"]), ("motorcycle", T.VEHICLE["motorcycle"]), ("auto", T.VEHICLE["auto_rickshaw"]),
    ("bus", T.VEHICLE["bus"]), ("truck", T.VEHICLE["truck"]), ("emergency", T.VEHICLE["emergency_fire_engine"]),
)


#: Hue rotation by 180 degrees (the CSS filter matrix), applied after an
#: inversion: light becomes dark but every hue comes back to where it was,
#: so water stays blue, parks green and hospital crosses red.
_HUE_180 = (
    (-0.574, 1.430, 0.144),
    (0.426, 0.430, 0.144),
    (0.426, 1.430, -0.856),
)


def _darken(image: QImage) -> QPixmap:
    """A night version of a map tile that keeps the map's colours honest.

    Inverts lightness (white streets become dark), rotates hue back by 180
    degrees so colours mean what they meant, then dims and cools it slightly
    to sit under the dashboard's palette.  Needs numpy; without it a plain
    darkened tile is used (lighter, colours untouched).
    """
    image = image.convertToFormat(QImage.Format.Format_ARGB32)
    try:
        import numpy as np
    except ImportError:
        painter = QPainter(image)
        painter.fillRect(image.rect(), QColor(8, 12, 22, 150))
        painter.end()
        return QPixmap.fromImage(image)

    width, height = image.width(), image.height()
    buffer = np.frombuffer(image.constBits(), dtype=np.uint8, count=image.sizeInBytes())
    pixels = buffer.reshape(height, image.bytesPerLine())[:, : width * 4].reshape(height, width, 4)
    bgr = pixels[..., :3].astype(np.float32)
    rgb = 255.0 - bgr[..., ::-1]                       # invert
    matrix = np.array(_HUE_180, dtype=np.float32)
    rgb = rgb @ matrix.T                                # rotate hue back
    rgb = rgb * 0.82 + np.array([4.0, 8.0, 18.0], dtype=np.float32)  # dim, cool
    out = np.empty((height, width, 4), dtype=np.uint8)
    out[..., :3] = np.clip(rgb[..., ::-1], 0, 255).astype(np.uint8)
    out[..., 3] = pixels[..., 3]
    result = QImage(out.tobytes(), width, height, width * 4, QImage.Format.Format_ARGB32)
    return QPixmap.fromImage(result.copy())


class MapCanvas(QWidget):
    """The map itself: tiles, roads, signals, vehicles and overlays."""

    def __init__(self, owner: "MapWindow"):
        super().__init__(owner)
        self.owner = owner
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self._drag: QPointF | None = None

    # -- interaction --------------------------------------------------------

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag is not None:
            delta = event.position() - self._drag
            self._drag = event.position()
            self.owner.pan(-delta.x(), -delta.y())

    def mouseReleaseEvent(self, _event) -> None:  # noqa: N802
        self._drag = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def wheelEvent(self, event) -> None:  # noqa: N802
        steps = event.angleDelta().y() / 120.0
        self.owner.zoom_by(0.25 * steps, event.position())

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        self.owner.zoom_by(1.0, event.position())

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        try:
            self.owner.paint(painter, self.width(), self.height())
        except Exception as error:  # noqa: BLE001 - a repaint must never kill the window
            LOGGER.debug("Map repaint failed: %s", error)
        finally:
            painter.end()


class MapWindow(QWidget):
    """Draws the network, the signals and the vehicles over the map."""

    def __init__(self, settings: Settings, store: StateStore, application: Callable[[], Any], parent=None):
        super().__init__(parent)
        from simulation.network import Network

        self.settings = settings
        self.store = store
        self.application = application
        self.config = dict(settings.application.get("map", {}))
        self.network = Network.load(settings.network_file())
        self.projection = self.network.projection
        self.min_zoom = float(self.config.get("min_zoom", 15))
        self.max_zoom = float(self.config.get("max_zoom", 19.5))
        self.tiles = TileCache(
            settings.root / str(self.config.get("tile_cache", "data/map_tiles")),
            str(self.config.get("tile_url", "https://tile.openstreetmap.org/{z}/{x}/{y}.png")),
            float(self.config.get("tile_max_age_days", 14)),
        )
        self._pixmaps: dict[tuple[int, int, int, bool], QPixmap] = {}
        self._frames: tuple[Any, Any] = (None, None)
        self._frame_arrived = time.monotonic()
        self._frame_interval = 0.5
        self._closed = False
        self.show_tiles = True
        self.dark = bool(self.config.get("dark", True))
        labels = str(self.config.get("labels", "full")).lower()
        self.labels = labels if labels in LABEL_MODES else "full"
        self._live_title = False

        # geometry in lat/lon, computed once
        self._lanes = [
            [self.projection.to_latlon(*p) for p in lane.shape.points]
            for edge in self.network.edges.values() for lane in edge.lanes
        ]
        self._stop_bars = self._build_stop_bars()

        self.setWindowTitle("AEMTIS map — Nagpur corridor (simulated traffic)")
        self.setObjectName("MapRoot")
        self.setStyleSheet(f"QWidget#MapRoot {{ background: {T.BACKGROUND}; }}")
        self.canvas = MapCanvas(self)

        self.toolbar = QWidget(self)
        bar = QHBoxLayout(self.toolbar)
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(6)
        self._tiles_button = self._chip("Map", True, self._toggle_tiles)
        self._dark_button = self._chip("Dark", self.dark, self._toggle_dark)
        self._labels_button = QPushButton()
        self._labels_button.setObjectName("Chip")
        self._labels_button.setFixedHeight(32)
        self._labels_button.setToolTip(
            "Junction and probe labels: full names, short ids, or none  (shortcut: L)"
        )
        self._labels_button.clicked.connect(self.cycle_labels)
        self._show_label_mode()
        bar.addWidget(self._tiles_button)
        bar.addWidget(self._dark_button)
        bar.addWidget(self._labels_button)
        shortcut = QShortcut(QKeySequence("L"), self)
        shortcut.activated.connect(self.cycle_labels)
        for text, slot in (("−", lambda: self.zoom_by(-1)), ("+", lambda: self.zoom_by(1)), ("Fit", self.fit)):
            button = QPushButton(text)
            button.setObjectName("Chip")
            button.setFixedHeight(32)
            button.clicked.connect(slot)
            bar.addWidget(button)

        self.zoom = float(self.config.get("zoom", 17))
        centre = self.network.junctions.get("J6") or next(iter(self.network.junctions.values()))
        self.centre = self.projection.to_latlon(*centre.centre)
        self.resize(*self._initial_size())

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(int(self.config.get("refresh_ms", 33)))

    def _initial_size(self) -> tuple[int, int]:
        geometry = str(self.config.get("geometry", "980x840"))
        try:
            width, height = (int(v) for v in geometry.lower().split("x"))
        except ValueError:
            width, height = 980, 840
        return width, height

    def _chip(self, text: str, checked: bool, slot) -> QPushButton:
        button = QPushButton(text)
        button.setObjectName("Chip")
        button.setCheckable(True)
        button.setChecked(checked)
        button.setFixedHeight(32)
        button.toggled.connect(slot)
        return button

    def resizeEvent(self, event) -> None:  # noqa: N802
        self.canvas.setGeometry(0, 0, self.width(), self.height())
        self._place_toolbar()
        super().resizeEvent(event)

    #: The status card needs about this much width for its text.
    CARD_MIN_WIDTH = 430.0

    def _place_toolbar(self) -> None:
        """Toolbar top-right beside the status card, or under it when the
        window is too narrow for both on one row."""
        self.toolbar.adjustSize()
        beside = self.width() - self.toolbar.width() - 42 >= self.CARD_MIN_WIDTH
        self.toolbar.move(self.width() - self.toolbar.width() - 14, 14 if beside else 116)
        self.canvas.update()

    def _card_width(self, width: int) -> float:
        if self.toolbar.y() <= 14:
            return min(560.0, width - self.toolbar.width() - 42.0)
        return min(560.0, width - 28.0)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if not getattr(self, "_fitted", False):
            self._fitted = True
            QTimer.singleShot(0, self.fit)

    # -- view ----------------------------------------------------------------

    def _toggle_tiles(self, on: bool) -> None:
        self.show_tiles = on
        self.canvas.update()

    def cycle_labels(self) -> None:
        """Full -> short -> none -> full."""
        self.labels = LABEL_MODES[(LABEL_MODES.index(self.labels) + 1) % len(LABEL_MODES)]
        self._show_label_mode()
        self.canvas.update()

    def _show_label_mode(self) -> None:
        self._labels_button.setText(f"Labels: {self.labels.title()}")
        self._place_toolbar()  # the button's width changes with its text

    def _toggle_dark(self, on: bool) -> None:
        self.dark = on
        self.canvas.update()

    def _origin(self, width: float, height: float) -> tuple[float, float]:
        cx, cy = latlon_to_pixel(self.centre[0], self.centre[1], self.zoom)
        return cx - width / 2.0, cy - height / 2.0

    def pan(self, dx: float, dy: float) -> None:
        cx, cy = latlon_to_pixel(self.centre[0], self.centre[1], self.zoom)
        self.centre = pixel_to_latlon(cx + dx, cy + dy, self.zoom)
        self.canvas.update()

    def zoom_by(self, delta: float, anchor: QPointF | None = None) -> None:
        new = max(self.min_zoom, min(self.max_zoom, self.zoom + delta))
        if abs(new - self.zoom) < 1e-6:
            return
        width, height = self.canvas.width(), self.canvas.height()
        if anchor is None:
            anchor = QPointF(width / 2.0, height / 2.0)
        ox, oy = self._origin(width, height)
        lat, lon = pixel_to_latlon(ox + anchor.x(), oy + anchor.y(), self.zoom)  # point under the cursor
        self.zoom = new
        px, py = latlon_to_pixel(lat, lon, self.zoom)
        self.centre = pixel_to_latlon(px - anchor.x() + width / 2.0, py - anchor.y() + height / 2.0, self.zoom)
        self.canvas.update()

    def fit(self) -> None:
        x0, y0, x1, y1 = self.network.bounds(margin=60)
        lat0, lon0 = self.projection.to_latlon(x0, y0)
        lat1, lon1 = self.projection.to_latlon(x1, y1)
        width, height = max(200, self.canvas.width()), max(200, self.canvas.height() - 60)
        ax, ay = latlon_to_pixel(lat1, lon0, 0)
        bx, by = latlon_to_pixel(lat0, lon1, 0)
        span_x, span_y = abs(bx - ax), abs(by - ay)
        zoom = math.log2(min(width / max(span_x, 1e-9), height / max(span_y, 1e-9)))
        self.zoom = max(self.min_zoom, min(self.max_zoom, zoom))
        self.centre = ((lat0 + lat1) / 2.0, (lon0 + lon1) / 2.0)
        self.canvas.update()

    # -- data ----------------------------------------------------------------

    def _tick(self) -> None:
        if self._closed:
            return
        try:
            while True:
                self.tiles.ready.get_nowait()  # new tiles: the next paint picks them up
        except queue.Empty:
            pass
        application = self.application()
        adapter = getattr(application, "adapter", None) if application is not None else None
        frame = adapter.frame() if adapter is not None and hasattr(adapter, "frame") else None
        if frame is not None:
            previous, current = self._frames
            now = time.monotonic()
            if current is None or frame.sim_time != current.sim_time:
                if current is not None:
                    self._frame_interval = max(0.03, min(1.0, now - self._frame_arrived))
                self._frames = (current, frame)
                self._frame_arrived = now
        self.canvas.update()

    def _build_stop_bars(self) -> list[tuple[tuple[float, float], tuple[float, float], str, int]]:
        bars = []
        half = self.network.lane_width / 2.0
        for junction_id, links in self.network.links_by_junction.items():
            lanes: dict[str, int] = {}
            for link in links:
                current = lanes.get(link.from_lane)
                if current is None or link.direction == "s":
                    lanes[link.from_lane] = link.index
            for lane_id, index in lanes.items():
                lane = self.network.lanes[lane_id]
                x, y, heading = lane.shape.at(lane.length - 0.5)
                nx, ny = -math.sin(heading), math.cos(heading)
                a = self.projection.to_latlon(x - nx * half, y - ny * half)
                b = self.projection.to_latlon(x + nx * half, y + ny * half)
                bars.append((a, b, junction_id, index))
        return bars

    # -- painting ------------------------------------------------------------

    def paint(self, painter: QPainter, width: int, height: int) -> None:
        ox, oy = self._origin(width, height)

        def screen(lat: float, lon: float) -> QPointF:
            px, py = latlon_to_pixel(lat, lon, self.zoom)
            return QPointF(px - ox, py - oy)

        def from_metres(x: float, y: float) -> QPointF:
            return screen(*self.projection.to_latlon(x, y))

        painter.fillRect(0, 0, width, height, QColor("#0d1320" if self.dark else "#e8e6e1"))
        if self.show_tiles:
            self._paint_tiles(painter, ox, oy, width, height)
        scale = 1.0 / metres_per_pixel(self.projection.latitude, self.zoom)  # px per metre
        now = time.monotonic()

        # lanes
        lane_colour = T.qcolor("#8ea3c7" if self.dark else "#56627a", 150 if self.show_tiles else 220)
        pen = QPen(lane_colour, 1.2 if self.show_tiles else max(2.0, 3.2 * scale), Qt.PenStyle.DashLine if self.show_tiles else Qt.PenStyle.SolidLine)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        for lane in self._lanes:
            path = QPainterPath(screen(*lane[0]))
            for point in lane[1:]:
                path.lineTo(screen(*point))
            painter.drawPath(path)

        frame = self._frames[1]
        snapshot = self.store.snapshot()
        live = bool(snapshot.running)
        title = self.windowTitle().split(" [")[0]
        wanted = title if live or not frame else f"{title} [run {snapshot.simulator_status or 'stopped'}]"
        if wanted != self.windowTitle():
            self.setWindowTitle(wanted)

        # stop bars
        signals = frame.signals if frame is not None else {}
        bar_width = max(3.5, self.network.lane_width * scale * 0.45)
        for a, b, junction_id, index in self._stop_bars:
            state = signals.get(junction_id, "")
            char = state[index] if 0 <= index < len(state) else "r"
            colour = SIGNAL_FILL.get(char, T.RED)
            pa, pb = screen(*a), screen(*b)
            if char in "Gg":
                glow = QPen(T.qcolor(colour, 70), bar_width * 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
                painter.setPen(glow)
                painter.drawLine(pa, pb)
            painter.setPen(QPen(T.qcolor(colour), bar_width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(pa, pb)

        self._paint_platoons(painter, snapshot, from_metres, now)
        if frame is not None:
            # A stopped run stands still: no pulsing, no interpolation.
            clock = now if live else 0.0
            self._paint_vehicles(painter, from_metres, scale, clock)
            self._paint_incidents(painter, frame, from_metres, clock)
        self._paint_junctions(painter, screen, scale)
        self._paint_probes(painter, snapshot, screen)
        self._paint_hud(painter, snapshot, frame, width)
        if frame is not None and not snapshot.running and snapshot.simulator_status in ("stopped", "ended"):
            text = f"Run {snapshot.simulator_status} · final positions at t = {frame.sim_time:,.0f} s · all signals red"
            painter.setFont(T.font(9, 700))
            w = painter.fontMetrics().horizontalAdvance(text) + 28
            rect = QRectF((width - w) / 2.0, height - 128, w, 32)
            painter.setPen(QPen(T.qcolor(T.AMBER, 200), 1))
            painter.setBrush(T.qcolor(T.SURFACE, 235))
            painter.drawRoundedRect(rect, 16, 16)
            painter.setPen(T.qcolor(T.AMBER))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        self._paint_legend(painter, height, scale)
        painter.setFont(T.font(7.5, 500))
        painter.setPen(T.qcolor(T.TEXT_DIM if self.dark else "#3b4252"))
        painter.drawText(QRectF(width - 380, height - 22, 366, 16), Qt.AlignmentFlag.AlignRight,
                         f"Map data {ATTRIBUTION} (ODbL)" + (" · tiles offline" if self.tiles.offline else ""))

    def _tile_pixmap(self, z: int, x: int, y: int) -> QPixmap | None:
        key = (z, x, y, self.dark)
        pixmap = self._pixmaps.get(key)
        if pixmap is not None:
            return pixmap
        path = self.tiles.cached(z, x, y)
        if path is None:
            return None
        image = QImage(str(path))
        if image.isNull():
            return None
        pixmap = _darken(image) if self.dark else QPixmap.fromImage(image)
        if len(self._pixmaps) > 600:
            self._pixmaps.clear()
        self._pixmaps[key] = pixmap
        return pixmap

    def _paint_tiles(self, painter: QPainter, ox: float, oy: float, width: int, height: int) -> None:
        z = int(max(0, min(19, math.floor(self.zoom + 0.35))))
        factor = 2 ** (self.zoom - z)
        size = TILE * factor
        tx0, ty0 = int(math.floor(ox / size)), int(math.floor(oy / size))
        tx1, ty1 = int(math.floor((ox + width) / size)), int(math.floor((oy + height) / size))
        if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) > 120:
            return
        for tx in range(tx0, tx1 + 1):
            for ty in range(ty0, ty1 + 1):
                target = QRectF(tx * size - ox, ty * size - oy, size + 0.6, size + 0.6)
                pixmap = self._tile_pixmap(z, tx, ty)
                if pixmap is not None:
                    painter.drawPixmap(target, pixmap, QRectF(pixmap.rect()))
                    continue
                self.tiles.request(z, tx, ty)
                parent = self._tile_pixmap(z - 1, tx // 2, ty // 2) if z > 0 else None
                if parent is not None:  # a blurry stand-in until the tile arrives
                    half = TILE / 2.0
                    source = QRectF((tx % 2) * half, (ty % 2) * half, half, half)
                    painter.drawPixmap(target, parent, source)
        if self.dark:
            painter.fillRect(0, 0, width, height, QColor(8, 12, 22, 40))

    def _paint_vehicles(self, painter: QPainter, from_metres, scale: float, now: float) -> None:
        previous, current = self._frames
        alpha = 1.0 if now == 0.0 else min(1.0, (now - self._frame_arrived) / self._frame_interval)
        before = {}
        if previous is not None and current.sim_time - previous.sim_time <= 2.0:
            before = {item[0]: item for item in previous.vehicles}
        exaggerate = max(1.3, 13.0 / max(0.5, 4.2 * scale))  # a car is at least ~13 px long
        pulse = (math.sin(now * 6.0) + 1) / 2
        outline = QPen(QColor(0, 0, 0, 150), 0.8)
        for vehicle_id, x, y, heading, type_id, _speed, length, emergency in current.vehicles:
            old = before.get(vehicle_id)
            if old is not None and math.hypot(old[1] - x, old[2] - y) < 40:
                x = old[1] + (x - old[1]) * alpha
                y = old[2] + (y - old[2]) * alpha
                turn = math.atan2(math.sin(heading - old[3]), math.cos(heading - old[3]))
                heading = old[3] + turn * alpha
            centre = from_metres(x, y)
            half_l = length * scale * exaggerate / 2.0
            half_w = WIDTH_M.get(type_id, 1.8) * scale * exaggerate / 2.0
            colour = T.VEHICLE.get(type_id, T.VEHICLE["car"])
            if emergency:
                halo = T.RED if pulse > 0.5 else T.ACCENT
                gradient_r = half_l * 3.2
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(T.qcolor(halo, int(60 + 80 * pulse)))
                painter.drawEllipse(centre, gradient_r, gradient_r)
            painter.save()
            painter.translate(centre)
            painter.rotate(-math.degrees(heading))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, 70))  # soft shadow
            painter.drawRoundedRect(QRectF(-half_l + 0.8, -half_w + 1.2, 2 * half_l, 2 * half_w), half_w * 0.6, half_w * 0.6)
            # Vehicles the camera put on the road get a cyan outline.
            painter.setPen(QPen(QColor(34, 211, 238), 2.0) if vehicle_id.startswith("cam_") else outline)
            painter.setBrush(T.qcolor(colour))
            painter.drawRoundedRect(QRectF(-half_l, -half_w, 2 * half_l, 2 * half_w), half_w * 0.6, half_w * 0.6)
            if half_l > 4:  # windscreen hint
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(15, 23, 42, 120))
                painter.drawRoundedRect(QRectF(half_l * 0.25, -half_w * 0.7, half_l * 0.35, half_w * 1.4), 1.5, 1.5)
            painter.restore()

    def _paint_incidents(self, painter: QPainter, frame: Any, from_metres, now: float) -> None:
        pulse = (math.sin(now * 4.0) + 1) / 2
        for lane_id, position in frame.blocked.items():
            lane = self.network.lanes.get(lane_id)
            if lane is None:
                continue
            x, y, _ = lane.shape.at(position)
            centre = from_metres(x, y)
            radius = 14 + 10 * pulse
            painter.setPen(QPen(T.qcolor(T.RED, int(200 - 150 * pulse)), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(centre, radius, radius)
            painter.setPen(QPen(QColor("white"), 1.5))
            painter.setBrush(T.qcolor(T.RED))
            painter.drawEllipse(centre, 9, 9)
            painter.setFont(T.font(9, 900))
            painter.drawText(QRectF(centre.x() - 9, centre.y() - 9, 18, 18), Qt.AlignmentFlag.AlignCenter, "!")

    def _paint_platoons(self, painter: QPainter, snapshot: Any, from_metres, now: float) -> None:
        platoons = (getattr(snapshot, "corridor", None) or {}).get("platoons") or []
        for item in platoons:
            edges = [e for e in self.network.edges.values()
                     if e.from_node == item.get("from") and e.to_node == item.get("to")]
            if not edges:
                continue
            lane = edges[0].lanes[-1]
            vehicles = int(item.get("vehicles", 0) or 0)
            spacing = 22.0
            offset = (now * 14.0) % spacing
            painter.setPen(QPen(T.qcolor(T.VIOLET, 230), 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            s = offset
            while s < lane.length - 4:
                x, y, heading = lane.shape.at(s)
                tip = from_metres(x, y)
                back = from_metres(x - math.cos(heading) * 4.0, y - math.sin(heading) * 4.0)
                dx, dy = tip.x() - back.x(), tip.y() - back.y()
                painter.drawLine(QPointF(back.x() - dy * 0.8, back.y() + dx * 0.8), tip)
                painter.drawLine(QPointF(back.x() + dy * 0.8, back.y() - dx * 0.8), tip)
                s += spacing
            x, y, _ = lane.shape.at(lane.length / 2)
            mid = from_metres(x, y)
            self._pill(painter, QPointF(mid.x() + 14, mid.y()), f"{vehicles} → {item.get('to')}", T.VIOLET)

    def _paint_junctions(self, painter: QPainter, screen, scale: float) -> None:
        cycle = ((self.store.snapshot().corridor or {}).get("cycle")) or {}
        for junction in self.network.junctions.values():
            centre = screen(*self.projection.to_latlon(*junction.centre))
            radius = junction.radius * scale
            mode = (cycle.get(junction.junction_id) or {}).get("mode")
            colour = T.AMBER if mode == "PRIORITY" else T.ACCENT
            painter.setPen(QPen(T.qcolor(colour, 220), 2, Qt.PenStyle.DashLine))
            painter.setBrush(T.qcolor(colour, 25))
            painter.drawEllipse(centre, radius, radius)
            if self.labels == "none":
                continue
            text = (f"{junction.junction_id}  {junction.display_name}" if self.labels == "full"
                    else junction.junction_id)
            self._pill(painter, QPointF(centre.x() + radius + 8, centre.y() - radius - 6), text, colour, strong=True)

    def _pill(self, painter: QPainter, at: QPointF, text: str, colour: str, strong: bool = False) -> None:
        painter.setFont(T.font(8.5 if strong else 8, 700))
        metrics = painter.fontMetrics()
        width = metrics.horizontalAdvance(text) + 16
        rect = QRectF(at.x(), at.y() - 11, width, 22)
        painter.setPen(QPen(T.qcolor(colour, 200), 1))
        painter.setBrush(T.qcolor(T.SURFACE, 225))
        painter.drawRoundedRect(rect, 11, 11)
        painter.setPen(T.qcolor(T.TEXT))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    def _paint_probes(self, painter: QPainter, snapshot: Any, screen) -> None:
        live = snapshot.live_traffic or {}
        probes = live.get("probes") or []
        if probes and not self._live_title:
            self._live_title = True
            self.setWindowTitle("AEMTIS map — Nagpur corridor (live traffic at the edges, simulated inside)")
        colours = {"free": T.GREEN, "moderate": T.AMBER, "congested": "#f97316",
                   "severe": T.RED, "closed": T.RED, "unknown": "#9aa3ad"}
        for probe in probes:
            if "latitude" not in probe:
                continue
            at = screen(float(probe["latitude"]), float(probe["longitude"]))
            colour = colours.get(probe.get("level", "unknown"), "#9aa3ad")
            source = str(probe.get("source", ""))
            measured = source.startswith(("live", "fused"))
            if measured:
                painter.setPen(QPen(T.qcolor(T.RED if probe.get("congestion") == "anomaly" else "#0b0f17"), 2))
                painter.setBrush(T.qcolor(colour))
            else:
                painter.setPen(QPen(T.qcolor(colour), 2.5, Qt.PenStyle.DashLine))
                painter.setBrush(QColor(255, 255, 255, 200))
            painter.drawEllipse(at, 7, 7)
            if self.labels == "none":
                continue
            label = probe.get("probe_id", "")
            dy = 0
            if probe.get("kind") == "link":
                label = f"{str(probe.get('edge_id', '')).split('_')[0]}→{probe.get('junction_id', '')}"
                dy = 12 if 90 <= float(probe.get("bearing_deg", 0)) < 270 else -12
            if self.labels == "full":
                if probe.get("kind") == "entry" and probe.get("rate_veh_h") is not None:
                    label += f" {float(probe['rate_veh_h']):.0f}/h"
                if probe.get("ratio") is not None:
                    label += f" {float(probe['ratio']):.0%}"
                if not measured:
                    label += f" ({source or 'prior'})"
            self._pill(painter, QPointF(at.x() + 12, at.y() + dy), label, colour)

    def _card(self, painter: QPainter, rect: QRectF) -> None:
        painter.setPen(QPen(T.qcolor(T.BORDER, 220), 1))
        painter.setBrush(T.qcolor(T.SURFACE, 232))
        painter.drawRoundedRect(rect, 14, 14)

    def _paint_hud(self, painter: QPainter, snapshot: Any, frame: Any, width: int) -> None:
        metrics = snapshot.metrics or {}
        vehicles = len(frame.vehicles) if frame is not None else 0
        status = "running" if snapshot.running else (snapshot.simulator_status or "idle")
        weather = (snapshot.weather or {}).get("headline", "")
        anomalies = "; ".join(item.get("description", "") for item in snapshot.anomalies or ())
        clock = metrics.get("clock")
        rect = QRectF(14, 14, self._card_width(width), 92 if anomalies else 74)
        self._card(painter, rect)
        dot = {"running": T.GREEN}.get(status, T.AMBER)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(T.qcolor(dot))
        painter.drawEllipse(QPointF(rect.left() + 18, rect.top() + 22), 4.5, 4.5)
        painter.setPen(T.qcolor(T.TEXT))
        painter.setFont(T.mono(12, 700))
        painter.drawText(QPointF(rect.left() + 32, rect.top() + 27),
                         f"t {snapshot.sim_time:,.0f} s" + (f"  ·  {clock} IST" if clock else ""))
        painter.setFont(T.font(9, 600))
        painter.setPen(T.qcolor(T.TEXT_DIM))
        painter.drawText(QPointF(rect.left() + 16, rect.top() + 48),
                         f"{vehicles} vehicles · {metrics.get('queued_total', 0)} queued · "
                         f"{metrics.get('scenario', '—')} · {snapshot.mode} · {status}")
        painter.setFont(T.font(8.5, 500))
        painter.setPen(T.qcolor(T.TEXT_FAINT))
        painter.drawText(QPointF(rect.left() + 16, rect.top() + 66), f"☁ {weather}" if weather else "")
        if anomalies:
            painter.setPen(T.qcolor(T.AMBER))
            painter.drawText(QRectF(rect.left() + 16, rect.top() + 72, rect.width() - 24, 16),
                             Qt.AlignmentFlag.AlignLeft, f"⚠ {anomalies}")

    def _paint_legend(self, painter: QPainter, height: int, scale: float) -> None:
        painter.setFont(T.font(8, 600))
        note = "stop bar = signal · chevrons = platoon · ! = incident"
        names_w = sum(18 + painter.fontMetrics().horizontalAdvance(name) + 12 for name, _ in LEGEND)
        note_w = painter.fontMetrics().horizontalAdvance(note)
        rect = QRectF(14, height - 84, max(names_w + 20, note_w + 200), 56)
        self._card(painter, rect)
        x = rect.left() + 14
        for name, colour in LEGEND:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(T.qcolor(colour))
            painter.drawRoundedRect(QRectF(x, rect.top() + 12, 14, 8), 3, 3)
            painter.setPen(T.qcolor(T.TEXT_DIM))
            painter.drawText(QPointF(x + 18, rect.top() + 20), name)
            x += 18 + painter.fontMetrics().horizontalAdvance(name) + 12
        # scale bar
        metres = next(m for m in (10, 20, 50, 100, 200, 500, 1000) if m * scale >= 60)
        length = metres * scale
        y = rect.top() + 40
        painter.setPen(QPen(T.qcolor(T.TEXT), 2))
        painter.drawLine(QPointF(rect.left() + 14, y), QPointF(rect.left() + 14 + length, y))
        painter.drawLine(QPointF(rect.left() + 14, y - 4), QPointF(rect.left() + 14, y + 4))
        painter.drawLine(QPointF(rect.left() + 14 + length, y - 4), QPointF(rect.left() + 14 + length, y + 4))
        painter.setPen(T.qcolor(T.TEXT_DIM))
        painter.drawText(QPointF(rect.left() + 22 + length, y + 4), f"{metres} m")
        painter.setPen(T.qcolor(T.TEXT_FAINT))
        painter.drawText(QRectF(rect.right() - note_w - 14, y - 8, note_w, 16),
                         Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, note)

    # -- closing ---------------------------------------------------------------

    def closeEvent(self, event) -> None:  # noqa: N802
        self._closed = True
        self._timer.stop()
        self.tiles.stop()
        event.accept()

    @property
    def closed(self) -> bool:
        return self._closed


def run_with_map(settings: Settings, store: StateStore, application, scenario) -> int:
    """Headless run with only the map window.  Closing it stops the run."""
    try:
        from gui.dashboard import ensure_app

        app = ensure_app()
    except Exception as error:  # noqa: BLE001 - no display, or no PySide6
        LOGGER.error("No display for the map window: %s", error)
        return 2

    view = MapWindow(settings, store, lambda: application)
    screen = app.primaryScreen().availableGeometry()
    view.resize(int(screen.width() * 0.7), int(screen.height() * 0.88))
    view.show()
    application.start(scenario, block=False)

    def watch() -> None:
        if view.closed:
            return
        if not application.is_running() and not store.snapshot().running:
            view.setWindowTitle(view.windowTitle().split(" [")[0] + " [run finished]")
            return
        QTimer.singleShot(500, watch)

    QTimer.singleShot(500, watch)
    try:
        app.exec()
    except KeyboardInterrupt:
        application.stop("interrupted")
    application.stop("map window closed")
    return 0
