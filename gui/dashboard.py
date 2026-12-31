"""The AEMTIS dashboard (Qt).

Layout
------
::

    +---------+---------------------------------------------------------+
    | sidebar | header: mark, title, status pill, clock                 |
    |  run    | metric tiles (time, mode, queues, nodes, weather, ...)  |
    | control | weather / live-traffic strips                           |
    |  s      | corridor schematic           | queue trend              |
    |         | J5 card | J6 card | J7 card                             |
    |         | event log                    | why (latest decision)    |
    +---------+---------------------------------------------------------+

It is a *read-only* view over :class:`StateStore` plus a few operator
actions (start and stop a run, change the control mode, choose a scenario,
reassign the camera, inject an anomaly).  Each action is a request: the
application decides whether it is possible and the event log shows what
happened.  It never touches the simulator, the serial ports or the agents.

Qt draws at the screen's real resolution, so the window is sharp on
high-DPI displays (Windows scaling 150-200 %).
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from controller.settings import DEFAULT_MODE, Settings
from controller.state_store import StateStore
from gui import theme as T
from gui import widgets as W

LOGGER = logging.getLogger(__name__)

MODE_LABELS = {
    "fixed": "Fixed time",
    "adaptive": "Adaptive (local)",
    "coordinated": "Coordinated",
    "predictive": "Predictive (neighbours)",
}
LABEL_TO_MODE = {label: mode for mode, label in MODE_LABELS.items()}

#: Wall-clock seconds per simulated second.
SPEEDS = {
    "Real time (1x)": 1.0,
    "2x": 0.5,
    "5x": 0.2,
    "10x": 0.1,
    "30x": 1.0 / 30.0,
    "Max": 0.0,
}

NODE_MODES = {
    "Auto (board if found)": "auto",
    "Hardware only": "hardware",
    "Software twins": "simulated",
    "Off": "off",
}

WEATHER_CHOICES = {
    "Live (Open-Meteo)": "live",
    "Clear": "clear",
    "Haze": "haze",
    "Rain": "rain",
    "Heavy rain": "heavy_rain",
    "Fog": "fog",
    "Storm": "storm",
    "Off": "off",
}

ANOMALY_KINDS = {
    "Accident (approach closed)": "accident",
    "Breakdown (one lane)": "breakdown",
    "Roadwork (one lane)": "roadwork",
    "Emergency vehicle": "emergency_vehicle",
    "Demand surge": "demand_surge",
}


def ensure_app() -> QApplication:
    """The one QApplication, set up for sharp high-DPI rendering."""
    app = QApplication.instance()
    if app is None:
        from PySide6.QtGui import QGuiApplication

        # Exact fractional scaling (150 %, 175 %) instead of rounding: no blur.
        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
        app = QApplication([])
        app.setApplicationName("AEMTIS")
    app.setStyleSheet(T.style_sheet())
    app.setFont(T.font(9.5))
    return app


class Dashboard(QMainWindow):
    """The main window."""

    def __init__(self, settings: Settings, store: StateStore, *, application_factory=None):
        super().__init__()
        self.settings = settings
        self.store = store
        self._application_factory = application_factory
        self.application = None
        self._last_application = None
        self._map = None
        self._commands: "queue.Queue[str]" = queue.Queue()
        self._refresh_ms = int(settings.gui.get("refresh_ms", 400))

        self.setWindowTitle(str(settings.gui.get("window_title", "AEMTIS — Adaptive Explainable Multi-Agent Traffic Intelligence")))
        root = QWidget()
        root.setObjectName("Root")
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(14, 14, 14, 14)
        outer.setSpacing(14)
        outer.addWidget(self._build_sidebar())

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; }")
        main = QWidget()
        main.setObjectName("Root")
        scroll.setWidget(main)
        outer.addWidget(scroll, 1)
        self._build_main(main)
        self._content = main

        self._populate_scenarios()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(self._refresh_ms)

    # -- construction -----------------------------------------------------

    def _combo(self, values: list[str], current: str | None = None) -> QComboBox:
        box = QComboBox()
        box.addItems(values)
        if current is not None and current in values:
            box.setCurrentText(current)
        box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        return box

    def _build_sidebar(self) -> QWidget:
        side = W.Card(margins=(18, 18, 18, 18))
        side.setFixedWidth(240)
        layout = side.body
        layout.setSpacing(10)

        brand = QHBoxLayout()
        brand.addWidget(W.LogoMark())
        names = QVBoxLayout()
        names.setSpacing(0)
        title = QLabel("AEMTIS")
        title.setObjectName("Title")
        subtitle = QLabel("Traffic intelligence · Nagpur")
        subtitle.setObjectName("Subtitle")
        names.addWidget(title)
        names.addWidget(subtitle)
        brand.addLayout(names, 1)
        layout.addLayout(brand)
        layout.addSpacing(6)

        run = QHBoxLayout()
        self.start_button = QPushButton("▶  Start")
        self.start_button.setObjectName("Primary")
        self.start_button.clicked.connect(self._on_start)
        self.stop_button = QPushButton("■  Stop")
        self.stop_button.setObjectName("Danger")
        self.stop_button.clicked.connect(self._on_stop)
        self.stop_button.setEnabled(False)
        run.addWidget(self.start_button, 1)
        run.addWidget(self.stop_button, 1)
        layout.addLayout(run)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        form.setVerticalSpacing(4)
        form.setHorizontalSpacing(0)

        def label(text: str) -> QLabel:
            lab = QLabel(text.upper())
            lab.setObjectName("Section")
            return lab

        self.scenario_box = self._combo([])
        self.scenario_box.view().setMinimumWidth(360)  # the list shows full names
        self.scenario_box.currentIndexChanged.connect(self._on_scenario_changed)
        form.addRow(label("Scenario"), self.scenario_box)

        mode_now = MODE_LABELS.get(str(self.settings.control.get("mode", DEFAULT_MODE)), MODE_LABELS[DEFAULT_MODE])
        self.mode_box = self._combo(list(MODE_LABELS.values()), mode_now)
        self.mode_box.currentIndexChanged.connect(self._on_mode_changed)
        form.addRow(label("Control mode"), self.mode_box)

        self.speed_box = self._combo(list(SPEEDS), "5x")
        self.speed_box.currentIndexChanged.connect(self._on_speed_changed)
        form.addRow(label("Speed"), self.speed_box)

        configured = str(self.settings.weather.get("mode", "live"))
        weather_now = next((k for k, v in WEATHER_CHOICES.items() if v == configured), "Live (Open-Meteo)")
        self.weather_box = self._combo(list(WEATHER_CHOICES), weather_now)
        form.addRow(label("Weather"), self.weather_box)

        self.traffic_box = self._combo(["Scenario demand", "Live data"], "Scenario demand")
        form.addRow(label("Traffic"), self.traffic_box)

        mode = self.settings.serial.effective_mode
        nodes_now = next((k for k, v in NODE_MODES.items() if v == mode), "Auto (board if found)")
        self.nodes_box = self._combo(list(NODE_MODES), nodes_now)
        form.addRow(label("Signal nodes"), self.nodes_box)

        self.camera_box = self._combo(["—"] + list(self.settings.junctions.ids))
        self.camera_box.currentIndexChanged.connect(self._on_camera_changed)
        form.addRow(label("Camera on junction"), self.camera_box)
        layout.addLayout(form)

        self.camera_stream = QCheckBox("Use camera stream")
        self.camera_stream.setChecked(bool(self.settings.vision.get("enabled", False)))
        self.anomalies = QCheckBox("Random anomalies")
        self.anomalies.setChecked(bool(self.settings.anomalies.get("enabled", False)))
        self.anomalies.toggled.connect(self._on_anomalies_toggled)
        layout.addWidget(self.camera_stream)
        layout.addWidget(self.anomalies)

        layout.addSpacing(4)
        actions = QGridLayout()
        actions.setSpacing(8)
        inject = QPushButton("⚠  Inject")
        inject.setObjectName("Warn")
        inject.clicked.connect(self._on_incident)
        clear = QPushButton("✕  Clear")
        clear.clicked.connect(self._on_clear_incidents)
        weather = QPushButton("↻  Weather")
        weather.clicked.connect(self._on_refresh_weather)
        map_button = QPushButton("🗺  Map")
        map_button.clicked.connect(self._open_map)
        inject.setToolTip("Inject a simulated anomaly")
        clear.setToolTip("Clear every incident")
        weather.setToolTip("Fetch the weather now")
        map_button.setToolTip("Open or raise the map window")
        self.camera_view_button = QPushButton("📷  Camera view")
        self.camera_view_button.clicked.connect(self._open_camera_view)
        self.camera_view_button.setToolTip(
            "Open the live camera stream and detections in the browser "
            "(available while a run uses the camera stream)"
        )
        for index, button in enumerate((inject, clear, weather, map_button)):
            actions.addWidget(button, index // 2, index % 2)
        actions.addWidget(self.camera_view_button, 2, 0, 1, 2)
        layout.addLayout(actions)

        layout.addStretch(1)
        self.status_note = QLabel("ready")
        self.status_note.setObjectName("Faint")
        self.status_note.setWordWrap(True)
        layout.addWidget(self.status_note)
        return side

    def _build_main(self, main: QWidget) -> None:
        layout = QVBoxLayout(main)
        layout.setContentsMargins(0, 0, 4, 0)
        layout.setSpacing(12)

        # header
        header = QHBoxLayout()
        heading = QVBoxLayout()
        heading.setSpacing(0)
        title = QLabel("Corridor control")
        title.setFont(T.font(17, 700, "display"))
        names = " · ".join(f"{j.id} {j.display_name}" for j in self.settings.junctions)
        sub = QLabel(f"Wardha Road, Nagpur — {names}")
        sub.setObjectName("Subtitle")
        sub.setToolTip(sub.text())
        sub.setMinimumWidth(0)
        sub.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        heading.addWidget(title)
        heading.addWidget(sub)
        header.addLayout(heading, 1)
        self.pill = W.StatusPill()
        self.pill.set_state("idle")
        header.addWidget(self.pill)
        self.clock = QLabel("--:--:--")
        self.clock.setFont(T.mono(15, 600))
        self.clock.setStyleSheet(f"color: {T.TEXT_DIM}; padding-left: 12px;")
        header.addWidget(self.clock)
        layout.addLayout(header)

        # headline tiles, then slim status chips
        tiles = QGridLayout()
        tiles.setSpacing(10)
        self.tiles: dict[str, Any] = {}
        for index, (key, caption) in enumerate((
            ("sim_time", "Sim time"), ("mode", "Mode"), ("scenario", "Scenario"),
            ("queue", "Queued"), ("network", "Vehicles"), ("nodes", "Nodes"),
        )):
            tile = W.MetricTile(caption)
            tile.setMinimumWidth(96)
            self.tiles[key] = tile
            tiles.addWidget(tile, 0, index)
        layout.addLayout(tiles)
        chips = QGridLayout()
        chips.setHorizontalSpacing(8)
        chips.setVerticalSpacing(8)
        for index, (key, caption) in enumerate((
            ("weather", "Weather"), ("traffic", "Traffic"), ("anomalies", "Anomalies"),
            ("corridor", "Spillback · drift"), ("camera", "Camera"), ("sim", "Simulator"),
        )):
            chip = W.StatusChip(caption)
            self.tiles[key] = chip
            chips.addWidget(chip, index // 3, index % 3)
        layout.addLayout(chips)

        self.weather_strip = QLabel("Weather: starts with the run")
        self.weather_strip.setObjectName("Strip")
        self.weather_strip.setWordWrap(True)
        self.traffic_strip = QLabel("")
        self.traffic_strip.setObjectName("Strip")
        self.traffic_strip.setWordWrap(True)
        self.traffic_strip.setVisible(False)
        layout.addWidget(self.weather_strip)
        layout.addWidget(self.traffic_strip)

        # corridor + trend
        row = QHBoxLayout()
        row.setSpacing(12)
        corridor = W.Card("Corridor now")
        self.corridor = W.CorridorView([(j.id, j.display_name) for j in self.settings.junctions])
        corridor.body.addWidget(self.corridor, 1)
        trend = W.Card("Queued vehicles · last 10 min")
        self.trend = W.TrendChart(list(self.settings.junctions.ids))
        trend.body.addWidget(self.trend, 1)
        row.addWidget(corridor, 3)
        row.addWidget(trend, 2)
        layout.addLayout(row)

        # junction cards
        cards = QHBoxLayout()
        cards.setSpacing(12)
        self.cards: dict[str, W.JunctionCard] = {}
        for junction in self.settings.junctions:
            card = W.JunctionCard(junction.id, junction.display_name)
            self.cards[junction.id] = card
            cards.addWidget(card, 1)
        layout.addLayout(cards)

        # log + why
        split = QSplitter(Qt.Orientation.Horizontal)
        log_card = W.Card("Event log")
        self.events = W.EventLog()
        log_card.body.addWidget(self.events, 1)
        why_card = W.Card("Why — latest decision")
        self.why = W.WhyPanel()
        why_card.body.addWidget(self.why, 1)
        split.addWidget(log_card)
        split.addWidget(why_card)
        split.setSizes([620, 480])
        split.setMinimumHeight(240)
        layout.addWidget(split, 1)

    def _populate_scenarios(self) -> None:
        self.scenario_box.blockSignals(True)
        self.scenario_box.clear()
        for scenario in self.settings.scenarios.values():
            self.scenario_box.addItem(f"{scenario.id} — {scenario.name}", scenario.id)
        self.scenario_box.blockSignals(False)
        self._on_scenario_changed()
        assigned = str(self.settings.vision.get("active_camera_junction", "")) or "—"
        self.camera_box.blockSignals(True)
        self.camera_box.setCurrentText(assigned)
        self.camera_box.blockSignals(False)

    # -- actions ----------------------------------------------------------

    def _selected_scenario_id(self) -> str:
        return self.scenario_box.currentData() or "S1"

    def _on_scenario_changed(self, *_args) -> None:
        """A live scenario defaults to real time, its own weather and
        anomalies on; a scripted one to 5x with anomalies as configured."""
        scenario = self.settings.scenarios.get(self._selected_scenario_id())
        if scenario is None:
            return
        self.speed_box.setCurrentText("Real time (1x)" if scenario.realtime else "5x")
        enabled = bool(self.settings.anomalies.get("enabled", False))
        if scenario.anomalies is not None and "enabled" in scenario.anomalies:
            enabled = bool(scenario.anomalies["enabled"])
        self.anomalies.blockSignals(True)
        self.anomalies.setChecked(enabled)
        self.anomalies.blockSignals(False)
        self.traffic_box.setCurrentText("Live data" if scenario.traffic == "live" else "Scenario demand")
        if scenario.weather:
            label = next((k for k, v in WEATHER_CHOICES.items() if v == scenario.weather), None)
            if label:
                self.weather_box.setCurrentText(label)
        self.status_note.setText(scenario.description.strip() if getattr(scenario, "description", "") else "")

    def _on_speed_changed(self, *_args) -> None:
        if self.application is not None:
            self.application.set_pacing(SPEEDS.get(self.speed_box.currentText(), 0.2))

    def _on_anomalies_toggled(self, checked: bool) -> None:
        if self.application is not None:
            self.application.set_anomalies_enabled(bool(checked))

    def _on_refresh_weather(self) -> None:
        if self.application is not None:
            self.application.refresh_weather()

    def _set_running_controls(self, running: bool) -> None:
        self.start_button.setEnabled(not running)
        self.stop_button.setEnabled(running)
        for box in (self.scenario_box, self.nodes_box, self.weather_box, self.traffic_box):
            box.setEnabled(not running)
        self.camera_stream.setEnabled(not running)

    def _on_start(self) -> None:
        if self.application is not None:
            return
        scenario_id = self._selected_scenario_id()
        scenario = self.settings.scenarios.get(scenario_id)
        if scenario is None:
            QMessageBox.critical(self, "Scenario", f"No scenario {scenario_id!r}")
            return
        mode = LABEL_TO_MODE.get(self.mode_box.currentText(), DEFAULT_MODE)
        try:
            if self._application_factory is None:
                from controller.application import Application, RunOptions

                options = RunOptions(
                    scenario_id=scenario_id,
                    mode=mode,
                    use_hardware=True,
                    serial_mode=NODE_MODES.get(self.nodes_box.currentText(), "auto"),
                    use_camera=self.camera_stream.isChecked(),
                    pacing_s=SPEEDS.get(self.speed_box.currentText(), 0.2),
                    weather=WEATHER_CHOICES.get(self.weather_box.currentText(), "live"),
                    traffic="live" if self.traffic_box.currentText() == "Live data" else "scenario",
                    anomalies=self.anomalies.isChecked(),
                )
                self.application = Application(self.settings, self.store, options=options)
            else:
                self.application = self._application_factory(self.settings, self.store, scenario_id, mode)
        except Exception as error:  # noqa: BLE001 - report, do not crash
            LOGGER.exception("Could not create the application")
            QMessageBox.critical(self, "AEMTIS", f"Could not start: {error}")
            return

        self.pill.set_state("starting")
        self._set_running_controls(True)
        self.trend.reset()
        self._last_application = self.application
        if self.settings.gui.get("show_map", True):
            self._open_map()

        application = self.application

        def start() -> None:
            # Opening ports, the camera and the network can block for a
            # moment, so it happens off the UI thread.
            try:
                application.start(scenario, block=False)
                self._commands.put("started")
            except Exception as error:  # noqa: BLE001
                LOGGER.exception("The application failed to start")
                self._commands.put(f"error:{error}")

        threading.Thread(target=start, name="aemtis-start", daemon=True).start()

    def _open_camera_view(self) -> None:
        app = self.application or getattr(self, "_last_application", None)
        url = getattr(app, "camera_view_url", None) if app is not None else None
        if url:
            QDesktopServices.openUrl(QUrl(url))
            self.status_note.setText(f"camera view: {url}")
        else:
            self.status_note.setText(
                "camera view opens during a run with “Use camera stream” ticked"
            )

    def _open_map(self) -> None:
        if self._map is not None and not self._map.closed:
            self._map.showNormal()
            self._map.raise_()
            self._map.activateWindow()
            return
        try:
            from gui.map_view import MapWindow

            self._map = MapWindow(
                self.settings, self.store, lambda: self.application or self._last_application
            )
            self._place_windows()
            self._map.show()
        except Exception as error:  # noqa: BLE001 - the map is optional
            LOGGER.exception("The map window could not open")
            QMessageBox.warning(self, "Map", f"The map window could not open: {error}")

    def _place_windows(self) -> None:
        """Dashboard on the left, map on the right: side by side, not on top."""
        screen = self.screen().availableGeometry() if self.screen() else None
        if screen is None or self._map is None:
            return
        frame = max(0, self.frameGeometry().height() - self.geometry().height())  # title bar
        # sidebar + what the scrolled content needs + margins and scrollbar
        needed = 240 + self._content.minimumSizeHint().width() + 14 * 3 + 18
        split = max(needed, int(screen.width() * 0.6))
        if screen.width() - split >= 480:
            self.setGeometry(screen.left(), screen.top() + frame, split, screen.height() - frame)
            self._map.setGeometry(screen.left() + split, screen.top() + frame,
                                  screen.width() - split, screen.height() - frame)
        else:  # too narrow for both: the map floats over the right-hand side
            self._map.resize(int(screen.width() * 0.55), int(screen.height() * 0.85))
            self._map.move(screen.right() - self._map.width(), screen.top() + frame)

    def _on_stop(self) -> None:
        if self.application is None:
            return
        self.pill.set_state("stopping")
        application = self.application

        def stop() -> None:
            try:
                application.stop()
            finally:
                self._commands.put("stopped")

        threading.Thread(target=stop, name="aemtis-stop", daemon=True).start()

    def _on_mode_changed(self, *_args) -> None:
        if self.application is not None:
            self.application.set_mode(LABEL_TO_MODE.get(self.mode_box.currentText(), DEFAULT_MODE))

    def _on_camera_changed(self, *_args) -> None:
        if self.application is not None:
            value = self.camera_box.currentText()
            self.application.assign_camera(None if value in {"", "—"} else value)

    def _on_incident(self) -> None:
        if self.application is None:
            QMessageBox.information(self, "Anomaly", "Start a run before injecting an anomaly.")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Inject a simulated anomaly")
        form = QFormLayout(dialog)
        form.setContentsMargins(20, 18, 20, 18)
        kind = self._combo(list(ANOMALY_KINDS))
        junction = self._combo(["random"] + list(self.settings.junctions.ids), self.settings.junctions.ids[0])
        approach = self._combo(["random", "NORTH", "EAST", "SOUTH", "WEST"], "WEST")
        form.addRow("What", kind)
        form.addRow("Junction", junction)
        form.addRow("Approach", approach)
        note = QLabel(
            "Simulated only. Accidents, breakdowns and roadworks block lanes until they clear;\n"
            "an emergency vehicle is driven through the corridor; a surge adds arrivals for a while."
        )
        note.setObjectName("Faint")
        form.addRow(note)
        buttons = QHBoxLayout()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(dialog.reject)
        go = QPushButton("Inject")
        go.setObjectName("Primary")
        go.clicked.connect(dialog.accept)
        buttons.addStretch(1)
        buttons.addWidget(cancel)
        buttons.addWidget(go)
        form.addRow(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted and self.application is not None:
            j, a = junction.currentText(), approach.currentText()
            self.application.inject_anomaly(
                ANOMALY_KINDS.get(kind.currentText(), "accident"),
                None if j == "random" else j,
                None if a == "random" else a,
            )

    def _on_clear_incidents(self) -> None:
        if self.application is not None:
            for junction_id in self.settings.junctions.ids:
                self.application.clear_incident(junction_id)

    # -- refresh ----------------------------------------------------------

    def _tick(self) -> None:
        self.clock.setText(time.strftime("%H:%M:%S"))
        self._drain()
        try:
            snapshot = self.store.snapshot()
        except Exception as error:  # noqa: BLE001 - a repaint must not crash
            LOGGER.debug("Could not read a snapshot: %s", error)
            return
        try:
            self._render(snapshot)
        except Exception as error:  # noqa: BLE001
            LOGGER.exception("Repaint failed: %s", error)

    def _drain(self) -> None:
        while True:
            try:
                message = self._commands.get_nowait()
            except queue.Empty:
                return
            if message == "started":
                self.pill.set_state("running")
            elif message == "stopped":
                self.pill.set_state("stopped")
                self._set_running_controls(False)
                self.application = None
            elif message.startswith("error:"):
                self.pill.set_state("failed")
                self._set_running_controls(False)
                self.application = None
                QMessageBox.critical(self, "AEMTIS", message[6:])

    def _render(self, snapshot: Any) -> None:
        metrics = snapshot.metrics or {}
        tile = self.tiles
        tile["sim_time"].set(f"{snapshot.sim_time:,.0f} s" + (f"  ·  {metrics['clock']}" if metrics.get("clock") else ""))
        tile["mode"].set(snapshot.mode.title(), T.VIOLET if snapshot.mode == "predictive" else None,
                         MODE_LABELS.get(snapshot.mode, snapshot.mode))
        tile["scenario"].set(str(metrics.get("scenario", "—")))
        queued = metrics.get("queued_total")
        tile["queue"].set(str(queued if queued is not None else "—"),
                          T.RED if (queued or 0) > 120 else (T.AMBER if (queued or 0) > 60 else None))
        in_network = metrics.get("vehicles_in_network")
        tile["network"].set(str(in_network) if in_network is not None else "—")

        online = int(metrics.get("nodes_online", 0) or 0)
        twins = int(metrics.get("nodes_simulated", 0) or 0)
        if metrics.get("node_mode") == "off":
            tile["nodes"].set("off", T.TEXT_FAINT)
        else:
            short = f"{online} board" + (f" + {twins} twin" if twins else "") if online else f"{twins} twin"
            tile["nodes"].set(short, T.GREEN if online else (T.ACCENT if twins else T.TEXT_FAINT),
                              f"{online} Arduino board(s), {twins} software twin(s)")

        weather = snapshot.weather or {}
        reading = weather.get("reading") or {}
        effect = weather.get("effect") or {}
        if reading:
            origin = reading.get("origin", "")
            tag = {"live": "live", "cache": "cached", "profile": "profile", "off": "off"}.get(origin, origin)
            severity = float(effect.get("severity", 0.0) or 0.0)
            tile["weather"].set(f"{reading.get('condition', '—')} ({tag})",
                                T.AMBER if severity >= 0.05 else (T.GREEN if origin == "live" else None))
            refresh = weather.get("next_refresh_s")
            when = f" · next update in {int(refresh) // 60}:{int(refresh) % 60:02d}" if refresh else ""
            error = f" · feed error: {weather['last_error']}" if weather.get("last_error") else ""
            observed = reading.get("observed_at", "")
            self.weather_strip.setText(
                f"<b style='color:{T.TEXT}'>☁ Weather</b>&nbsp; {reading.get('location', '')}"
                f"{' · observed ' + observed[11:16] + ' IST' if observed else ''}: "
                f"{weather.get('headline', '')} &nbsp;→&nbsp; {weather.get('summary', '')}{when}{error}"
            )

        live = snapshot.live_traffic or {}
        if metrics.get("traffic_mode") == "live" and live:
            total = int(live.get("total_probes", 0) or 0)
            count = int(live.get("live_probes", 0) or 0)
            tile["traffic"].set(f"live {count}/{total}", T.GREEN if count == total and total else (T.AMBER if count else T.RED))
            providers = ", ".join(
                f"{p['name']} {'✓' + str(p['answered']) if p['state'] == 'ok' else p['state'].replace('_', ' ')}"
                for p in live.get("providers", [])
            )
            age = ""
            if live.get("taken_at"):
                age = f" · snapshot {(time.time() - float(live['taken_at'])) / 60:.0f} min old"
            notes = " · ".join(live.get("notes") or [])
            self.traffic_strip.setText(
                f"<b style='color:{T.TEXT}'>⇄ Live traffic</b>&nbsp; [{providers}]{age}: {live.get('headline', '')}"
                + (f" · {notes}" if notes else "")
            )
            self.traffic_strip.setVisible(True)
        else:
            tile["traffic"].set("scenario" if metrics else "—", T.TEXT_DIM)
            self.traffic_strip.setVisible(False)

        active = snapshot.anomalies or ()
        tile["anomalies"].set(f"{len(active)} active · {int(metrics.get('anomalies_total', 0) or 0)}", T.AMBER if active else None)

        corridor = snapshot.corridor or {}
        spill = corridor.get("spillback") or {}
        drifting = [j for j, d in (corridor.get("concept_change") or {}).items() if d.get("raised")]
        tile["corridor"].set(f"{spill.get('events', 0)} · " + (f"change {', '.join(drifting)}" if drifting else "steady"),
                             T.AMBER if spill.get("active") or drifting else None)

        camera = snapshot.camera
        seen = camera.metrics or {}
        tail = ""
        if camera.available and seen:
            tail = f" · {seen.get('count', 0)} veh"
            if seen.get("queue_length_m") is not None:
                tail += f", queue {seen['queue_length_m']:.0f} m"
        tile["camera"].set(f"live → {camera.assigned_junction or '—'}{tail}" if camera.available else "off",
                           T.GREEN if camera.available else T.TEXT_FAINT)
        status = snapshot.simulator_status
        tile["sim"].set(status, T.GREEN if status == "running" else T.AMBER)
        if snapshot.running and self.pill._text not in ("running", "stopping"):
            self.pill.set_state("running")
        elif not snapshot.running and self.application is None and self.pill._text == "running":
            # The run finished on its own (its duration ran out).
            self.pill.set_state(status if status in ("stopped", "ended") else "stopped")
            self._set_running_controls(False)

        # corridor, trend
        self.corridor.set_snapshot(snapshot)
        queues = {
            jid: (state.observation.total_queue() if state.observation is not None else 0)
            for jid, state in snapshot.junctions.items()
        }
        if snapshot.running or any(queues.values()):
            self.trend.add(snapshot.sim_time, queues)

        # junction cards
        surges: dict[str, list[str]] = {}
        for anomaly in snapshot.anomalies or ():
            if anomaly.get("kind") == "demand_surge" and anomaly.get("junction_id"):
                surges.setdefault(anomaly["junction_id"], []).append(
                    f"↑ surge +{anomaly['detail'].get('extra_veh_h', 0)} veh/h on {anomaly.get('approach')}"
                )
        cycle = corridor.get("cycle") or {}
        drift = corridor.get("concept_change") or {}
        for junction_id, card in self.cards.items():
            state = snapshot.junctions.get(junction_id)
            if state is None:
                continue
            extra = list(surges.get(junction_id, ()))
            if (drift.get(junction_id) or {}).get("raised"):
                extra.append(f"◆ concept change: {drift[junction_id].get('reason', '')}")
            card.update_from(state, cycle.get(junction_id) or {}, tuple(extra))

        self.events.update_from(snapshot.events)
        latest = None
        for state in snapshot.junctions.values():
            decision = state.decision
            if decision is not None and (latest is None or decision.sim_time > latest.sim_time):
                latest = decision
        self.why.show_decision(latest)

    # -- shutdown ---------------------------------------------------------

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._timer.stop()
        if self._map is not None and not self._map.closed:
            self._map.close()
        if self.application is not None:
            try:
                self.application.stop("window closed")
            except Exception:  # noqa: BLE001
                pass
            self.application = None
        event.accept()


def launch(settings: Settings, store: StateStore) -> int:
    """Open the dashboard and run its event loop; returns an exit code."""
    try:
        app = ensure_app()
    except Exception as error:  # noqa: BLE001 - no display
        LOGGER.error("No display is available, so the dashboard cannot open (%s). "
                     "Use python main.py --headless for a run without windows.", error)
        return 2
    window = Dashboard(settings, store)
    screen = app.primaryScreen().availableGeometry()
    window.resize(int(screen.width() * 0.6) if screen.width() >= 1500 else int(screen.width() * 0.95),
                  int(screen.height() * 0.95))
    window.move(screen.left(), screen.top())
    window.show()
    return int(app.exec())
