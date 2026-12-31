"""AEMTIS user interface: the dashboard and the map window (Qt / PySide6).

Both windows are read-only views over :class:`~controller.state_store.StateStore`
plus a thin command path into :class:`~controller.application.Application`.
They never touch the simulator, the serial ports or the agents directly.

Qt renders at the screen's real resolution, so text and drawings stay
sharp on high-DPI displays.  ``gui.map_tiles`` (map maths and the tile
cache) has no GUI dependency; everything else needs PySide6.  Without it,
``main.py --headless`` still runs.
"""

__all__ = ["Dashboard", "launch"]


def __getattr__(name: str):
    if name in {"Dashboard", "launch"}:
        from . import dashboard

        return getattr(dashboard, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
