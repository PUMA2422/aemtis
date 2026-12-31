"""AEMTIS controller package.

Importing this package must never fail because optional hardware or
machine-learning dependencies are missing.  Each submodule imports its own
optional dependency lazily and degrades to a silent no-op when it is not
installed.  In particular ``pyserial``, ``cv2`` and ``ultralytics`` are all
optional: the application runs headless and hardware-free without them.
"""

__all__ = [
    "Settings",
    "JunctionRegistry",
    "JunctionConfig",
    "Scenario",
]


def __getattr__(name: str):
    """Load heavier submodules on first use rather than at import time."""
    if name in {"Settings", "JunctionRegistry", "JunctionConfig", "Scenario"}:
        from . import settings as _settings

        return getattr(_settings, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
