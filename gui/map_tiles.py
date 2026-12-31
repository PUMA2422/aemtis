"""Web Mercator maths and the OpenStreetMap tile cache (no GUI code).

Tiles are OpenStreetMap's standard tiles (``map.tile_url``), fetched on a
background thread with an identifying User-Agent and cached under
``data/map_tiles`` for ``map.tile_max_age_days``, as the OSM tile usage
policy asks.  Only tiles in view are requested.  With no network the cached
tiles are used; with none cached the roads are drawn on a plain background.
"""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

LOGGER = logging.getLogger(__name__)

TILE = 256
USER_AGENT = "AEMTIS-traffic-prototype/1.0 (educational tabletop demo; Python urllib)"
ATTRIBUTION = "\N{COPYRIGHT SIGN} OpenStreetMap contributors"


def latlon_to_pixel(latitude: float, longitude: float, zoom: float) -> tuple[float, float]:
    """Global pixel coordinates of a point at a (possibly fractional) zoom."""
    size = TILE * (2 ** zoom)
    x = (longitude + 180.0) / 360.0 * size
    lat = math.radians(max(-85.05, min(85.05, latitude)))
    y = (1.0 - math.log(math.tan(lat) + 1.0 / math.cos(lat)) / math.pi) / 2.0 * size
    return x, y


def pixel_to_latlon(x: float, y: float, zoom: float) -> tuple[float, float]:
    size = TILE * (2 ** zoom)
    lon = x / size * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / size))))
    return lat, lon


def metres_per_pixel(latitude: float, zoom: float) -> float:
    return 156543.03392 * math.cos(math.radians(latitude)) / (2 ** zoom)


class TileCache:
    """Disk cache of map tiles, filled by one background thread."""

    def __init__(self, directory: Path, url: str, max_age_days: float = 14.0):
        self.directory = directory
        self.url = url
        self.max_age_s = max_age_days * 86400.0
        self._wanted: "queue.Queue[tuple[int, int, int]]" = queue.Queue()
        self.ready: "queue.Queue[tuple[int, int, int]]" = queue.Queue()
        self._requested: set[tuple[int, int, int]] = set()
        self._failures = 0
        self._offline_until = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="map-tiles", daemon=True)
        self._thread.start()

    def path(self, z: int, x: int, y: int) -> Path:
        return self.directory / str(z) / str(x) / f"{y}.png"

    def cached(self, z: int, x: int, y: int) -> Path | None:
        path = self.path(z, x, y)
        if path.exists() and path.stat().st_size > 0:
            if time.time() - path.stat().st_mtime > self.max_age_s:
                self.request(z, x, y)  # refresh in the background, use it now
            return path
        return None

    def request(self, z: int, x: int, y: int) -> None:
        key = (z, x, y)
        if key in self._requested:
            return
        self._requested.add(key)
        self._wanted.put(key)

    @property
    def offline(self) -> bool:
        return time.monotonic() < self._offline_until

    def stop(self) -> None:
        self._stop.set()
        self._wanted.put((-1, 0, 0))

    def _run(self) -> None:
        while not self._stop.is_set():
            key = self._wanted.get()
            if key[0] < 0:
                return
            if self.offline:
                time.sleep(max(0.0, self._offline_until - time.monotonic()))
            z, x, y = key
            try:
                request = Request(self.url.format(z=z, x=x, y=y), headers={"User-Agent": USER_AGENT})
                with urlopen(request, timeout=10) as response:  # noqa: S310 - configured https URL
                    data = response.read()
                if not data.startswith(b"\x89PNG"):
                    raise ValueError("not a PNG")
                target = self.path(z, x, y)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                self._failures = 0
                self.ready.put(key)
            except Exception as error:  # noqa: BLE001 - no network is a normal state
                self._failures += 1
                self._requested.discard(key)
                LOGGER.debug("Tile %s unavailable: %s", key, error)
                if self._failures >= 3:
                    # Stop hammering a dead connection; try again later.
                    self._offline_until = time.monotonic() + 60.0
                    self._failures = 0


def describe_tiles(settings) -> str:
    config = settings.application.get("map", {})
    directory = settings.root / str(config.get("tile_cache", "data/map_tiles"))
    count = sum(1 for _ in directory.rglob("*.png")) if directory.exists() else 0
    shown = directory.relative_to(settings.root) if directory.is_relative_to(settings.root) else directory
    return f"OpenStreetMap standard tiles, {count} cached in {shown}" + ("" if count else " (fetched on first use)")
