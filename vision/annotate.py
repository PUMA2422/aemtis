"""Draw detections on a frame: boxes, labels, track numbers, a summary bar."""

from __future__ import annotations

from typing import Any

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None

COLOURS = {  # BGR
    "car": (214, 111, 47), "motorcycle": (60, 170, 60), "auto_rickshaw": (0, 190, 255),
    "bus": (40, 40, 220), "truck": (160, 60, 160), "bicycle": (200, 200, 0),
}


def draw(image: Any, detections: list[Any], metrics: Any = None, *,
         roi_box: tuple[int, int, int, int] | None = None, calibration: Any = None,
         title: str = "") -> Any:
    """A copy of ``image`` with everything the detector found drawn on it."""
    if cv2 is None or image is None:
        return image
    out = image.copy()
    h, w = out.shape[:2]
    if roi_box is not None and roi_box != (0, 0, w, h):
        left, top, width, height = roi_box
        cv2.rectangle(out, (left, top), (left + width, top + height), (200, 200, 200), 1)
    if calibration is not None:
        sx, sy = w / calibration.image_size[0], h / calibration.image_size[1]
        pts = [(int(x * sx), int(y * sy)) for x, y in calibration.image_points]
        for a, b in zip(pts, pts[1:] + pts[:1]):
            cv2.line(out, a, b, (0, 255, 255), 1)
    infos = list(getattr(metrics, "vehicles", []) or [])
    for index, d in enumerate(detections):
        info = infos[index] if index < len(infos) else {}
        label = info.get("label", d.label)
        colour = COLOURS.get(label, (255, 255, 255))
        x1, y1, x2, y2 = d.box
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, 2)
        text = f"#{info['id']} " if "id" in info else ""
        text += f"{label} {d.confidence:.2f}"
        if "along_m" in info:
            text += f" {info['along_m']:.0f}m"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 5)), (x1 + tw + 4, max(th + 5, y1)), colour, -1)
        cv2.putText(out, text, (x1 + 2, max(th + 1, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (255, 255, 255), 1, cv2.LINE_AA)
    summary = metrics.summary() if metrics is not None else f"{len(detections)} veh"
    if title:
        summary = f"{title}  |  {summary}"
    cv2.rectangle(out, (0, 0), (w, 22), (0, 0, 0), -1)
    cv2.putText(out, summary, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


__all__ = ["COLOURS", "draw"]
