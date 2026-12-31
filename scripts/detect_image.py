"""Run the vehicle detector on images, a video, or the ESP32-CAM.

Prints what the controller would receive -- count by class, PCU, queue,
spacing, occupancy -- and saves a copy of each image with the boxes drawn,
so the detector can be checked before it is trusted in a run.

Usage:
    python scripts/detect_image.py road.jpg [more.jpg ...]
    python scripts/detect_image.py traffic.mp4              # every 0.5 s
    python scripts/detect_image.py --camera                 # the configured stream
    python scripts/detect_image.py --camera --frames 20     # 20 frames, with motion

Annotated copies go to data/detections/.  Settings (model, ROI,
calibration, PCU) are read from the `vision:` section of
config/application.yaml, so this shows exactly what a run would see.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from vision.detector import RegionOfInterest, VehicleDetector  # noqa: E402
from vision.metrics import CongestionEstimator  # noqa: E402

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

COLOURS = {  # BGR
    "car": (214, 111, 47), "motorcycle": (60, 170, 60), "auto_rickshaw": (0, 190, 255),
    "bus": (40, 40, 220), "truck": (160, 60, 160), "bicycle": (200, 200, 0),
}


def load_vision() -> dict:
    with open(ROOT / "config" / "application.yaml", encoding="utf-8") as handle:
        return (yaml.safe_load(handle) or {}).get("vision") or {}


def draw(image, result, metrics, roi_box, calibration):
    out = image.copy()
    left, top, width, height = roi_box
    cv2.rectangle(out, (left, top), (left + width, top + height), (200, 200, 200), 1)
    if calibration is not None:
        h, w = image.shape[:2]
        sx, sy = w / calibration.image_size[0], h / calibration.image_size[1]
        pts = [(int(x * sx), int(y * sy)) for x, y in calibration.image_points]
        for a, b in zip(pts, pts[1:] + pts[:1]):
            cv2.line(out, a, b, (0, 255, 255), 1)
    for d, info in zip(result.detections, metrics.vehicles):
        colour = COLOURS.get(info["label"], (255, 255, 255))
        x1, y1, x2, y2 = d.box
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, 2)
        text = f"{info['label']} {d.confidence:.2f}"
        if "along_m" in info:
            text += f" {info['along_m']:.0f}m"
        cv2.putText(out, text, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(out, metrics.summary(), (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def report(name, result, metrics, verbose):
    print(f"\n{name}")
    print(f"  detector : {result.backend} -- {result.detail}")
    print(f"  measures : {metrics.summary()}")
    data = metrics.to_dict(with_vehicles=verbose)
    print("  " + json.dumps(data, indent=None))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="*", help="image or video files")
    parser.add_argument("--camera", action="store_true", help="read the configured stream_url")
    parser.add_argument("--frames", type=int, default=1, help="frames to take from a video or stream")
    parser.add_argument("--model", help="override vision.model_path")
    parser.add_argument("--conf", type=float, help="override vision.confidence_threshold")
    parser.add_argument("--full-frame", action="store_true", help="ignore the region of interest")
    parser.add_argument("--tiles", type=int, help="override vision.tiles (0 = whole frame only)")
    parser.add_argument("--verbose", "-v", action="store_true", help="list every vehicle")
    args = parser.parse_args()

    if cv2 is None:
        print("OpenCV is not installed:  pip install ultralytics  (brings OpenCV with it)")
        return 1
    if not args.inputs and not args.camera:
        parser.print_help()
        return 1

    vision = load_vision()
    roi = RegionOfInterest(0, 0, 1, 1) if args.full_frame else RegionOfInterest.from_settings(vision.get("roi"))
    detector = VehicleDetector(
        model_path=args.model or str(vision.get("model_path", "models/yolo11n.pt")),
        confidence_threshold=args.conf if args.conf is not None else float(vision.get("confidence_threshold", 0.35)),
        vehicle_classes=tuple(vision.get("vehicle_classes") or ()) or None,
        roi=roi,
        project_root=ROOT,
        image_size=int(vision.get("image_size", 640)),
        tiles=args.tiles if args.tiles is not None else int(vision.get("tiles", 2)),
        tile_overlap=float(vision.get("tile_overlap", 0.25)),
    )
    print(f"Detector: {detector.backend} -- {detector.detail}")
    if detector.backend != "yolo":
        print("No YOLO model loaded; see ESP32_CAM.md (Vehicle detection) to install one.")

    out_dir = ROOT / "data" / "detections"
    out_dir.mkdir(parents=True, exist_ok=True)

    def handle(name, image, estimator, track):
        result = detector.detect(image)
        h, w = image.shape[:2]
        box = roi.pixel_box(w, h)
        metrics = estimator.measure(result.detections, w, h, roi_box=box, track=track)
        report(name, result, metrics, args.verbose)
        target = out_dir / f"{Path(name).stem}_detected.jpg"
        cv2.imwrite(str(target), draw(image, result, metrics, box, estimator.calibration))
        print(f"  saved    : {target.relative_to(ROOT)}")

    sources = list(args.inputs)
    if args.camera:
        sources.append(str(vision.get("stream_url", "")))

    for source in sources:
        is_stream = "://" in source
        if not is_stream and not Path(source).exists():
            path = Path(source)
            folder = path.parent if str(path.parent) not in ("", ".") else Path(".")
            similar = sorted(p.name for p in folder.glob(f"{path.stem}.*") if p.is_file())
            hint = f" -- did you mean {', '.join(similar)}?" if similar else ""
            print(f"\n{source}: file not found{hint}")
            continue
        suffix = Path(source).suffix.lower()
        if not is_stream and suffix in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            image = cv2.imread(source)
            if image is None:
                print(f"\n{source}: could not read the image")
                continue
            handle(source, image, CongestionEstimator(vision), track=False)
            continue

        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            print(f"\n{source}: could not open")
            continue
        estimator = CongestionEstimator(vision)  # one tracker across the frames
        fps = capture.get(cv2.CAP_PROP_FPS) or 0
        step = max(1, int(round(fps * 0.5))) if fps and not is_stream else 1
        taken, index = 0, 0
        stem = "camera" if is_stream else Path(source).stem
        while taken < args.frames:
            ok, image = capture.read()
            if not ok or image is None:
                break
            index += 1
            if not is_stream and (index - 1) % step:
                continue
            taken += 1
            handle(f"{stem}_{taken:03d}", image, estimator, track=args.frames > 1)
            if is_stream:
                time.sleep(0.5)
        capture.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
