from __future__ import annotations

import argparse
import getpass
import json
import math
import os
import sys
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import CameraConfig, RtspTransport, StreamType
from .errors import StreamState
from .frames import Frame, PixelFormat
from .sdk import RealtimeVideoSDK, SDKOptions


class RollingFps:
    """Measure completed processing iterations over a short rolling window."""

    def __init__(self, window_s: float = 2.0) -> None:
        if window_s <= 0:
            raise ValueError("window_s must be positive")
        self._window_s = window_s
        self._timestamps: deque[float] = deque()

    def record(self, now: float) -> None:
        self._timestamps.append(now)
        self._discard_old(now)

    def rate(self, now: float) -> float:
        self._discard_old(now)
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed

    def reset(self) -> None:
        self._timestamps.clear()

    def _discard_old(self, now: float) -> None:
        cutoff = now - self._window_s
        while self._timestamps and self._timestamps[0] < cutoff:
            self._timestamps.popleft()


@dataclass(frozen=True, slots=True)
class InferenceResult:
    annotated: Any
    detections: int
    class_counts: tuple[tuple[str, int], ...]
    inference_ms: float


class YoloRunner:
    """Small Ultralytics adapter with lazy imports and single-frame warmup."""

    def __init__(
        self,
        yolo_class: Any,
        numpy_module: Any,
        *,
        model: str,
        device: str,
        imgsz: int,
        confidence: float,
        iou: float,
        max_det: int,
        classes: tuple[int, ...],
    ) -> None:
        self._np = numpy_module
        self._device = None if device == "auto" else device
        self._imgsz = imgsz
        self._confidence = confidence
        self._iou = iou
        self._max_det = max_det
        self._classes = classes
        model_path = Path(model)
        if model_path.parent != Path(".") and not model_path.exists():
            raise FileNotFoundError(f"model path does not exist: {model}")
        self._model = yolo_class(str(model_path), task="detect")

    def warmup(self, width: int, height: int) -> None:
        image = self._np.zeros((height, width, 3), dtype=self._np.uint8)
        self._model.predict(source=image, **self._predict_options())

    def predict(self, image: Any) -> InferenceResult:
        started = time.perf_counter()
        results = self._model.predict(source=image, **self._predict_options())
        inference_ms = (time.perf_counter() - started) * 1000.0
        if not results:
            raise RuntimeError("YOLO returned no result for the input frame")

        result = results[0]
        annotated = result.plot()
        if annotated is None:
            raise RuntimeError("YOLO could not render an annotated frame")

        boxes = result.boxes
        detection_count = 0 if boxes is None else len(boxes)
        class_counts: tuple[tuple[str, int], ...] = ()
        if boxes is not None and detection_count:
            names = result.names
            counts: dict[str, int] = {}
            class_ids = boxes.cls.detach().cpu().numpy().astype(int).tolist()
            for class_id in class_ids:
                label = str(names.get(class_id, class_id))
                counts[label] = counts.get(label, 0) + 1
            class_counts = tuple(
                sorted(counts.items(), key=lambda item: (-item[1], item[0]))
            )

        return InferenceResult(
            annotated=annotated,
            detections=detection_count,
            class_counts=class_counts,
            inference_ms=inference_ms,
        )

    def _predict_options(self) -> dict[str, Any]:
        options: dict[str, Any] = {
            "imgsz": self._imgsz,
            "conf": self._confidence,
            "iou": self._iou,
            "max_det": self._max_det,
            "verbose": False,
        }
        if self._device is not None:
            options["device"] = self._device
        if self._classes:
            options["classes"] = list(self._classes)
        return options


def _parse_class_list(value: str) -> tuple[int, ...]:
    parsed: set[int] = set()
    for item in value.split(","):
        item = item.strip()
        if not item:
            raise argparse.ArgumentTypeError("class list contains an empty item")
        try:
            class_id = int(item)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"invalid class id {item!r}; expected a non-negative integer"
            ) from exc
        if class_id < 0:
            raise argparse.ArgumentTypeError(
                "class ids must be non-negative integers"
            )
        parsed.add(class_id)
    return tuple(sorted(parsed))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yolo-realtime-demo",
        description=(
            "Consume the newest frame from RealtimeVideoSDK and run Ultralytics "
            "YOLO detection in real time."
        ),
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("CAMERA_HOST"),
        help="camera IP or hostname (default: CAMERA_HOST)",
    )
    parser.add_argument("--port", type=int, default=554, help="RTSP port")
    parser.add_argument(
        "--username",
        default=os.environ.get("CAMERA_USERNAME", "admin"),
        help="camera username (default: CAMERA_USERNAME or admin)",
    )
    parser.add_argument(
        "--stream",
        choices=("main", "sub"),
        default="sub",
        help="Hikvision RTSP stream type (default: sub)",
    )
    parser.add_argument("--channel", type=int, default=1, help="camera channel")
    parser.add_argument(
        "--rtsp-path",
        help="override the channel-derived RTSP path",
    )
    parser.add_argument(
        "--transport",
        choices=("tcp", "udp"),
        default="tcp",
        help="RTSP transport (default: tcp)",
    )
    parser.add_argument(
        "--ffmpeg",
        default=os.environ.get("FFMPEG_BIN", "ffmpeg"),
        help="ffmpeg executable (default: FFMPEG_BIN or ffmpeg)",
    )
    parser.add_argument(
        "--device-id",
        default="yolo-demo-camera",
        help="SDK device identifier",
    )
    parser.add_argument("--width", type=int, default=640, help="capture width")
    parser.add_argument("--height", type=int, default=360, help="capture height")
    parser.add_argument(
        "--model",
        default=os.environ.get("YOLO_MODEL", "yolo11s.pt"),
        help="YOLO model path or model name (default: YOLO_MODEL or yolo11s.pt)",
    )
    parser.add_argument(
        "--device",
        default=os.environ.get("YOLO_DEVICE", "cpu"),
        help="Ultralytics device: cpu, 0, xpu, auto, etc. (default: cpu)",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO input size")
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="confidence threshold (default: 0.25)",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.70,
        help="NMS IoU threshold (default: 0.70)",
    )
    parser.add_argument(
        "--max-det",
        type=int,
        default=100,
        help="maximum detections per frame (default: 100)",
    )
    parser.add_argument(
        "--classes",
        action="append",
        type=_parse_class_list,
        default=[],
        metavar="ID[,ID...]",
        help="restrict to class ids, for example --classes 0 or --classes 0,2",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="stop after N streaming seconds; 0 runs until q/Ctrl+C",
    )
    parser.add_argument(
        "--timeout-ms",
        type=float,
        default=1000.0,
        help="maximum SDK frame wait in milliseconds (default: 1000)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="run without an OpenCV window (useful for headless verification)",
    )
    parser.add_argument(
        "--snapshot",
        type=Path,
        help="save the first displayed frame to this path when inference completes",
    )
    parser.add_argument(
        "--title",
        default="YOLO Realtime Detection",
        help="OpenCV window title",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="show a full traceback on failure",
    )
    return parser


def _resolve_password() -> str:
    password = os.environ.get("CAMERA_PASSWORD")
    if password is not None:
        return password
    if not sys.stdin.isatty():
        raise RuntimeError(
            "CAMERA_PASSWORD is required when standard input is not interactive"
        )
    return getpass.getpass("Camera password: ")


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not args.host:
        parser.error("--host or CAMERA_HOST is required")
    if args.width <= 0 or args.height <= 0:
        parser.error("--width and --height must be positive")
    if args.imgsz <= 0:
        parser.error("--imgsz must be positive")
    if not math.isfinite(args.conf) or not 0.0 <= args.conf <= 1.0:
        parser.error("--conf must be between 0 and 1")
    if not math.isfinite(args.iou) or not 0.0 <= args.iou <= 1.0:
        parser.error("--iou must be between 0 and 1")
    if args.max_det <= 0:
        parser.error("--max-det must be positive")
    if not math.isfinite(args.duration) or args.duration < 0:
        parser.error("--duration must be a finite non-negative number")
    if not math.isfinite(args.timeout_ms) or args.timeout_ms <= 0:
        parser.error("--timeout-ms must be positive")


def _load_demo_dependencies() -> tuple[Any, Any, Any]:
    try:
        import cv2
        import numpy
    except ImportError as exc:
        raise RuntimeError(
            "Demo dependencies are missing. Install with: pip install -e '.[demo]'"
        ) from exc
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics is missing. Install with: pip install -e '.[demo]'"
        ) from exc
    return cv2, numpy, YOLO


def _frame_to_bgr(frame: Frame, numpy_module: Any) -> Any:
    if frame.pixel_format is not PixelFormat.BGR24:
        raise ValueError(
            f"YOLO demo requires bgr24 frames, got {frame.pixel_format.value}"
        )
    expected_stride = frame.width * 3
    if frame.stride != expected_stride:
        raise ValueError(
            f"unexpected BGR24 stride: {frame.stride}, expected {expected_stride}"
        )
    expected_bytes = frame.width * frame.height * 3
    if frame.bytes_per_frame != expected_bytes:
        raise ValueError(
            f"unexpected BGR24 frame size: {frame.bytes_per_frame}, "
            f"expected {expected_bytes}"
        )
    return numpy_module.frombuffer(frame.pixel_buffer, dtype=numpy_module.uint8).reshape(
        frame.height, frame.width, 3
    )


def _draw_hud(cv2: Any, image: Any, lines: Sequence[str]) -> Any:
    import numpy

    height, width = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.52 if width >= 640 else 0.42
    thickness = 1
    widest_text = max(
        (
            cv2.getTextSize(line, font, scale, thickness)[0][0]
            for line in lines
        ),
        default=0,
    )
    available_width = max(1, width - 20)
    if widest_text > available_width:
        scale *= available_width / widest_text
    line_height = 23 if width >= 640 else 19
    panel_height = line_height * len(lines) + 14
    canvas = numpy.empty((height + panel_height, width, 3), dtype=image.dtype)
    canvas[:height] = image
    canvas[height:] = (20, 22, 24)
    for index, line in enumerate(lines):
        baseline_y = height + 20 + index * line_height
        cv2.putText(
            canvas,
            line,
            (10, baseline_y),
            font,
            scale,
            (245, 245, 245),
            thickness,
            cv2.LINE_AA,
        )
    return canvas


def _snapshot_path(base: Path | None, index: int) -> Path:
    if base is None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        return Path.cwd() / f"yolo-snapshot-{stamp}.jpg"
    path = base.expanduser()
    if not path.suffix:
        path = path.with_suffix(".jpg")
    if index == 0:
        return path
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return path.with_name(f"{path.stem}-{stamp}{path.suffix}")


def _write_snapshot(cv2: Any, image: Any, path: Path) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    extension = path.suffix.lower() or ".jpg"
    parameters = (
        [cv2.IMWRITE_JPEG_QUALITY, 95]
        if extension in {".jpg", ".jpeg"}
        else []
    )
    succeeded, encoded = cv2.imencode(extension, image, parameters)
    if not succeeded:
        raise RuntimeError(f"OpenCV could not encode snapshot: {path}")
    path.write_bytes(encoded.tobytes())


def _hud_lines(
    *,
    rolling_fps: float,
    inference_result: InferenceResult,
    frame: Frame,
    statistics: Any,
) -> tuple[str, ...]:
    classes = ", ".join(
        f"{name}={count}" for name, count in inference_result.class_counts[:3]
    )
    object_line = f"Infer {inference_result.inference_ms:.1f} ms | Objects {inference_result.detections}"
    if classes:
        object_line += f" ({classes})"
    return (
        f"Process {rolling_fps:.1f} FPS",
        object_line,
        (
            f"Stream segment {frame.segment} | seq {frame.sequence} | "
            f"rx {statistics.current_fps:.1f} FPS"
        ),
        (
            f"SDK {statistics.state.value} | stale drops "
            f"{statistics.dropped_stale_frames}"
        ),
    )


def run_demo(
    args: argparse.Namespace,
    *,
    password: str,
    cv2: Any,
    numpy_module: Any,
    yolo_class: Any,
) -> dict[str, Any]:
    detector = YoloRunner(
        yolo_class,
        numpy_module,
        model=args.model,
        device=args.device,
        imgsz=args.imgsz,
        confidence=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        classes=tuple(sorted({item for group in args.classes for item in group})),
    )
    detector.warmup(args.width, args.height)

    camera_config = CameraConfig(
        device_id=args.device_id,
        display_name=args.title,
        host=args.host,
        port=args.port,
        username=args.username,
        password=password,
        channel=args.channel,
        stream_type=StreamType(args.stream),
        rtsp_path=args.rtsp_path,
        width=args.width,
        height=args.height,
        pixel_format=PixelFormat.BGR24,
        rtsp_transport=RtspTransport(args.transport),
    )

    sdk = RealtimeVideoSDK()
    session = None
    final_statistics: dict[str, object] | None = None
    processed_frames = 0
    total_inference_ms = 0.0
    snapshot_paths: list[str] = []
    stop_reason = "unknown"
    pause = False
    first_snapshot_pending = args.snapshot is not None
    last_displayed: Any | None = None
    rolling_fps = RollingFps()
    run_started: float | None = None

    if not args.no_display:
        cv2.namedWindow(args.title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(
            args.title,
            min(args.width, 1280),
            min(args.height + 110, 800),
        )

    try:
        sdk.initialize(SDKOptions(ffmpeg_path=args.ffmpeg))
        session = sdk.open_session(camera_config)
        session.start()
        if not session.wait_until_streaming(timeout_s=15.0):
            stats = session.get_statistics()
            raise RuntimeError(
                "camera stream did not start: "
                f"state={stats.state.value}, code={stats.last_error_code}, "
                f"message={stats.last_error_message}"
            )

        run_started = time.monotonic()
        deadline = (
            run_started + args.duration if args.duration > 0.0 else None
        )

        while True:
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                stop_reason = "duration"
                break

            if pause:
                if args.no_display:
                    time.sleep(0.03)
                    continue
                key = cv2.waitKey(30) & 0xFF
                if key in (ord("q"), 27):
                    stop_reason = "user"
                    break
                if key in (ord("p"), ord(" ")):
                    pause = False
                    rolling_fps.reset()
                if key == ord("s") and last_displayed is not None:
                    path = _snapshot_path(args.snapshot, len(snapshot_paths))
                    _write_snapshot(cv2, last_displayed, path)
                    snapshot_paths.append(str(path.resolve()))
                continue

            wait_ms = min(args.timeout_ms, 30.0) if not args.no_display else args.timeout_ms
            frame = session.get_latest_frame(timeout_ms=wait_ms)
            if frame is None:
                if session.get_state() is StreamState.FAILED:
                    stop_reason = "stream_failed"
                    break
                if not args.no_display:
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        stop_reason = "user"
                        break
                    if key in (ord("p"), ord(" ")):
                        pause = True
                        rolling_fps.reset()
                continue

            image = _frame_to_bgr(frame, numpy_module)
            inference_result = detector.predict(image)
            processed_frames += 1
            total_inference_ms += inference_result.inference_ms
            rolling_fps.record(time.monotonic())
            statistics = session.get_statistics()
            displayed = _draw_hud(
                cv2,
                inference_result.annotated,
                _hud_lines(
                    rolling_fps=rolling_fps.rate(time.monotonic()),
                    inference_result=inference_result,
                    frame=frame,
                    statistics=statistics,
                ),
            )
            last_displayed = displayed

            if (
                first_snapshot_pending
                and processed_frames >= 2
                and args.snapshot is not None
            ):
                path = _snapshot_path(args.snapshot, 0)
                _write_snapshot(cv2, displayed, path)
                snapshot_paths.append(str(path.resolve()))
                first_snapshot_pending = False

            if args.no_display:
                continue

            cv2.imshow(args.title, displayed)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                stop_reason = "user"
                break
            if key in (ord("p"), ord(" ")):
                pause = True
                rolling_fps.reset()
            if key == ord("s"):
                path = _snapshot_path(args.snapshot, len(snapshot_paths))
                _write_snapshot(cv2, displayed, path)
                snapshot_paths.append(str(path.resolve()))
    except KeyboardInterrupt:
        stop_reason = "interrupted"
    finally:
        if session is not None:
            session.close()
            final_statistics = session.get_statistics().as_dict()
        sdk.shutdown()
        if not args.no_display:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    elapsed_s = (
        max(0.0, time.monotonic() - run_started)
        if run_started is not None and processed_frames
        else 0.0
    )
    return {
        "stop_reason": stop_reason,
        "processed_frames": processed_frames,
        "processed_fps": round(processed_frames / elapsed_s, 3) if elapsed_s else 0.0,
        "average_inference_ms": (
            round(total_inference_ms / processed_frames, 3)
            if processed_frames
            else 0.0
        ),
        "snapshots": snapshot_paths,
        "camera": camera_config.to_dict(redact=True),
        "model": {
            "path": args.model,
            "device": args.device,
            "imgsz": args.imgsz,
            "conf": args.conf,
            "iou": args.iou,
            "max_det": args.max_det,
            "classes": sorted({item for group in args.classes for item in group}),
        },
        "sdk": final_statistics,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    try:
        password = _resolve_password()
        cv2, numpy_module, yolo_class = _load_demo_dependencies()
        summary = run_demo(
            args,
            password=password,
            cv2=cv2,
            numpy_module=numpy_module,
            yolo_class=yolo_class,
        )
    except Exception as exc:
        if args.debug:
            raise
        print(f"yolo-realtime-demo: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
