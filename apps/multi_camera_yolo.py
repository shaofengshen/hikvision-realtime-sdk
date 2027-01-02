from __future__ import annotations

import argparse
import getpass
import json
import math
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from realtime_video_sdk import (
    Frame,
    IsapiSnapshotConfig,
    IsapiSnapshotSource,
    IsapiSourceStatistics,
    RealtimeVideoSDK,
)

from .live_cli import _resolve_device, _resolve_model
from .yolo_demo import (
    InferenceResult,
    RollingFps,
    YoloRunner,
    _draw_hud,
    _frame_to_bgr,
    _load_demo_dependencies,
    _parse_class_list,
    _write_snapshot,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hikvision-yolo-multi",
        description=(
            "Open multiple Hikvision ISAPI snapshot sources through the SDK and "
            "run real-time YOLO detection with one shared model."
        ),
    )
    parser.add_argument(
        "hosts",
        metavar="IP",
        nargs="+",
        help="one or more camera IP addresses or hostnames",
    )
    parser.add_argument(
        "--username",
        default=os.environ.get("CAMERA_USERNAME", "admin"),
        help="camera username (default: CAMERA_USERNAME or admin)",
    )
    parser.add_argument(
        "--password-stdin",
        action="store_true",
        help="read the shared camera password from one line on standard input",
    )
    parser.add_argument("--channel", type=int, default=1, help="camera channel (default: 1)")
    parser.add_argument(
        "--stream",
        choices=("main", "sub"),
        default="sub",
        help="ISAPI stream used for snapshot polling (default: sub)",
    )
    parser.add_argument(
        "--poll-fps",
        type=float,
        default=12.0,
        help="maximum ISAPI polling rate per camera (default: 12)",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=5.0,
        help="ISAPI request timeout in seconds (default: 5)",
    )
    parser.add_argument("--width", type=int, default=640, help="capture width (default: 640)")
    parser.add_argument("--height", type=int, default=360, help="capture height (default: 360)")
    parser.add_argument(
        "--model",
        help="YOLO model path or name; defaults to the bundled OpenVINO model",
    )
    parser.add_argument(
        "--device",
        help="Ultralytics/OpenVINO device; defaults to xpu when an OpenVINO GPU is available",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO input size (default: 640)")
    parser.add_argument("--conf", type=float, default=0.25, help="confidence threshold (default: 0.25)")
    parser.add_argument("--iou", type=float, default=0.70, help="NMS IoU threshold (default: 0.70)")
    parser.add_argument("--max-det", type=int, default=100, help="maximum detections per frame")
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
        help="stop after N seconds; 0 runs until q/Esc/Ctrl+C",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=15.0,
        help="maximum seconds to wait for every camera's first frame (default: 15)",
    )
    parser.add_argument("--no-display", action="store_true", help="run without OpenCV windows")
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        help="save the first annotated frame from each camera to this directory",
    )
    parser.add_argument(
        "--title-prefix",
        default="YOLO",
        help="prefix for each OpenCV window title (default: YOLO)",
    )
    parser.add_argument("--debug", action="store_true", help="show a full traceback on failure")
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    normalized = [host.strip().lower() for host in args.hosts]
    if len(set(normalized)) != len(normalized):
        parser.error("each camera host may only be specified once")
    if args.channel < 1 or args.channel > 9999:
        parser.error("--channel must be between 1 and 9999")
    if args.width <= 0 or args.height <= 0:
        parser.error("--width and --height must be positive")
    if not math.isfinite(args.poll_fps) or not 0.0 < args.poll_fps <= 60.0:
        parser.error("--poll-fps must be greater than 0 and no more than 60")
    if not math.isfinite(args.request_timeout) or args.request_timeout <= 0.0:
        parser.error("--request-timeout must be positive")
    if args.imgsz <= 0:
        parser.error("--imgsz must be positive")
    if not math.isfinite(args.conf) or not 0.0 <= args.conf <= 1.0:
        parser.error("--conf must be between 0 and 1")
    if not math.isfinite(args.iou) or not 0.0 <= args.iou <= 1.0:
        parser.error("--iou must be between 0 and 1")
    if args.max_det <= 0:
        parser.error("--max-det must be positive")
    if not math.isfinite(args.duration) or args.duration < 0.0:
        parser.error("--duration must be a finite non-negative number")
    if not math.isfinite(args.startup_timeout) or args.startup_timeout <= 0.0:
        parser.error("--startup-timeout must be positive")


def _resolve_password(args: argparse.Namespace) -> str:
    if args.password_stdin:
        value = sys.stdin.readline()
        if not value:
            raise ValueError("no password was provided on standard input")
        password = value.rstrip("\r\n")
    else:
        configured = os.environ.get("CAMERA_PASSWORD")
        if configured is not None:
            password = configured
        elif not sys.stdin.isatty():
            raise ValueError(
                "CAMERA_PASSWORD is required; use --password-stdin, set "
                "CAMERA_PASSWORD, or run interactively"
            )
        else:
            password = getpass.getpass("Camera password: ")
    if not password:
        raise ValueError("camera password must not be empty")
    return password


def _hud_lines(
    *,
    frame: Frame,
    inference_result: InferenceResult,
    process_fps: float,
    source_stats: IsapiSourceStatistics,
    now: float,
) -> tuple[str, ...]:
    classes = ", ".join(
        f"{name}={count}" for name, count in inference_result.class_counts[:3]
    )
    object_line = (
        f"Infer {inference_result.inference_ms:.1f} ms | "
        f"Objects {inference_result.detections}"
    )
    if classes:
        object_line += f" ({classes})"
    frame_age_ms = max(
        0.0, now - frame.received_monotonic_ns / 1_000_000_000
    ) * 1000.0
    decode_ms = source_stats.last_decode_ms or 0.0
    capture_line = (
        f"Capture {source_stats.current_fps:.1f} FPS | "
        f"age {frame_age_ms:.0f} ms | decode {decode_ms:.1f} ms"
    )
    if source_stats.last_error_code is not None:
        capture_line += f" | {source_stats.last_error_code.value} retrying"
    return (
        f"ISAPI {source_stats.host} | {source_stats.stream_type} | {source_stats.endpoint.rsplit('/', 2)[-2]}",
        capture_line,
        f"Process {process_fps:.1f} FPS",
        object_line,
        f"Frame {frame.sequence} | total {source_stats.frames_read}",
    )


def _snapshot_path(directory: Path, host: str, stream: str, index: int) -> Path:
    safe_host = "".join(
        character if character.isalnum() or character in ".-_" else "_"
        for character in host
    )
    stem = f"yolo-{safe_host}-{stream}"
    name = (
        f"{stem}.jpg"
        if index == 0
        else f"{stem}-{time.strftime('%Y%m%d-%H%M%S')}-{index}.jpg"
    )
    return directory / name


@dataclass(slots=True)
class _CameraRuntime:
    host: str
    source: IsapiSnapshotSource
    title: str
    last_sequence: int = 0
    processed_frames: int = 0
    total_inference_ms: float = 0.0
    last_class_counts: tuple[tuple[str, int], ...] = ()
    last_displayed: Any | None = None
    snapshot_saved: bool = False
    rolling_fps: RollingFps | None = None


def run_multi(
    args: argparse.Namespace,
    *,
    password: str,
    cv2: Any,
    numpy_module: Any,
    yolo_class: Any,
) -> dict[str, Any]:
    model = _resolve_model(args.model)
    device = _resolve_device(args.device, model)
    detector = YoloRunner(
        yolo_class,
        numpy_module,
        model=model,
        device=device,
        imgsz=args.imgsz,
        confidence=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        classes=tuple(sorted({item for group in args.classes for item in group})),
    )
    detector.warmup(args.width, args.height)

    sdk = RealtimeVideoSDK()
    runtimes: list[_CameraRuntime] = []
    for index, raw_host in enumerate(args.hosts, start=1):
        host = raw_host.strip().lower()
        source_config = IsapiSnapshotConfig(
            device_id=f"camera-{index}",
            host=host,
            username=args.username,
            password=password,
            channel=args.channel,
            stream_type=args.stream,
            width=args.width,
            height=args.height,
            poll_fps=args.poll_fps,
            request_timeout_s=args.request_timeout,
        )
        source = sdk.open_isapi_source(source_config)
        runtimes.append(
            _CameraRuntime(
                host=host,
                source=source,
                title=f"{args.title_prefix} {host}",
                rolling_fps=RollingFps(),
            )
        )

    snapshot_paths: list[str] = []
    stop_reason = "unknown"
    pause = False
    processed_total = 0
    total_inference_ms = 0.0
    combined_fps = RollingFps()
    started_at: float | None = None

    try:
        for runtime in runtimes:
            runtime.source.start()

        startup_deadline = time.monotonic() + args.startup_timeout
        for runtime in runtimes:
            remaining = max(0.0, startup_deadline - time.monotonic())
            if not runtime.source.wait_until_streaming(remaining):
                stats = runtime.source.get_statistics()
                raise RuntimeError(
                    f"camera {runtime.host} did not produce a frame: "
                    f"state={stats.state.value}, "
                    f"code={stats.last_error_code.value if stats.last_error_code else None}, "
                    f"message={stats.last_error_message}, detail={stats.last_error_detail}"
                )

        if not args.no_display:
            for index, runtime in enumerate(runtimes):
                cv2.namedWindow(runtime.title, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(
                    runtime.title,
                    min(args.width, 1280),
                    min(args.height + 145, 800),
                )
                cv2.moveWindow(runtime.title, 40 + index * 700, 60)

        started_at = time.monotonic()
        deadline = started_at + args.duration if args.duration > 0.0 else None
        next_index = 0
        while True:
            if deadline is not None and time.monotonic() >= deadline:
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
                    combined_fps.reset()
                    for runtime in runtimes:
                        runtime.rolling_fps.reset()
                continue

            selected: tuple[int, _CameraRuntime, Frame] | None = None
            for offset in range(len(runtimes)):
                index = (next_index + offset) % len(runtimes)
                runtime = runtimes[index]
                frame = runtime.source.get_latest_frame(timeout_ms=0.0)
                if frame is not None and frame.sequence > runtime.last_sequence:
                    selected = (index, runtime, frame)
                    break

            if selected is None:
                if args.no_display:
                    time.sleep(0.004)
                else:
                    key = cv2.waitKey(5) & 0xFF
                    if key in (ord("q"), 27):
                        stop_reason = "user"
                        break
                    if key in (ord("p"), ord(" ")):
                        pause = True
                        combined_fps.reset()
                        for runtime in runtimes:
                            runtime.rolling_fps.reset()
                    if key == ord("s") and args.snapshot_dir is not None:
                        for runtime in runtimes:
                            if runtime.last_displayed is None:
                                continue
                            path = _snapshot_path(
                                args.snapshot_dir,
                                runtime.host,
                                args.stream,
                                len(snapshot_paths),
                            )
                            _write_snapshot(cv2, runtime.last_displayed, path)
                            snapshot_paths.append(str(path.resolve()))
                        cv2.waitKey(1)
                continue

            index, runtime, frame = selected
            runtime.last_sequence = frame.sequence
            next_index = (index + 1) % len(runtimes)
            image = _frame_to_bgr(frame, numpy_module)
            inference_result = detector.predict(image)
            processed_at = time.monotonic()
            runtime.processed_frames += 1
            runtime.total_inference_ms += inference_result.inference_ms
            runtime.last_class_counts = inference_result.class_counts
            runtime.rolling_fps.record(processed_at)
            processed_total += 1
            total_inference_ms += inference_result.inference_ms
            combined_fps.record(processed_at)
            source_stats = runtime.source.get_statistics()
            displayed = _draw_hud(
                cv2,
                inference_result.annotated,
                _hud_lines(
                    frame=frame,
                    inference_result=inference_result,
                    process_fps=runtime.rolling_fps.rate(processed_at),
                    source_stats=source_stats,
                    now=processed_at,
                ),
            )
            runtime.last_displayed = displayed

            if (
                args.snapshot_dir is not None
                and not runtime.snapshot_saved
                and runtime.processed_frames >= 2
            ):
                path = _snapshot_path(
                    args.snapshot_dir,
                    runtime.host,
                    args.stream,
                    0,
                )
                _write_snapshot(cv2, displayed, path)
                snapshot_paths.append(str(path.resolve()))
                runtime.snapshot_saved = True

            if args.no_display:
                continue

            cv2.imshow(runtime.title, displayed)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                stop_reason = "user"
                break
            if key in (ord("p"), ord(" ")):
                pause = True
                combined_fps.reset()
                for item in runtimes:
                    item.rolling_fps.reset()
            if key == ord("s") and args.snapshot_dir is not None:
                for item in runtimes:
                    if item.last_displayed is None:
                        continue
                    path = _snapshot_path(
                        args.snapshot_dir,
                        item.host,
                        args.stream,
                        len(snapshot_paths),
                    )
                    _write_snapshot(cv2, item.last_displayed, path)
                    snapshot_paths.append(str(path.resolve()))
    except KeyboardInterrupt:
        stop_reason = "interrupted"
    finally:
        sdk.shutdown()
        if not args.no_display:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    elapsed_s = (
        max(0.0, time.monotonic() - started_at)
        if started_at is not None
        else 0.0
    )
    cameras: list[dict[str, Any]] = []
    for runtime in runtimes:
        stats = runtime.source.get_statistics().as_dict()
        stats.update(
            {
                "processed_frames": runtime.processed_frames,
                "processed_fps": (
                    round(runtime.rolling_fps.rate(time.monotonic()), 3)
                    if runtime.rolling_fps is not None
                    else 0.0
                ),
                "average_inference_ms": (
                    round(runtime.total_inference_ms / runtime.processed_frames, 3)
                    if runtime.processed_frames
                    else 0.0
                ),
                "last_class_counts": [
                    {"name": name, "count": count}
                    for name, count in runtime.last_class_counts
                ],
                "window_title": None if args.no_display else runtime.title,
            }
        )
        cameras.append(stats)
    return {
        "stop_reason": stop_reason,
        "elapsed_s": round(elapsed_s, 3),
        "processed_frames": processed_total,
        "processed_fps": round(processed_total / elapsed_s, 3) if elapsed_s else 0.0,
        "average_inference_ms": (
            round(total_inference_ms / processed_total, 3) if processed_total else 0.0
        ),
        "snapshots": snapshot_paths,
        "model": {
            "path": model,
            "device": device,
            "imgsz": args.imgsz,
            "conf": args.conf,
            "iou": args.iou,
            "max_det": args.max_det,
            "classes": sorted({item for group in args.classes for item in group}),
        },
        "cameras": cameras,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    try:
        password = _resolve_password(args)
        cv2, numpy_module, yolo_class = _load_demo_dependencies()
        summary = run_multi(
            args,
            password=password,
            cv2=cv2,
            numpy_module=numpy_module,
            yolo_class=yolo_class,
        )
    except Exception as exc:
        if args.debug:
            raise
        safe_message = (
            str(exc).replace(password, "***")
            if "password" in locals()
            else str(exc)
        )
        print(f"hikvision-yolo-multi: {safe_message}", file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
