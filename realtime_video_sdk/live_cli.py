from __future__ import annotations

import argparse
import getpass
import json
import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .yolo_demo import (
    _load_demo_dependencies,
    _parse_class_list,
    _validate_args,
    run_demo,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = "yolo11s_openvino_model"
FALLBACK_MODEL = "yolo11s.pt"


def _find_default_model() -> str:
    for base in (Path.cwd(), PROJECT_ROOT):
        for name in (DEFAULT_MODEL_DIR, FALLBACK_MODEL):
            candidate = base / name
            if candidate.exists():
                return str(candidate)
    return FALLBACK_MODEL


def _resolve_model(explicit: str | None) -> str:
    if explicit:
        return explicit
    configured = os.environ.get("YOLO_MODEL")
    if configured:
        return configured
    return _find_default_model()


def _is_openvino_model(model: str) -> bool:
    path = Path(model)
    return path.suffix.lower() == ".xml" or (
        path.is_dir() and any(path.glob("*.xml"))
    )


def _resolve_device(explicit: str | None, model: str) -> str:
    if explicit:
        return explicit
    if not _is_openvino_model(model):
        return "cpu"
    try:
        import openvino as ov

        devices = ov.Core().available_devices
    except Exception:
        return "cpu"
    if any(str(device).upper().startswith("GPU") for device in devices):
        return "xpu"
    return "cpu"


def _resolve_ffmpeg(explicit: str | None) -> str:
    if explicit:
        return explicit
    configured = os.environ.get("FFMPEG_BIN")
    if configured:
        return configured
    discovered = shutil.which("ffmpeg")
    if discovered:
        return discovered
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def _resolve_password(args: argparse.Namespace) -> str:
    if args.password is not None and args.password_stdin:
        raise ValueError("provide the password either as an argument or via --password-stdin")
    if args.password is not None:
        return args.password
    if args.password_stdin:
        value = sys.stdin.readline()
        if not value:
            raise ValueError("no password was provided on standard input")
        return value.rstrip("\r\n")
    configured = os.environ.get("CAMERA_PASSWORD")
    if configured is not None:
        return configured
    if not sys.stdin.isatty():
        raise ValueError(
            "password is required; pass it as the third argument, use "
            "--password-stdin, set CAMERA_PASSWORD, or run interactively"
        )
    password = getpass.getpass("Camera password: ")
    if not password:
        raise ValueError("camera password must not be empty")
    return password


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hikvision-yolo-live",
        description=(
            "Connect to a Hikvision camera and start real-time YOLO detection "
            "with OpenVINO iGPU acceleration when available."
        ),
    )
    parser.add_argument("host", metavar="IP", help="camera IP address or hostname")
    parser.add_argument("username", metavar="USERNAME", help="camera username")
    parser.add_argument(
        "password",
        metavar="PASSWORD",
        nargs="?",
        help=(
            "camera password; omit it to use --password-stdin, "
            "CAMERA_PASSWORD, or a hidden interactive prompt"
        ),
    )
    parser.add_argument(
        "--password-stdin",
        action="store_true",
        help="read the camera password from one line on standard input",
    )
    parser.add_argument("--port", type=int, default=554, help="RTSP port (default: 554)")
    parser.add_argument(
        "--channel",
        type=int,
        default=1,
        help="Hikvision camera channel (default: 1)",
    )
    parser.add_argument(
        "--stream",
        choices=("main", "sub"),
        default="sub",
        help="Hikvision stream type (default: sub)",
    )
    parser.add_argument("--rtsp-path", help="override the channel-derived RTSP path")
    parser.add_argument(
        "--transport",
        choices=("tcp", "udp"),
        default="tcp",
        help="RTSP transport (default: tcp)",
    )
    parser.add_argument(
        "--ffmpeg",
        help="FFmpeg executable; auto-detected by default",
    )
    parser.add_argument("--device-id", default="hikvision-yolo-live", help="SDK device identifier")
    parser.add_argument("--width", type=int, default=640, help="capture width (default: 640)")
    parser.add_argument("--height", type=int, default=360, help="capture height (default: 360)")
    parser.add_argument(
        "--model",
        help=(
            "YOLO model path or name; defaults to the local OpenVINO model, "
            f"then {FALLBACK_MODEL}"
        ),
    )
    parser.add_argument(
        "--device",
        help="Ultralytics/OpenVINO device; defaults to xpu when OpenVINO GPU is available",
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
        help="stop after N streaming seconds; 0 runs until q/Esc/Ctrl+C",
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
        help="run without an OpenCV window",
    )
    parser.add_argument("--snapshot", type=Path, help="save the first displayed frame to this path")
    parser.add_argument("--title", default="YOLO Realtime Detection", help="OpenCV window title")
    parser.add_argument("--debug", action="store_true", help="show a full traceback on failure")
    return parser


def _build_run_args(args: argparse.Namespace) -> argparse.Namespace:
    model = _resolve_model(args.model)
    return argparse.Namespace(
        host=args.host,
        port=args.port,
        username=args.username,
        stream=args.stream,
        channel=args.channel,
        rtsp_path=args.rtsp_path,
        transport=args.transport,
        ffmpeg=_resolve_ffmpeg(args.ffmpeg),
        device_id=args.device_id,
        width=args.width,
        height=args.height,
        model=model,
        device=_resolve_device(args.device, model),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        classes=args.classes,
        duration=args.duration,
        timeout_ms=args.timeout_ms,
        no_display=args.no_display,
        snapshot=args.snapshot,
        title=args.title,
        debug=args.debug,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_args = _build_run_args(args)
        _validate_args(parser, run_args)
        password = _resolve_password(args)
        cv2, numpy_module, yolo_class = _load_demo_dependencies()
        summary = run_demo(
            run_args,
            password=password,
            cv2=cv2,
            numpy_module=numpy_module,
            yolo_class=yolo_class,
        )
    except Exception as exc:
        if args.debug:
            raise
        print(f"hikvision-yolo-live: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
