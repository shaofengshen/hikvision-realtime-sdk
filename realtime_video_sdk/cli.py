from __future__ import annotations

import argparse
import getpass
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Sequence

from .config import (
    CameraConfig,
    ReconnectPolicy,
    RtspTransport,
    StreamType,
)
from .errors import ErrorCode, SDKError, StreamState
from .frames import Frame, PixelFormat
from .sdk import RealtimeVideoSDK, SDKOptions


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="realtime-video-sdk",
        description="Connect to an RTSP camera, consume latest frames, and report statistics.",
    )
    parser.add_argument("--host", required=True, help="Camera/NVR IP address or hostname")
    parser.add_argument("--device-id", default="camera-1")
    parser.add_argument("--display-name", default="")
    parser.add_argument("--username", default="admin")
    parser.add_argument(
        "--password-env",
        default="CAMERA_PASSWORD",
        help="Environment variable containing the password (default: CAMERA_PASSWORD)",
    )
    parser.add_argument("--port", type=int, default=554)
    parser.add_argument("--channel", type=int, default=1)
    parser.add_argument("--stream", choices=("main", "sub"), default="sub")
    parser.add_argument("--rtsp-path", default=None)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument(
        "--pixel-format",
        choices=tuple(item.value for item in PixelFormat),
        default=PixelFormat.BGR24.value,
    )
    parser.add_argument(
        "--transport",
        choices=tuple(item.value for item in RtspTransport),
        default=RtspTransport.TCP.value,
    )
    parser.add_argument("--connect-timeout", type=float, default=10.0)
    parser.add_argument("--no-data-timeout", type=float, default=10.0)
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--frame-timeout-ms", type=float, default=2000.0)
    parser.add_argument(
        "--consumer-delay-ms",
        type=float,
        default=0.0,
        help="Optional artificial inference delay used to verify latest-frame backpressure",
    )
    parser.add_argument("--snapshot", default=None, help="Optional JPEG/PNG output path")
    parser.add_argument("--reconnect-attempts", type=int, default=3)
    parser.add_argument("--no-reconnect", action="store_true")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--log-level", default="warning")
    parser.add_argument("--verbose", action="store_true")
    return parser


def _read_password(env_name: str) -> str:
    value = os.environ.get(env_name)
    if value is not None:
        return value
    if sys.stdin.isatty():
        return getpass.getpass("Camera password: ")
    raise SDKError(
        ErrorCode.CONFIG_INVALID,
        f"Password is unavailable; set environment variable {env_name}",
    )


def _save_snapshot(frame: Frame, destination: Path) -> None:
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Snapshot output requires optional dependencies: numpy and opencv-python"
        ) from exc

    raw = np.frombuffer(frame.pixel_buffer, dtype=np.uint8)
    if frame.pixel_format in (PixelFormat.BGR24, PixelFormat.RGB24):
        image = raw.reshape(frame.height, frame.width, 3)
        if frame.pixel_format is PixelFormat.RGB24:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    elif frame.pixel_format is PixelFormat.NV12:
        image = cv2.cvtColor(
            raw.reshape(frame.height * 3 // 2, frame.width),
            cv2.COLOR_YUV2BGR_NV12,
        )
    else:
        image = cv2.cvtColor(
            raw.reshape(frame.height * 3 // 2, frame.width),
            cv2.COLOR_YUV2BGR_I420,
        )

    if not cv2.imwrite(str(destination), image):
        raise RuntimeError(f"OpenCV could not write snapshot to {destination}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.duration <= 0:
        parser.error("--duration must be positive")
    if args.consumer_delay_ms < 0:
        parser.error("--consumer-delay-ms must be non-negative")

    logging.basicConfig(
        level=(
            logging.DEBUG
            if args.verbose or args.log_level in ("debug", "trace", "verbose")
            else logging.WARNING
        ),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        password = _read_password(args.password_env)
        policy = ReconnectPolicy(
            enabled=not args.no_reconnect,
            max_attempts=max(0, args.reconnect_attempts),
        )
        config = CameraConfig(
            device_id=args.device_id,
            display_name=args.display_name,
            host=args.host,
            username=args.username,
            password=password,
            port=args.port,
            channel=args.channel,
            stream_type=StreamType(args.stream),
            rtsp_path=args.rtsp_path,
            width=args.width,
            height=args.height,
            pixel_format=PixelFormat(args.pixel_format),
            rtsp_transport=RtspTransport(args.transport),
            connect_timeout_s=args.connect_timeout,
            no_data_timeout_s=args.no_data_timeout,
            log_level=args.log_level,
            reconnect=policy,
        )
        sdk = RealtimeVideoSDK(SDKOptions(ffmpeg_path=args.ffmpeg))
        initialized = sdk.initialize()
        session = sdk.open_session(config)
        received = 0
        snapshot_written = False
        snapshot_error: str | None = None
        consumer_started = time.monotonic()
        session.start()
        deadline = consumer_started + args.duration
        try:
            while time.monotonic() < deadline:
                remaining_ms = max(0.0, (deadline - time.monotonic()) * 1000.0)
                frame = session.get_latest_frame(
                    min(max(1.0, args.frame_timeout_ms), remaining_ms)
                )
                if frame is None:
                    if session.get_state() in (StreamState.FAILED, StreamState.STOPPED):
                        break
                    continue
                received += 1
                if args.snapshot and not snapshot_written:
                    try:
                        _save_snapshot(frame, Path(args.snapshot))
                        snapshot_written = True
                    except Exception as exc:
                        snapshot_error = str(exc)
                        args.snapshot = None
                if args.consumer_delay_ms:
                    remaining_s = deadline - time.monotonic()
                    if remaining_s > 0:
                        time.sleep(min(args.consumer_delay_ms / 1000.0, remaining_s))
        except KeyboardInterrupt:
            pass
        statistics = session.get_statistics()
        session.close()
        sdk.shutdown()
        final_state = session.get_state().value
        summary = {
            "ok": received > 0,
            "device_id": config.device_id,
            "redacted_url": config.redacted_url,
            "sdk": initialized.as_dict(),
            "consumer_frames": received,
            "snapshot_written": snapshot_written,
            "snapshot_error": snapshot_error,
            "final_state": final_state,
            "statistics": statistics.as_dict(),
        }
        print(json.dumps(summary, ensure_ascii=True, indent=2))
        return 0 if received > 0 else 1
    except SDKError as exc:
        print(
            json.dumps(
                {"ok": False, "error": exc.as_info().as_dict()},
                ensure_ascii=True,
                indent=2,
            )
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

