from __future__ import annotations

import getpass
import os
import time

from realtime_video_sdk import CameraConfig, PixelFormat, RealtimeVideoSDK, StreamType


def main() -> int:
    host = os.environ.get("CAMERA_HOST")
    if not host:
        raise SystemExit("Set CAMERA_HOST first")
    password = os.environ.get("CAMERA_PASSWORD") or getpass.getpass("Camera password: ")

    config = CameraConfig(
        device_id="demo-camera",
        host=host,
        username=os.environ.get("CAMERA_USERNAME", "admin"),
        password=password,
        stream_type=StreamType.SUB,
        width=640,
        height=360,
        pixel_format=PixelFormat.BGR24,
    )
    sdk = RealtimeVideoSDK()
    sdk.initialize()
    session = sdk.open_session(config)
    try:
        session.start()
        if not session.wait_until_streaming(10.0):
            raise RuntimeError(session.get_statistics().as_dict())

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            frame = session.get_latest_frame(1000.0)
            if frame is not None:
                print(
                    f"segment={frame.segment} sequence={frame.sequence} "
                    f"shape={frame.height}x{frame.width} bytes={frame.bytes_per_frame}"
                )
            time.sleep(0.1)
    finally:
        statistics = session.get_statistics()
        session.close()
        sdk.shutdown()
        print(statistics.as_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

