from __future__ import annotations

import os
import threading
import time

from realtime_video_sdk import CameraConfig, Frame, RealtimeVideoSDK


def consume_latest_frame(frame: Frame) -> None:
    # Replace this with model preprocessing/inference. The worker deliberately
    # takes only the latest frame so slow inference never creates a stale queue.
    time.sleep(0.05)
    print(
        f"inferred session={frame.session_id} segment={frame.segment} "
        f"sequence={frame.sequence}"
    )


def main() -> int:
    host = os.environ.get("CAMERA_HOST")
    password = os.environ.get("CAMERA_PASSWORD")
    if not host or password is None:
        raise SystemExit("Set CAMERA_HOST and CAMERA_PASSWORD first")

    sdk = RealtimeVideoSDK()
    sdk.initialize()
    session = sdk.open_session(
        CameraConfig(
            device_id="recognition-camera",
            host=host,
            username=os.environ.get("CAMERA_USERNAME", "admin"),
            password=password,
        )
    )
    stop_worker = threading.Event()

    def worker() -> None:
        while not stop_worker.is_set():
            frame = session.get_latest_frame(250.0)
            if frame is not None:
                consume_latest_frame(frame)

    worker_thread = threading.Thread(target=worker, name="recognition-worker", daemon=True)
    try:
        session.start()
        if not session.wait_until_streaming(10.0):
            raise RuntimeError(session.get_statistics().as_dict())
        worker_thread.start()
        time.sleep(10.0)
    finally:
        stop_worker.set()
        if worker_thread.is_alive():
            worker_thread.join(timeout=2.0)
        print(session.get_statistics().as_dict())
        session.close()
        sdk.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
