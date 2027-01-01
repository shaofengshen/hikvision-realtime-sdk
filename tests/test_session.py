from __future__ import annotations

import sys
import threading
import time
import unittest
from collections import deque
from typing import Callable

from realtime_video_sdk.config import CameraConfig, ReconnectPolicy
from realtime_video_sdk.errors import ErrorCode, StreamState
from realtime_video_sdk.frames import PixelFormat
from realtime_video_sdk.process import FFmpegInfo, ProcessLauncher
from realtime_video_sdk.sdk import RealtimeVideoSDK, SDKOptions


_CHILD_SCRIPT = r"""
import sys
import time

mode = sys.argv[1]
size = int(sys.argv[2])

if mode == "stream":
    frames = int(sys.argv[3])
    delay = float(sys.argv[4])
    hold = float(sys.argv[5])
    payload = bytes((index % 251 for index in range(size)))
    for _ in range(frames):
        sys.stdout.buffer.write(payload)
        sys.stdout.buffer.flush()
        time.sleep(delay)
    if hold > 0:
        time.sleep(hold)
elif mode == "auth":
    sys.stderr.write("method DESCRIBE failed: 401 Unauthorized\n")
    sys.stderr.flush()
    sys.exit(1)
elif mode == "crash":
    payload = bytes((index % 251 for index in range(size)))
    sys.stdout.buffer.write(payload)
    sys.stdout.buffer.flush()
    time.sleep(0.05)
    sys.stderr.write("Connection reset by peer\n")
    sys.stderr.flush()
    sys.exit(1)
elif mode == "nodata":
    time.sleep(30)
else:
    raise SystemExit(2)
"""


class ScriptedLauncher:
    executable = sys.executable

    def __init__(self, scripts: list[dict[str, object]]) -> None:
        self._scripts = deque(scripts)
        self._last = scripts[-1]
        self._runner = ProcessLauncher(sys.executable)
        self.calls = 0
        self.handles: list[object] = []

    def probe_version(
        self,
        min_version: tuple[int, int] | tuple[int, int, int] = (5, 0),
    ) -> FFmpegInfo:
        return FFmpegInfo(sys.executable, "test", (99, 0, 0), "ffmpeg version test")

    def start(
        self,
        args: list[str],
        on_stderr_line: Callable[[str], None] | None = None,
    ) -> object:
        self.calls += 1
        spec = self._scripts.popleft() if len(self._scripts) > 1 else self._last
        child_args = [
            sys.executable,
            "-u",
            "-c",
            _CHILD_SCRIPT,
            str(spec["mode"]),
            str(spec.get("size", 48)),
            str(spec.get("frames", 1)),
            str(spec.get("delay", 0.0)),
            str(spec.get("hold", 0.0)),
        ]
        handle = self._runner.start(child_args, on_stderr_line)
        self.handles.append(handle)
        return handle


def wait_for(predicate: Callable[[], bool], timeout_s: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class SessionTests(unittest.TestCase):
    def make_sdk(self, launcher: ScriptedLauncher) -> RealtimeVideoSDK:
        sdk = RealtimeVideoSDK(
            SDKOptions(ffmpeg_path="scripted", register_atexit=False),
            _launcher_factory=lambda _path: launcher,
        )
        sdk.initialize()
        return sdk

    def make_config(self, **overrides: object) -> CameraConfig:
        values: dict[str, object] = {
            "device_id": "test-camera",
            "host": "127.0.0.1",
            "username": "admin",
            "password": "super-secret-password",
            "width": 4,
            "height": 4,
            "pixel_format": PixelFormat.BGR24,
            "connect_timeout_s": 1.0,
            "no_data_timeout_s": 0.5,
            "stop_grace_s": 0.3,
            "reconnect": ReconnectPolicy(enabled=False),
        }
        values.update(overrides)
        return CameraConfig(**values)  # type: ignore[arg-type]

    def test_streaming_backpressure_and_clean_stop(self) -> None:
        launcher = ScriptedLauncher(
            [{"mode": "stream", "frames": 30, "delay": 0.005, "hold": 5.0}]
        )
        sdk = self.make_sdk(launcher)
        session = sdk.open_session(self.make_config())
        session.start()
        self.assertTrue(session.wait_until_streaming(2.0))

        time.sleep(0.08)
        frame = session.get_latest_frame(500)
        self.assertIsNotNone(frame)
        assert frame is not None
        self.assertEqual(len(frame.pixel_buffer), 48)
        self.assertGreater(frame.sequence, 0)
        stats = session.get_statistics()
        self.assertGreater(stats.dropped_stale_frames, 0)
        self.assertEqual(stats.bytes_read, stats.frames_read * 48)

        session.close()
        sdk.shutdown()
        self.assertEqual(session.get_state(), StreamState.STOPPED)
        for handle in launcher.handles:
            self.assertIsNotNone(handle.poll())

    def test_timeout_does_not_repeat_consumed_frame(self) -> None:
        launcher = ScriptedLauncher(
            [{"mode": "stream", "frames": 1, "delay": 0.0, "hold": 5.0}]
        )
        sdk = self.make_sdk(launcher)
        session = sdk.open_session(self.make_config())
        session.start()
        self.assertIsNotNone(session.get_latest_frame(1000))
        self.assertIsNone(session.get_latest_frame(40))
        self.assertEqual(session.get_state(), StreamState.STREAMING)
        session.close()
        sdk.shutdown()

    def test_authentication_failure_is_permanent_and_redacted(self) -> None:
        launcher = ScriptedLauncher([{"mode": "auth"}])
        sdk = self.make_sdk(launcher)
        session = sdk.open_session(
            self.make_config(
                reconnect=ReconnectPolicy(enabled=True, max_attempts=5, initial_delay_s=0.01)
            )
        )
        session.start()
        self.assertTrue(
            wait_for(lambda: session.get_state() is StreamState.FAILED, 2.0)
        )
        stats = session.get_statistics()
        self.assertEqual(stats.last_error_code, ErrorCode.AUTH_FAILED)
        self.assertEqual(stats.reconnect_attempts, 0)
        self.assertEqual(launcher.calls, 1)
        self.assertNotIn("super-secret-password", stats.last_stderr_summary or "")
        self.assertNotIn("super-secret-password", str(stats.as_dict()))
        session.close()
        sdk.shutdown()

    def test_process_crash_reconnects_and_continues_sequence(self) -> None:
        launcher = ScriptedLauncher(
            [
                {"mode": "crash"},
                {"mode": "stream", "frames": 20, "delay": 0.01, "hold": 5.0},
            ]
        )
        sdk = self.make_sdk(launcher)
        session = sdk.open_session(
            self.make_config(
                reconnect=ReconnectPolicy(
                    enabled=True,
                    max_attempts=3,
                    initial_delay_s=0.01,
                    max_delay_s=0.05,
                    multiplier=2.0,
                    jitter=0.0,
                    stable_reset_s=10.0,
                )
            )
        )
        session.start()
        first = session.get_latest_frame(1500)
        self.assertIsNotNone(first)
        assert first is not None
        self.assertEqual(first.segment, 1)

        self.assertTrue(
            wait_for(
                lambda: session.get_statistics().reconnect_successes >= 1,
                3.0,
            )
        )
        second = session.get_latest_frame(1000)
        self.assertIsNotNone(second)
        assert second is not None
        self.assertEqual(second.segment, 2)
        self.assertGreater(second.sequence, first.sequence)
        stats = session.get_statistics()
        self.assertEqual(stats.reconnect_attempts, 1)
        self.assertEqual(stats.state, StreamState.STREAMING)
        session.close()
        sdk.shutdown()

    def test_connect_watchdog_terminates_silent_process(self) -> None:
        launcher = ScriptedLauncher([{"mode": "nodata"}])
        sdk = self.make_sdk(launcher)
        session = sdk.open_session(
            self.make_config(connect_timeout_s=0.12, no_data_timeout_s=0.2)
        )
        started = time.monotonic()
        session.start()
        self.assertTrue(
            wait_for(lambda: session.get_state() is StreamState.FAILED, 2.0)
        )
        self.assertGreaterEqual(time.monotonic() - started, 0.1)
        self.assertEqual(
            session.get_statistics().last_error_code,
            ErrorCode.CONNECT_TIMEOUT,
        )
        self.assertEqual(launcher.calls, 1)
        self.assertIsNotNone(launcher.handles[0].poll())
        session.close()
        sdk.shutdown()

    def test_reconnect_budget_exhaustion(self) -> None:
        launcher = ScriptedLauncher([{"mode": "crash"}])
        sdk = self.make_sdk(launcher)
        session = sdk.open_session(
            self.make_config(
                reconnect=ReconnectPolicy(
                    enabled=True,
                    max_attempts=2,
                    initial_delay_s=0.005,
                    max_delay_s=0.01,
                    multiplier=1.0,
                    jitter=0.0,
                    stable_reset_s=10.0,
                )
            )
        )
        session.start()
        self.assertTrue(
            wait_for(lambda: session.get_state() is StreamState.FAILED, 4.0)
        )
        stats = session.get_statistics()
        self.assertEqual(stats.last_error_code, ErrorCode.RECONNECT_EXHAUSTED)
        self.assertEqual(stats.reconnect_attempts, 2)
        self.assertEqual(stats.total_failures, 3)
        self.assertEqual(launcher.calls, 3)
        session.close()
        sdk.shutdown()

    def test_sdk_shutdown_closes_all_sessions(self) -> None:
        launcher = ScriptedLauncher(
            [{"mode": "stream", "frames": 10, "delay": 0.01, "hold": 5.0}]
        )
        sdk = self.make_sdk(launcher)
        first = sdk.open_session(self.make_config(device_id="camera-a"))
        second = sdk.open_session(self.make_config(device_id="camera-b"))
        first.start()
        second.start()
        self.assertTrue(first.wait_until_streaming(2.0))
        self.assertTrue(second.wait_until_streaming(2.0))
        sdk.shutdown()
        self.assertEqual(first.get_state(), StreamState.STOPPED)
        self.assertEqual(second.get_state(), StreamState.STOPPED)
        self.assertEqual(sdk.sessions(), ())
        for handle in launcher.handles:
            self.assertIsNotNone(handle.poll())


if __name__ == "__main__":
    unittest.main()
