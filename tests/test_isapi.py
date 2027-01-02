from __future__ import annotations

import importlib.util
import types
import unittest
from unittest import mock

from realtime_video_sdk import (
    ErrorCode,
    IsapiSnapshotConfig,
    PixelFormat,
    RealtimeVideoSDK,
    StreamState,
    StreamType,
)
from realtime_video_sdk.errors import SDKError


def _config(**overrides: object) -> IsapiSnapshotConfig:
    values: dict[str, object] = {
        "device_id": "camera-1",
        "host": "192.0.2.100",
        "username": "admin",
        "password": "test-secret",
        "channel": 1,
        "stream_type": StreamType.SUB,
        "poll_fps": 30.0,
        "request_timeout_s": 1.0,
        "stop_timeout_s": 1.0,
    }
    values.update(overrides)
    return IsapiSnapshotConfig(**values)


class IsapiConfigTests(unittest.TestCase):
    def test_stream_paths_and_redaction(self) -> None:
        sub = _config()
        main = _config(stream_type=StreamType.MAIN, channel=2)

        self.assertEqual(sub.url, "http://192.0.2.100:80/ISAPI/Streaming/channels/102/picture")
        self.assertEqual(main.effective_path, "/ISAPI/Streaming/channels/201/picture")
        self.assertNotIn("test-secret", repr(sub))
        self.assertNotIn("test-secret", str(sub.to_dict()))
        self.assertNotIn("admin", sub.url)

    def test_rejects_invalid_polling_and_host_values(self) -> None:
        for overrides in (
            {"poll_fps": 0.0},
            {"poll_fps": float("nan")},
            {"request_timeout_s": -1.0},
            {"host": "bad host"},
            {"channel": 0},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises(SDKError) as raised:
                    _config(**overrides)
                self.assertEqual(raised.exception.code, ErrorCode.CONFIG_INVALID)


@unittest.skipUnless(
    importlib.util.find_spec("numpy") is not None
    and importlib.util.find_spec("cv2") is not None
    and importlib.util.find_spec("requests") is not None,
    "ISAPI optional dependencies are not installed",
)
class IsapiSourceTests(unittest.TestCase):
    @staticmethod
    def _jpeg() -> bytes:
        import cv2
        import numpy

        image = numpy.zeros((6, 8, 3), dtype=numpy.uint8)
        image[:, :, 2] = 200
        ok, encoded = cv2.imencode(".jpg", image)
        if not ok:
            raise RuntimeError("could not encode test image")
        return encoded.tobytes()

    def test_sdk_opens_polls_and_closes_isapi_source(self) -> None:
        response = types.SimpleNamespace(status_code=200, content=self._jpeg())
        sdk = RealtimeVideoSDK()
        with mock.patch("requests.Session.get", return_value=response) as get:
            source = sdk.open_isapi_source(_config())
            self.assertEqual(sdk.isapi_sources(), (source,))

            source.start()
            self.assertTrue(source.wait_until_streaming(timeout_s=2.0))
            frame = source.get_latest_frame(timeout_ms=500.0)

            self.assertIsNotNone(frame)
            assert frame is not None
            self.assertEqual(frame.width, 640)
            self.assertEqual(frame.height, 360)
            self.assertEqual(frame.pixel_format, PixelFormat.BGR24)
            self.assertEqual(frame.bytes_per_frame, 640 * 360 * 3)
            stats = source.get_statistics()
            self.assertEqual(stats.state, StreamState.STREAMING)
            self.assertGreaterEqual(stats.frames_read, 1)
            self.assertGreaterEqual(stats.frames_consumed, 1)
            requested_url = get.call_args.args[0]
            self.assertNotIn("test-secret", requested_url)
            self.assertNotIn("admin", requested_url)

            sdk.shutdown()
            self.assertEqual(sdk.isapi_sources(), ())
            self.assertEqual(source.get_state(), StreamState.STOPPED)

    def test_authentication_failure_is_permanent_and_redacted(self) -> None:
        response = types.SimpleNamespace(status_code=401, content=b"")
        source: object | None = None
        with mock.patch("requests.Session.get", return_value=response):
            sdk = RealtimeVideoSDK()
            source = sdk.open_isapi_source(_config())
            source.start()
            self.assertFalse(source.wait_until_streaming(timeout_s=2.0))
            stats = source.get_statistics()
            self.assertEqual(stats.state, StreamState.FAILED)
            self.assertEqual(stats.last_error_code, ErrorCode.AUTH_FAILED)
            self.assertNotIn("test-secret", str(stats.as_dict()))
            sdk.shutdown()


if __name__ == "__main__":
    unittest.main()
