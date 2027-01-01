from __future__ import annotations

import unittest
from urllib.parse import unquote, urlsplit

from realtime_video_sdk.config import (
    CameraConfig,
    ReconnectPolicy,
    RtspTransport,
    RtspUriBuilder,
    StreamType,
)
from realtime_video_sdk.errors import ErrorCode, SDKError
from realtime_video_sdk.frames import PixelFormat


def make_config(**overrides: object) -> CameraConfig:
    values: dict[str, object] = {
        "device_id": "camera-1",
        "host": "192.0.2.10",
        "username": "admin",
        "password": "secret",
    }
    values.update(overrides)
    return CameraConfig(**values)  # type: ignore[arg-type]


class CameraConfigTests(unittest.TestCase):
    def test_url_encodes_special_userinfo_and_redacts_display(self) -> None:
        username = "us@:/?#% 名"
        password = "p@:/?#% 密"
        config = make_config(
            username=username,
            password=password,
            rtsp_path="/Streaming/Channels/101?transport=tcp",
        )
        url = RtspUriBuilder(config).build()
        parts = urlsplit(url)

        self.assertEqual(parts.scheme, "rtsp")
        self.assertEqual(unquote(parts.username or ""), username)
        self.assertEqual(unquote(parts.password or ""), password)
        self.assertEqual(parts.hostname, "192.0.2.10")
        self.assertEqual(parts.port, 554)
        self.assertEqual(parts.path, "/Streaming/Channels/101")
        self.assertEqual(parts.query, "transport=tcp")

        redacted = config.redacted_url
        self.assertNotIn(username, redacted)
        self.assertNotIn(password, redacted)
        self.assertIn("rtsp://***:***@192.0.2.10:554/", redacted)
        self.assertNotIn(password, repr(config))
        self.assertNotIn(password, str(config.to_dict()))

    def test_ipv6_and_default_channel_paths(self) -> None:
        config = make_config(
            host="2001:db8::1",
            channel=2,
            stream_type=StreamType.MAIN,
        )
        self.assertEqual(config.effective_rtsp_path, "/Streaming/Channels/201")
        self.assertIn("[2001:db8::1]:554/", config.url)
        parts = urlsplit(config.url)
        self.assertEqual(parts.hostname, "2001:db8::1")

        sub = make_config(stream_type=StreamType.SUB)
        self.assertEqual(sub.effective_rtsp_path, "/Streaming/Channels/102")

    def test_frame_format_rules(self) -> None:
        bgr = make_config(width=640, height=360, pixel_format=PixelFormat.BGR24)
        nv12 = make_config(width=640, height=360, pixel_format=PixelFormat.NV12)
        yuv = make_config(width=640, height=360, pixel_format=PixelFormat.YUV420P)
        self.assertEqual(bgr.bytes_per_frame, 640 * 360 * 3)
        self.assertEqual(nv12.bytes_per_frame, 640 * 360 * 3 // 2)
        self.assertEqual(yuv.bytes_per_frame, nv12.bytes_per_frame)

        with self.assertRaises(SDKError) as raised:
            make_config(width=641, height=360, pixel_format=PixelFormat.NV12)
        self.assertEqual(raised.exception.code, ErrorCode.CONFIG_INVALID)

    def test_rejects_unsafe_or_invalid_values(self) -> None:
        invalid_cases = (
            {"host": "host/path"},
            {"host": "user@host"},
            {"host": "host name"},
            {"port": 0},
            {"port": "554"},
            {"channel": 0},
            {"rtsp_path": "relative/path"},
            {"rtsp_path": "/bad#fragment"},
            {"password": "line\nbreak"},
            {"pixel_format": "not-a-format"},
            {"log_level": "loud"},
            {"extra_input_options": {"i": "/etc/passwd"}},
            {"extra_input_options": {"probesize": "5M;calc"}},
            {"extra_input_options": {"threads": True}},
        )
        for overrides in invalid_cases:
            with self.subTest(overrides=overrides):
                with self.assertRaises(SDKError) as raised:
                    make_config(**overrides)
                self.assertEqual(raised.exception.code, ErrorCode.CONFIG_INVALID)

    def test_allowlisted_extra_options_are_normalized(self) -> None:
        config = make_config(
            extra_input_options={"-probesize": "5M", "rtsp_flags": "prefer_tcp"}
        )
        self.assertEqual(
            dict(config.extra_input_options),
            {"probesize": "5M", "rtsp_flags": "prefer_tcp"},
        )

    def test_reconnect_policy_validation_and_delay(self) -> None:
        policy = ReconnectPolicy(
            max_attempts=4,
            initial_delay_s=0.5,
            max_delay_s=8.0,
            multiplier=2.0,
            jitter=0.0,
        )
        self.assertEqual(policy.delay_for(1, 1.0), 0.5)
        self.assertEqual(policy.delay_for(2, 1.0), 1.0)
        self.assertEqual(policy.delay_for(10, 1.0), 8.0)
        with self.assertRaises(SDKError):
            ReconnectPolicy(max_attempts=-1)
        with self.assertRaises(SDKError):
            ReconnectPolicy(jitter=1.5)


if __name__ == "__main__":
    unittest.main()

