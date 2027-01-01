from __future__ import annotations

import shutil
import sys
import threading
import unittest

from realtime_video_sdk.errors import ErrorCode, SDKError, classify_ffmpeg_text, redact_text
from realtime_video_sdk.process import ProcessLauncher, probe_ffmpeg


class RedactionAndClassificationTests(unittest.TestCase):
    def test_redacts_rtsp_credentials_and_known_secret(self) -> None:
        text = "Input rtsp://user:p%40ss@example.test/live failed; secret=top-secret"
        redacted = redact_text(text, ("top-secret",))
        self.assertNotIn("p%40ss", redacted)
        self.assertNotIn("top-secret", redacted)
        self.assertIn("rtsp://***:***@example.test", redacted)

    def test_common_ffmpeg_errors_map_to_stable_codes(self) -> None:
        cases = {
            "method DESCRIBE failed: 401 Unauthorized": ErrorCode.AUTH_FAILED,
            "method DESCRIBE failed: 404 Not Found": ErrorCode.STREAM_PATH_NOT_FOUND,
            "Unknown decoder 'hevc'": ErrorCode.UNSUPPORTED_CODEC,
            "Connection refused": ErrorCode.NETWORK_UNREACHABLE,
            "Connection timed out": ErrorCode.CONNECT_TIMEOUT,
            "Option not_a_real_option not found": ErrorCode.FFMPEG_START_FAILED,
        }
        for line, expected in cases.items():
            with self.subTest(line=line):
                self.assertEqual(classify_ffmpeg_text([line]), expected)
        self.assertIsNone(classify_ffmpeg_text(["unrecognized diagnostic"]))


class ProcessTests(unittest.TestCase):
    def test_missing_executable_is_classified(self) -> None:
        with self.assertRaises(SDKError) as raised:
            probe_ffmpeg("definitely-not-an-installed-ffmpeg-binary")
        self.assertEqual(raised.exception.code, ErrorCode.FFMPEG_NOT_FOUND)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is not installed")
    def test_probe_real_ffmpeg(self) -> None:
        info = probe_ffmpeg(shutil.which("ffmpeg") or "ffmpeg")
        self.assertTrue(info.executable)
        self.assertTrue(info.version)
        self.assertIn("ffmpeg", info.first_line.lower())

    def test_async_stderr_pipe_output_and_forced_stop_boundary(self) -> None:
        launcher = ProcessLauncher(sys.executable)
        lines: list[str] = []
        line_seen = threading.Event()

        def on_line(line: str) -> None:
            lines.append(line)
            line_seen.set()

        script = (
            "import sys,time;"
            "sys.stdout.buffer.write(b'abc');sys.stdout.buffer.flush();"
            "sys.stderr.write('diagnostic-line\\n');sys.stderr.flush();"
            "time.sleep(30)"
        )
        handle = launcher.start(
            [sys.executable, "-u", "-c", script],
            on_stderr_line=on_line,
        )
        try:
            self.assertTrue(line_seen.wait(2.0))
            self.assertIn("diagnostic-line", lines)
            self.assertEqual(handle.stdout.read(3), b"abc")
            self.assertIsNone(handle.poll())
            returncode = handle.stop(0.5)
            self.assertIsNotNone(returncode)
            self.assertTrue(handle.join_stderr(1.0))
        finally:
            handle.stop(0.2)
            handle.close()


if __name__ == "__main__":
    unittest.main()

