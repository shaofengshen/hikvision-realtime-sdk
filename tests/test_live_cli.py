from __future__ import annotations

import io
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from realtime_video_sdk import live_cli
from realtime_video_sdk.live_cli import (
    _build_run_args,
    _resolve_device,
    _resolve_ffmpeg,
    _resolve_model,
    _resolve_password,
    build_parser,
)


class LiveCliParserTests(unittest.TestCase):
    def test_minimal_command_accepts_ip_username_and_password(self) -> None:
        args = build_parser().parse_args(["192.0.2.10", "admin", "example-secret"])

        self.assertEqual(args.host, "192.0.2.10")
        self.assertEqual(args.username, "admin")
        self.assertEqual(args.password, "example-secret")
        self.assertEqual(args.stream, "sub")
        self.assertEqual(args.imgsz, 640)
        self.assertFalse(args.no_display)
        self.assertEqual(args.duration, 0.0)

    def test_password_can_be_read_from_standard_input(self) -> None:
        args = build_parser().parse_args(
            ["192.0.2.10", "admin", "--password-stdin"]
        )
        self.assertIsNone(args.password)
        self.assertTrue(args.password_stdin)

    @mock.patch("realtime_video_sdk.live_cli._resolve_ffmpeg", return_value="ffmpeg.exe")
    @mock.patch("realtime_video_sdk.live_cli._resolve_device", return_value="xpu")
    @mock.patch("realtime_video_sdk.live_cli._resolve_model", return_value="model-dir")
    def test_run_arguments_apply_resolved_defaults(
        self,
        _model: mock.Mock,
        _device: mock.Mock,
        _ffmpeg: mock.Mock,
    ) -> None:
        parsed = build_parser().parse_args(
            ["192.0.2.10", "admin", "example-secret", "--duration", "1"]
        )
        run_args = _build_run_args(parsed)

        self.assertEqual(run_args.model, "model-dir")
        self.assertEqual(run_args.device, "xpu")
        self.assertEqual(run_args.ffmpeg, "ffmpeg.exe")
        self.assertEqual(run_args.host, "192.0.2.10")
        self.assertEqual(run_args.username, "admin")
        self.assertFalse(hasattr(run_args, "password"))


class PasswordResolutionTests(unittest.TestCase):
    def test_explicit_password_takes_precedence_over_environment(self) -> None:
        args = types.SimpleNamespace(password="from-argument", password_stdin=False)
        with mock.patch.dict(os.environ, {"CAMERA_PASSWORD": "from-environment"}):
            self.assertEqual(_resolve_password(args), "from-argument")

    def test_password_stdin_reads_only_one_line(self) -> None:
        args = types.SimpleNamespace(password=None, password_stdin=True)
        with mock.patch.object(sys, "stdin", io.StringIO("from-stdin\r\nignored\n")):
            self.assertEqual(_resolve_password(args), "from-stdin")

    def test_environment_password_is_used_when_argument_is_omitted(self) -> None:
        args = types.SimpleNamespace(password=None, password_stdin=False)
        with mock.patch.dict(os.environ, {"CAMERA_PASSWORD": "from-environment"}):
            self.assertEqual(_resolve_password(args), "from-environment")

    def test_missing_noninteractive_password_has_actionable_error(self) -> None:
        class NonInteractiveInput:
            @staticmethod
            def isatty() -> bool:
                return False

        args = types.SimpleNamespace(password=None, password_stdin=False)
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
            sys, "stdin", NonInteractiveInput()
        ):
            with self.assertRaisesRegex(ValueError, "--password-stdin"):
                _resolve_password(args)

    def test_argument_and_stdin_cannot_be_combined(self) -> None:
        args = types.SimpleNamespace(password="from-argument", password_stdin=True)
        with self.assertRaisesRegex(ValueError, "either"):
            _resolve_password(args)


class DefaultResolutionTests(unittest.TestCase):
    def test_openvino_model_prefers_available_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model"
            model.mkdir()
            (model / "model.xml").write_text("<net/>", encoding="utf-8")
            core = mock.Mock()
            core.available_devices = ["CPU", "GPU.0"]
            fake_openvino = types.SimpleNamespace(Core=mock.Mock(return_value=core))
            with mock.patch.dict(sys.modules, {"openvino": fake_openvino}):
                self.assertEqual(_resolve_device(None, str(model)), "xpu")

    def test_openvino_model_falls_back_to_cpu_without_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model"
            model.mkdir()
            (model / "model.xml").write_text("<net/>", encoding="utf-8")
            core = mock.Mock()
            core.available_devices = ["CPU"]
            fake_openvino = types.SimpleNamespace(Core=mock.Mock(return_value=core))
            with mock.patch.dict(sys.modules, {"openvino": fake_openvino}):
                self.assertEqual(_resolve_device(None, str(model)), "cpu")

    def test_pytorch_model_uses_cpu_without_querying_openvino(self) -> None:
        self.assertEqual(_resolve_device(None, "yolo11s.pt"), "cpu")
        self.assertEqual(_resolve_device("xpu", "yolo11s.pt"), "xpu")

    def test_explicit_and_environment_model_values_are_respected(self) -> None:
        self.assertEqual(_resolve_model("explicit-model"), "explicit-model")
        with mock.patch.dict(os.environ, {"YOLO_MODEL": "environment-model"}):
            self.assertEqual(_resolve_model(None), "environment-model")

    def test_ffmpeg_prefers_explicit_value_then_environment_then_path(self) -> None:
        self.assertEqual(_resolve_ffmpeg("explicit-ffmpeg"), "explicit-ffmpeg")
        with mock.patch.dict(os.environ, {"FFMPEG_BIN": "environment-ffmpeg"}):
            self.assertEqual(_resolve_ffmpeg(None), "environment-ffmpeg")
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch(
            "realtime_video_sdk.live_cli.shutil.which", return_value="path-ffmpeg"
        ):
            self.assertEqual(_resolve_ffmpeg(None), "path-ffmpeg")


if __name__ == "__main__":
    unittest.main()
