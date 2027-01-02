from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import apps.camera_batch_yolo as camera_batch_yolo
from apps.camera_batch_yolo import (
    CameraOutcome,
    CameraRecord,
    _outcome_as_dict,
    _safe_error,
    _safe_error_many,
    build_parser,
    format_image_size,
    load_cameras,
    parse_image_size,
    parse_stream_resolution,
    resolve_default_model,
    snapshot_url,
    sorted_for_report,
    summarize,
    suppress_overlapping_boxes,
    write_excel_report,
)


def _write_settings(path: Path, cameras: list[dict[str, object]]) -> None:
    path.write_text(
        json.dumps({"cameras": cameras}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


class CameraSettingsTests(unittest.TestCase):
    def test_loads_independent_credentials_and_respects_enabled_flag(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "camera-settings.json"
            _write_settings(
                path,
                [
                    {
                        "ip": "192.0.2.10",
                        "name": "东门",
                        "username": "operator-a",
                        "password": "secret-a",
                        "enabled": True,
                    },
                    {
                        "ip": "192.0.2.11",
                        "name": "车间",
                        "username": "shared-name",
                        "password": "same-secret",
                        "enabled": True,
                    },
                    {
                        "ip": "192.0.2.12",
                        "name": "停用设备",
                        "username": "shared-name",
                        "password": "same-secret",
                        "enabled": False,
                    },
                ],
            )
            inventory = load_cameras(path)
            filtered = load_cameras(path, only_ips={"192.0.2.11"})
            limited = load_cameras(path, limit=1)

        self.assertEqual(inventory.total_records, 3)
        self.assertEqual(inventory.enabled_records, 2)
        self.assertEqual(inventory.disabled_records, 1)
        self.assertEqual(
            [item.ip for item in inventory.cameras],
            ["192.0.2.10", "192.0.2.11"],
        )
        self.assertEqual(inventory.cameras[0].username, "operator-a")
        self.assertEqual(inventory.cameras[0].password, "secret-a")
        self.assertEqual([item.ip for item in filtered.cameras], ["192.0.2.11"])
        self.assertEqual([item.ip for item in limited.cameras], ["192.0.2.10"])

    def test_requires_credentials_on_every_record_without_defaults(self) -> None:
        cases = [
            (
                [{"ip": "192.0.2.10", "username": "camera-user"}],
                "缺少必填字段：password",
            ),
            (
                [{"ip": "192.0.2.10", "username": "camera-user", "password": ""}],
                "password 不能为空",
            ),
            (
                [{"ip": "192.0.2.10", "password": "secret"}],
                "缺少必填字段：username",
            ),
        ]
        for cameras, expected in cases:
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "camera-settings.json"
                _write_settings(path, cameras)
                with self.assertRaisesRegex(ValueError, expected):
                    load_cameras(path)

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "camera-settings.json"
            payload = {
                "defaults": {"username": "camera-user", "password": "shared"},
                "cameras": [
                    {
                        "ip": "192.0.2.10",
                        "username": "camera-user",
                        "password": "secret",
                    }
                ],
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "只支持 cameras 数组"):
                load_cameras(path)

    def test_rejects_duplicate_ip_and_unknown_record_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "camera-settings.json"
            _write_settings(
                path,
                [
                    {
                        "ip": "192.0.2.10",
                        "username": "camera-user",
                        "password": "secret",
                    },
                    {
                        "ip": "192.0.2.10",
                        "username": "camera-user",
                        "password": "secret",
                    },
                ],
            )
            with self.assertRaisesRegex(ValueError, "重复 IP"):
                load_cameras(path)

            _write_settings(
                path,
                [
                    {
                        "ip": "192.0.2.10",
                        "username": "camera-user",
                        "password": "secret",
                        "password_default": "not-allowed",
                    }
                ],
            )
            with self.assertRaisesRegex(ValueError, "不支持的字段"):
                load_cameras(path)

    def test_passwords_are_redacted_from_errors_and_repr(self) -> None:
        camera = CameraRecord(1, "192.0.2.10", "东门", "operator", "top-secret-123")
        error = RuntimeError("failed with top-secret-123 and other-secret-456")

        self.assertNotIn("top-secret-123", repr(camera))
        self.assertEqual(
            _safe_error_many(error, ["top-secret-123", "other-secret-456"]),
            "failed with *** and ***",
        )
        self.assertNotIn(
            "top-secret-123",
            _safe_error(RuntimeError("bad top-secret-123"), "top-secret-123"),
        )


class ConfigurationTests(unittest.TestCase):
    def test_parser_defaults_favor_fewer_static_false_positives(self) -> None:
        args = build_parser().parse_args([])
        self.assertEqual(args.conf, 0.40)
        self.assertEqual(args.iou, 0.50)
        self.assertEqual(args.channel_id, "101")
        self.assertEqual(args.capture_mode, "auto")
        self.assertEqual(args.workers, 6)
        self.assertEqual(args.jpeg_quality, 95)
        self.assertEqual(args.imgsz, (736, 1280))
        self.assertEqual(args.config, camera_batch_yolo.DEFAULT_CONFIG_FILE)
        self.assertFalse(hasattr(args, "excel"))
        self.assertFalse(hasattr(args, "env_file"))
        self.assertEqual(format_image_size(args.imgsz), "1280×736")

    def test_parse_image_size_supports_square_and_rectangular_inputs(self) -> None:
        self.assertEqual(parse_image_size("640"), (640, 640))
        self.assertEqual(parse_image_size("1280x736"), (736, 1280))
        self.assertEqual(parse_image_size("960*544"), (544, 960))
        with self.assertRaises(Exception):
            parse_image_size("1280x")

    def test_parse_stream_resolution_uses_requested_channel(self) -> None:
        xml = b'''<StreamingChannelList>
          <StreamingChannel><id>101</id><Video>
            <videoResolutionWidth>2560</videoResolutionWidth>
            <videoResolutionHeight>1440</videoResolutionHeight>
          </Video></StreamingChannel>
          <StreamingChannel><id>102</id><Video>
            <videoResolutionWidth>640</videoResolutionWidth>
            <videoResolutionHeight>360</videoResolutionHeight>
          </Video></StreamingChannel>
        </StreamingChannelList>'''
        self.assertEqual(parse_stream_resolution(xml, "101"), (2560, 1440))
        self.assertEqual(parse_stream_resolution(xml, "102"), (640, 360))
        with self.assertRaises(RuntimeError):
            parse_stream_resolution(xml, "999")

    def test_default_model_prefers_yolo26x_openvino_and_falls_back_to_pt(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with mock.patch.object(camera_batch_yolo, "REPO_ROOT", root):
                self.assertEqual(resolve_default_model(), Path("yolo26x.pt"))
                (root / "yolo26x.pt").write_bytes(b"model")
                self.assertEqual(resolve_default_model(), root / "yolo26x.pt")
                (root / "yolo26x_openvino_model").mkdir()
                self.assertEqual(
                    resolve_default_model(), root / "yolo26x_openvino_model"
                )

    def test_snapshot_url_omits_default_http_port(self) -> None:
        self.assertEqual(
            snapshot_url("192.0.2.10", "101"),
            "http://192.0.2.10/ISAPI/Streaming/channels/101/picture",
        )
        self.assertEqual(
            snapshot_url("192.0.2.10", "101", scheme="https", port=8443),
            "https://192.0.2.10:8443/ISAPI/Streaming/channels/101/picture",
        )

class SummaryTests(unittest.TestCase):
    def _camera(self, ip: str) -> CameraRecord:
        return CameraRecord(1, ip, "测试位置", "operator", "top-secret-123")

    def test_summary_keeps_failures_separate_from_zero(self) -> None:
        person = CameraOutcome(
            camera=self._camera("192.0.2.10"),
            capture_status="captured",
            inference_status="completed",
            people_count=2,
        )
        empty = CameraOutcome(
            camera=self._camera("192.0.2.11"),
            capture_status="captured",
            inference_status="completed",
            people_count=0,
        )
        failed = CameraOutcome(
            camera=self._camera("192.0.2.12"),
            capture_status="failed",
            error="timeout",
        )
        summary = summarize([empty, failed, person])

        self.assertEqual(summary["selected_cameras"], 3)
        self.assertEqual(summary["capture_success"], 2)
        self.assertEqual(summary["capture_failed"], 1)
        self.assertEqual(summary["inference_success"], 2)
        self.assertEqual(summary["cameras_with_people"], 1)
        self.assertEqual(summary["cameras_without_people"], 1)
        self.assertEqual(summary["total_visible_people"], 2)
        self.assertEqual(failed.result_status, "capture_failed")
        self.assertIsNone(failed.has_person)
        self.assertEqual(sorted_for_report([empty, failed, person])[0].people_count, 2)

    def test_excel_report_shows_person_confidence(self) -> None:
        from openpyxl import load_workbook

        person = CameraOutcome(
            camera=self._camera("192.0.2.10"),
            capture_status="captured",
            inference_status="completed",
            people_count=1,
            detections=[{"confidence": 0.8123}],
            captured_at="2027-01-02T10:00:00+08:00",
        )
        metadata = {
            "started_at": "a",
            "finished_at": "b",
            "elapsed_s": 1.0,
            "source_config": "camera-settings.json",
            "configured_cameras": 1,
            "enabled_cameras": 1,
            "disabled_cameras": 0,
            "model": "model",
            "device": "cpu",
            "imgsz": 640,
            "confidence": 0.4,
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "result.xlsx"
            write_excel_report(
                path,
                metadata=metadata,
                summary=summarize([person]),
                outcomes=[person],
            )
            workbook = load_workbook(path, read_only=True, data_only=True)
            try:
                rows = list(workbook["摄像头结果"].iter_rows(values_only=True))
            finally:
                workbook.close()

        self.assertEqual(rows[0][9], "人体置信度")
        self.assertEqual(rows[1][9], "0.81")
        serialized = json.dumps(_outcome_as_dict(person), ensure_ascii=False)
        self.assertNotIn("operator", serialized)
        self.assertNotIn("top-secret-123", serialized)

    def test_overlapping_person_boxes_are_counted_once(self) -> None:
        boxes = [
            [146.5, 0.8, 209.4, 183.2],
            [147.0, 0.9, 231.0, 183.0],
            [300.0, 20.0, 360.0, 190.0],
        ]
        scores = [0.6401, 0.4231, 0.7777]
        classes = [0, 0, 0]
        kept = suppress_overlapping_boxes(boxes, scores, classes, 0.50)

        self.assertEqual(len(kept), 2)
        self.assertEqual([item[1] for item in kept], [0.7777, 0.6401])


if __name__ == "__main__":
    unittest.main()
