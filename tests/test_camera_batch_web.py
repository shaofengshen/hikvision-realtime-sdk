from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

import apps.camera_batch_yolo as camera_batch_yolo
from apps.camera_batch_web import (
    REQUEST_HEADER,
    REQUEST_HEADER_VALUE,
    BatchRunManager,
    _image_token,
    build_gallery_payload,
    build_parser,
    create_app,
)
from apps.camera_batch_yolo import (
    YoloDetectorCache,
    YoloDetectorConfig,
)


def _write_result(run_dir: Path) -> None:
    annotated_dir = run_dir / "annotated"
    annotated_dir.mkdir(parents=True)
    (annotated_dir / "192.0.2.10_101.jpg").write_bytes(
        b"\xff\xd8person-image\xff\xd9"
    )
    (annotated_dir / "192.0.2.11_101.jpg").write_bytes(
        b"\xff\xd8empty-image\xff\xd9"
    )
    payload = {
        "metadata": {
            "started_at": "2027-01-02T10:00:00+08:00",
            "finished_at": "2027-01-02T10:03:00+08:00",
            "elapsed_s": 180.0,
            "capture_elapsed_s": 40.0,
            "inference_elapsed_s": 140.0,
            "source_config": "C:/private/camera-settings.json",
            "model": "C:/private/model",
            "imgsz": "1280×736",
            "confidence": 0.4,
            "capture_mode": "auto",
            "internal_password": "camera-password",
        },
        "summary": {
            "selected_cameras": 3,
            "capture_success": 2,
            "highres_capture": 1,
            "isapi_capture": 1,
            "capture_failed": 1,
            "inference_success": 2,
            "inference_failed": 0,
            "cameras_with_people": 1,
            "cameras_without_people": 1,
            "total_visible_people": 2,
        },
        "cameras": [
            {
                "ip": "192.0.2.10",
                "name": "东门",
                "username": "camera-user",
                "password": "camera-password",
                "result_status": "has_person",
                "people_count": 2,
                "annotated_path": "annotated/192.0.2.10_101.jpg",
                "captured_at": "2027-01-02T10:00:10+08:00",
                "image_width": 2560,
                "image_height": 1440,
                "detections": [
                    {"confidence": 0.82, "bbox": [1, 2, 3, 4]},
                    {"confidence": 0.42, "bbox": [5, 6, 7, 8]},
                ],
            },
            {
                "ip": "192.0.2.11",
                "name": "仓库",
                "result_status": "no_person",
                "people_count": 0,
                "annotated_path": "annotated/192.0.2.11_101.jpg",
                "detections": [],
            },
            {
                "ip": "192.0.2.12",
                "name": "车间",
                "result_status": "capture_failed",
                "people_count": None,
                "error": "timeout",
            },
        ],
    }
    (run_dir / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


class FakeRunner:
    def __init__(self, *, block: bool = False) -> None:
        self.block = block
        self.entered = threading.Event()
        self.release = threading.Event()
        if not block:
            self.release.set()
        self.calls: list[dict[str, object]] = []

    def __call__(self, args, **kwargs):
        self.calls.append(dict(kwargs))
        progress = kwargs["progress"]
        run_dir = Path(kwargs["run_directory"])
        progress(
            {
                "phase": "capturing",
                "completed": 0,
                "total": 3,
                "capture_success": 0,
                "capture_failed": 0,
            }
        )
        if self.block:
            self.entered.set()
            if not self.release.wait(timeout=5):
                raise TimeoutError("test runner was not released")
        progress(
            {
                "phase": "capturing",
                "completed": 3,
                "total": 3,
                "capture_success": 2,
                "capture_failed": 1,
            }
        )
        progress(
            {
                "phase": "inferencing",
                "completed": 2,
                "total": 2,
                "cameras_with_people": 1,
                "total_visible_people": 2,
            }
        )
        _write_result(run_dir)
        return run_dir


class DetectorCacheTests(unittest.TestCase):
    def test_reuses_model_for_matching_config_and_rebuilds_for_changes(self) -> None:
        created: list[object] = []

        class StubDetector:
            def __init__(self, config: YoloDetectorConfig) -> None:
                self.config = config
                created.append(self)

        with tempfile.TemporaryDirectory() as temporary:
            model_path = Path(temporary) / "model"
            first_config = YoloDetectorConfig(
                model_path=model_path,
                device="auto",
                imgsz=(736, 1280),
                confidence=0.4,
                iou=0.5,
                max_det=100,
                class_id=0,
            )
            equivalent_config = YoloDetectorConfig(
                model_path=model_path,
                device="auto",
                imgsz=(736, 1280),
                confidence=0.4,
                iou=0.5,
                max_det=100,
                class_id=0,
            )
            changed_config = YoloDetectorConfig(
                model_path=model_path,
                device="cpu",
                imgsz=(736, 1280),
                confidence=0.4,
                iou=0.5,
                max_det=100,
                class_id=0,
            )
            with mock.patch.object(
                camera_batch_yolo, "YoloDetector", StubDetector
            ):
                cache = YoloDetectorCache()
                first = cache.get_or_create(first_config)
                second = cache.get_or_create(equivalent_config)
                changed = cache.get_or_create(changed_config)

        self.assertIs(first, second)
        self.assertIsNot(changed, second)
        self.assertEqual(len(created), 2)


class GalleryTests(unittest.TestCase):
    def test_gallery_contains_only_people_and_no_internal_network_data(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            _write_result(run_dir)
            payload = build_gallery_payload(run_dir)

        serialized = json.dumps(payload, ensure_ascii=False)
        self.assertEqual([item["name"] for item in payload["people"]], ["东门"])
        self.assertEqual(payload["people"][0]["people_count"], 2)
        self.assertTrue(payload["people"][0]["low_confidence"])
        self.assertEqual(payload["elapsed_s"], 180.0)
        self.assertEqual(payload["finished_at"], "2027-01-02T10:03:00+08:00")
        self.assertNotIn("192.0.2.10", serialized)
        self.assertNotIn("camera-user", serialized)
        self.assertNotIn("camera-password", serialized)
        self.assertNotIn("private", serialized)
        self.assertNotIn("192.0.2.10_101.jpg", serialized)


class WebApiTests(unittest.TestCase):
    def test_parser_binds_to_loopback_without_changing_camera_isapi_port(self) -> None:
        args = build_parser().parse_args([])

        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.server_port, 8000)
        self.assertEqual(args.port, 80)

    def _args(self, output_root: Path):
        return build_parser().parse_args(
            [
                "--output-root",
                str(output_root),
                "--host",
                "127.0.0.1",
                "--server-port",
                "8000",
            ]
        )

    def _wait_for_status(
        self, client: TestClient, run_id: str, expected: set[str]
    ) -> dict[str, object]:
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            response = client.get(f"/api/runs/{run_id}")
            self.assertEqual(response.status_code, 200)
            payload = response.json()
            if payload["status"] in expected:
                return payload
            time.sleep(0.01)
        self.fail(f"run {run_id} did not reach {expected}")

    def _start(self, client: TestClient):
        return client.post(
            "/api/runs", headers={REQUEST_HEADER: REQUEST_HEADER_VALUE}
        )

    def test_click_completes_and_publishes_only_annotated_people_images(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_root = Path(temporary) / "runs"
            args = self._args(output_root)
            runner = FakeRunner()
            app = create_app(manager=BatchRunManager(args, runner=runner))
            with TestClient(app) as client:
                started = self._start(client)
                self.assertEqual(started.status_code, 202)
                run_id = started.json()["run_id"]
                completed = self._wait_for_status(client, run_id, {"completed"})

                serialized = json.dumps(completed, ensure_ascii=False)
                self.assertEqual(len(completed["people"]), 1)
                self.assertIn("东门", serialized)
                self.assertNotIn("192.0.2.10", serialized)
                self.assertNotIn("camera-user", serialized)
                self.assertNotIn("camera-password", serialized)
                self.assertNotIn("private", serialized)

                image = client.get(completed["people"][0]["image_url"])
                self.assertEqual(image.status_code, 200)
                self.assertEqual(image.headers["content-type"], "image/jpeg")
                self.assertEqual(image.content, b"\xff\xd8person-image\xff\xd9")

                empty_token = _image_token(run_id, "192.0.2.11_101.jpg")
                empty = client.get(f"/api/runs/{run_id}/images/{empty_token}")
                self.assertEqual(empty.status_code, 404)
                raw_report = client.get(
                    f"/api/runs/{run_id}/images/not-a-token"
                )
                self.assertEqual(raw_report.status_code, 404)

                latest = client.get("/api/latest")
                self.assertEqual(latest.status_code, 200)
                self.assertEqual(latest.json()["run"]["run_id"], run_id)

                index = client.get("/")
                self.assertEqual(index.status_code, 200)
                self.assertIn("摄像头人数巡检", index.text)
                self.assertIn("frame-ancestors 'none'", index.headers["content-security-policy"])
                self.assertIn("no-store", index.headers["cache-control"])

    def test_repeated_click_creates_new_run_and_reuses_detector_cache(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_root = Path(temporary) / "runs"
            args = self._args(output_root)
            runner = FakeRunner()
            app = create_app(manager=BatchRunManager(args, runner=runner))
            with TestClient(app) as client:
                first = self._start(client).json()["run_id"]
                self._wait_for_status(client, first, {"completed"})
                second = self._start(client).json()["run_id"]
                self._wait_for_status(client, second, {"completed"})

            self.assertNotEqual(first, second)
            self.assertEqual(len(runner.calls), 2)
            self.assertIs(runner.calls[0]["detector_cache"], runner.calls[1]["detector_cache"])
            self.assertTrue((output_root / first / "results.json").is_file())
            self.assertTrue((output_root / second / "results.json").is_file())

    def test_duplicate_click_returns_active_run_without_starting_another_job(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            args = self._args(Path(temporary) / "runs")
            runner = FakeRunner(block=True)
            app = create_app(manager=BatchRunManager(args, runner=runner))
            with TestClient(app) as client:
                first = self._start(client)
                self.assertEqual(first.status_code, 202)
                self.assertTrue(runner.entered.wait(timeout=2))
                second = self._start(client)
                self.assertEqual(second.status_code, 409)
                self.assertEqual(second.json()["run_id"], first.json()["run_id"])
                runner.release.set()
                self._wait_for_status(
                    client, first.json()["run_id"], {"completed"}
                )

            self.assertEqual(len(runner.calls), 1)

    def test_missing_action_header_does_not_start_a_job(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            args = self._args(Path(temporary) / "runs")
            runner = FakeRunner()
            app = create_app(manager=BatchRunManager(args, runner=runner))
            with TestClient(app) as client:
                response = client.post("/api/runs")

            self.assertEqual(response.status_code, 403)
            self.assertEqual(runner.calls, [])

    def test_failure_message_is_redacted_and_previous_result_stays_latest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_root = Path(temporary) / "runs"
            args = self._args(output_root)

            class SwitchRunner:
                def __init__(self) -> None:
                    self.fail = False

                def __call__(self, args, **kwargs):
                    if self.fail:
                        kwargs["collected_passwords"].append("top-secret-password")
                        raise RuntimeError("failed top-secret-password")
                    run_dir = Path(kwargs["run_directory"])
                    _write_result(run_dir)
                    return run_dir

            runner = SwitchRunner()
            app = create_app(manager=BatchRunManager(args, runner=runner))
            with TestClient(app) as client:
                first = self._start(client).json()["run_id"]
                self._wait_for_status(client, first, {"completed"})
                runner.fail = True
                second = self._start(client).json()["run_id"]
                failed = self._wait_for_status(client, second, {"failed"})
                self.assertNotIn("top-secret-password", json.dumps(failed))
                self.assertIn("***", failed["error"])

                latest = client.get("/api/latest").json()["run"]
                self.assertEqual(latest["run_id"], first)

    def test_completed_history_can_be_loaded_after_server_restart(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_root = Path(temporary) / "runs"
            args = self._args(output_root)
            first_app = create_app(
                manager=BatchRunManager(args, runner=FakeRunner())
            )
            with TestClient(first_app) as client:
                run_id = self._start(client).json()["run_id"]
                self._wait_for_status(client, run_id, {"completed"})

            restarted_app = create_app(
                manager=BatchRunManager(args, runner=FakeRunner())
            )
            with TestClient(restarted_app) as client:
                latest = client.get("/api/latest").json()["run"]
                self.assertEqual(latest["run_id"], run_id)
                image = client.get(latest["people"][0]["image_url"])
                self.assertEqual(image.status_code, 200)


if __name__ == "__main__":
    unittest.main()
