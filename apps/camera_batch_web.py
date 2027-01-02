from __future__ import annotations

import argparse
import copy
import hashlib
import hmac
import json
import math
import re
import secrets
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Sequence
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

from apps.camera_batch_web_assets import APP_CSS, APP_JS, INDEX_HTML
from apps.camera_batch_yolo import (
    DEFAULT_CONFIG_FILE,
    DEFAULT_OUTPUT_ROOT,
    LOW_CONFIDENCE_REVIEW,
    YoloDetectorCache,
    _safe_error_many,
    _validate_args,
    build_parser as build_batch_parser,
    run_batch,
)


REQUEST_HEADER = "X-Camera-Batch-Action"
REQUEST_HEADER_VALUE = "start"
_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,80}$")
_SUMMARY_FIELDS = (
    "selected_cameras",
    "capture_success",
    "highres_capture",
    "isapi_capture",
    "capture_failed",
    "inference_success",
    "inference_failed",
    "cameras_with_people",
    "cameras_without_people",
    "total_visible_people",
)
_METADATA_FIELDS = (
    "started_at",
    "finished_at",
    "elapsed_s",
    "capture_elapsed_s",
    "inference_elapsed_s",
    "imgsz",
    "confidence",
    "capture_mode",
)
_PROGRESS_METRICS = (
    "capture_success",
    "capture_failed",
    "cameras_with_people",
    "total_visible_people",
)
_PHASE_LABELS = {
    "preparing": "正在读取设置",
    "capturing": "正在抓取摄像头图像",
    "inferencing": "正在运行 YOLO 识别",
    "reporting": "正在生成检测结果",
    "completed": "检测完成",
    "failed": "检测失败",
}


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _number_or_none(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    converted = float(value)
    return converted if math.isfinite(converted) else None


def _int_value(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return int(value)


def _new_run_directory(output_root: Path) -> Path:
    output_root = output_root.expanduser().resolve()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for _attempt in range(10):
        candidate = output_root / f"{stamp}-{secrets.token_hex(4)}"
        if not candidate.exists():
            return candidate
    raise RuntimeError("无法创建唯一的检测结果目录")


def _resolve_run_directory(output_root: Path, run_id: str) -> Path | None:
    if not _RUN_ID_PATTERN.fullmatch(run_id):
        return None
    root = output_root.expanduser().resolve()
    candidate = (root / run_id).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    if not candidate.is_dir():
        return None
    return candidate


def _safe_annotated_image(
    run_dir: Path, annotated_value: Any
) -> tuple[str, Path] | None:
    if not isinstance(annotated_value, str) or not annotated_value:
        return None
    relative = PurePosixPath(annotated_value)
    if (
        relative.is_absolute()
        or len(relative.parts) != 2
        or relative.parts[0] != "annotated"
        or relative.name in ("", ".", "..")
        or not relative.name.lower().endswith((".jpg", ".jpeg"))
    ):
        return None
    annotated_dir = (run_dir / "annotated").resolve()
    image_path = (annotated_dir / relative.name).resolve()
    try:
        image_path.relative_to(annotated_dir)
    except ValueError:
        return None
    if not image_path.is_file():
        return None
    return relative.name, image_path


def _image_token(run_id: str, filename: str) -> str:
    digest = hashlib.sha256(
        f"{run_id}\0{filename}".encode("utf-8")
    ).hexdigest()
    return digest[:24]


def build_gallery_payload(run_dir: Path) -> dict[str, Any]:
    results_path = run_dir / "results.json"
    raw_payload = json.loads(results_path.read_text(encoding="utf-8"))
    if not isinstance(raw_payload, dict):
        raise RuntimeError("检测结果格式无效")

    run_id = run_dir.name
    raw_metadata = raw_payload.get("metadata")
    raw_summary = raw_payload.get("summary")
    raw_cameras = raw_payload.get("cameras")
    metadata_source = raw_metadata if isinstance(raw_metadata, dict) else {}
    summary_source = raw_summary if isinstance(raw_summary, dict) else {}
    cameras = raw_cameras if isinstance(raw_cameras, list) else []

    metadata = {
        key: metadata_source[key]
        for key in _METADATA_FIELDS
        if key in metadata_source
        and isinstance(metadata_source[key], (str, int, float))
    }
    summary = {
        key: _int_value(summary_source.get(key))
        for key in _SUMMARY_FIELDS
    }

    people: list[dict[str, Any]] = []
    for camera in cameras:
        if not isinstance(camera, dict):
            continue
        people_count = _int_value(camera.get("people_count"))
        if (
            camera.get("result_status") != "has_person"
            or people_count <= 0
        ):
            continue
        annotated = _safe_annotated_image(run_dir, camera.get("annotated_path"))
        if annotated is None:
            continue
        filename, _image_path = annotated

        confidences: list[float] = []
        raw_detections = camera.get("detections")
        if isinstance(raw_detections, list):
            for detection in raw_detections:
                if not isinstance(detection, dict):
                    continue
                confidence = _number_or_none(detection.get("confidence"))
                if confidence is not None:
                    confidences.append(confidence)

        name = camera.get("name")
        safe_name = name.strip() if isinstance(name, str) else ""
        low_confidence = any(
            confidence < LOW_CONFIDENCE_REVIEW for confidence in confidences
        )
        image_width = _int_value(camera.get("image_width"))
        image_height = _int_value(camera.get("image_height"))
        image_token = _image_token(run_id, filename)
        people.append(
            {
                "name": safe_name or "未命名摄像头",
                "people_count": people_count,
                "captured_at": (
                    camera.get("captured_at")
                    if isinstance(camera.get("captured_at"), str)
                    else ""
                ),
                "image_width": image_width or None,
                "image_height": image_height or None,
                "confidence_min": min(confidences) if confidences else None,
                "confidence_max": max(confidences) if confidences else None,
                "low_confidence": low_confidence,
                "image_url": (
                    f"/api/runs/{quote(run_id, safe='')}/images/"
                    f"{image_token}"
                ),
            }
        )

    return {
        "run_id": run_id,
        "status": "completed",
        "started_at": metadata.get("started_at"),
        "finished_at": metadata.get("finished_at"),
        "elapsed_s": metadata.get("elapsed_s"),
        "metadata": metadata,
        "summary": summary,
        "people": people,
    }


def _published_image_path(run_dir: Path, image_token: str) -> Path | None:
    if not re.fullmatch(r"[0-9a-f]{24}", image_token):
        return None

    try:
        raw_payload = json.loads(
            (run_dir / "results.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return None
    cameras = raw_payload.get("cameras") if isinstance(raw_payload, dict) else None
    if not isinstance(cameras, list):
        return None

    for camera in cameras:
        if not isinstance(camera, dict):
            continue
        if (
            camera.get("result_status") == "has_person"
            and _int_value(camera.get("people_count")) > 0
        ):
            annotated = _safe_annotated_image(
                run_dir, camera.get("annotated_path")
            )
            if annotated is None:
                continue
            expected_token = _image_token(run_dir.name, annotated[0])
            if hmac.compare_digest(image_token, expected_token):
                return annotated[1]
    return None


class RunInProgressError(RuntimeError):
    def __init__(self, run_id: str) -> None:
        super().__init__("已有检测任务正在运行")
        self.run_id = run_id


@dataclass(slots=True)
class _RunState:
    run_id: str
    run_dir: Path
    started_at: str
    started_monotonic: float
    status: str = "queued"
    phase: str = "preparing"
    completed: int = 0
    total: int = 0
    metrics: dict[str, int] = field(
        default_factory=lambda: {
            "capture_success": 0,
            "capture_failed": 0,
            "cameras_with_people": 0,
            "total_visible_people": 0,
        }
    )
    finished_at: str | None = None
    finished_monotonic: float | None = None
    result: dict[str, Any] | None = None
    error: str = ""


Runner = Callable[..., Path]


class BatchRunManager:
    def __init__(self, args: argparse.Namespace, *, runner: Runner = run_batch) -> None:
        self._args = argparse.Namespace(**vars(args))
        self._output_root = Path(args.output_root).expanduser().resolve()
        self._args.output_root = self._output_root
        self._runner = runner
        self._lock = threading.Lock()
        self._states: dict[str, _RunState] = {}
        self._active_run_id: str | None = None
        self._detector_cache = YoloDetectorCache()

    @property
    def active_run_id(self) -> str | None:
        with self._lock:
            return self._active_run_id

    def start_run(self) -> dict[str, Any]:
        with self._lock:
            if self._active_run_id is not None:
                raise RunInProgressError(self._active_run_id)
            run_dir = _new_run_directory(self._output_root)
            state = _RunState(
                run_id=run_dir.name,
                run_dir=run_dir,
                started_at=_now_iso(),
                started_monotonic=time.monotonic(),
            )
            self._states[state.run_id] = state
            self._active_run_id = state.run_id

        thread = threading.Thread(
            target=self._execute,
            args=(state,),
            name=f"camera-batch-{state.run_id}",
            daemon=True,
        )
        try:
            thread.start()
        except Exception:
            with self._lock:
                state.status = "failed"
                state.phase = "failed"
                state.error = "无法启动检测线程"
                state.finished_at = _now_iso()
                state.finished_monotonic = time.monotonic()
                if self._active_run_id == state.run_id:
                    self._active_run_id = None
            raise
        with self._lock:
            return self._snapshot_locked(state)

    def _execute(self, state: _RunState) -> None:
        collected_passwords: list[str] = []
        with self._lock:
            if state.run_id == self._active_run_id:
                state.status = "running"
        try:
            result_dir = self._runner(
                self._args,
                collected_passwords=collected_passwords,
                run_directory=state.run_dir,
                detector_cache=self._detector_cache,
                progress=lambda event: self._record_progress(state.run_id, event),
            )
            result_dir = Path(result_dir).expanduser().resolve()
            if result_dir != state.run_dir.resolve():
                raise RuntimeError("检测程序返回了意外的结果目录")
            gallery = build_gallery_payload(result_dir)
            finished_monotonic = time.monotonic()
            with self._lock:
                state.result = gallery
                state.status = "completed"
                state.phase = "completed"
                state.finished_at = _now_iso()
                state.finished_monotonic = finished_monotonic
        except Exception as exc:
            safe_error = _safe_error_many(exc, collected_passwords)
            with self._lock:
                state.status = "failed"
                state.phase = "failed"
                state.error = safe_error
                state.finished_at = _now_iso()
                state.finished_monotonic = time.monotonic()
            print(f"camera-batch-web: {safe_error}", file=sys.stderr, flush=True)
        finally:
            collected_passwords.clear()
            with self._lock:
                if self._active_run_id == state.run_id:
                    self._active_run_id = None

    def _record_progress(self, run_id: str, event: dict[str, Any]) -> None:
        with self._lock:
            state = self._states.get(run_id)
            if state is None or state.status in ("completed", "failed"):
                return
            phase = event.get("phase")
            if isinstance(phase, str) and phase in _PHASE_LABELS:
                state.phase = phase
            state.completed = max(0, _int_value(event.get("completed")))
            state.total = max(0, _int_value(event.get("total")))
            for key in _PROGRESS_METRICS:
                if key in event:
                    state.metrics[key] = max(0, _int_value(event[key]))

    def _snapshot_locked(self, state: _RunState) -> dict[str, Any]:
        finished = state.finished_monotonic or time.monotonic()
        elapsed = round(finished - state.started_monotonic, 2)
        payload: dict[str, Any] = {
            "run_id": state.run_id,
            "status": state.status,
            "phase": state.phase,
            "phase_label": _PHASE_LABELS.get(state.phase, state.phase),
            "started_at": state.started_at,
            "finished_at": state.finished_at,
            "elapsed_s": elapsed,
        }
        if state.result is not None:
            payload.update(copy.deepcopy(state.result))
            payload.update(
                {
                    "status": "completed",
                    "phase": "completed",
                    "phase_label": _PHASE_LABELS["completed"],
                    "started_at": state.started_at,
                    "finished_at": state.finished_at,
                    "elapsed_s": elapsed,
                }
            )
            summary = payload.get("summary", {})
            payload["progress"] = {
                "completed": _int_value(summary.get("inference_success")),
                "total": _int_value(summary.get("selected_cameras")),
            }
            return payload
        if state.status == "failed":
            payload["error"] = state.error
            payload["progress"] = {
                "completed": state.completed,
                "total": state.total,
                **state.metrics,
            }
            return payload
        payload["progress"] = {
            "completed": state.completed,
            "total": state.total,
            **state.metrics,
        }
        return payload

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            state = self._states.get(run_id)
            if state is not None:
                return self._snapshot_locked(state)
        run_dir = _resolve_run_directory(self._output_root, run_id)
        if run_dir is None or not (run_dir / "results.json").is_file():
            return None
        try:
            return build_gallery_payload(run_dir)
        except (OSError, ValueError, RuntimeError):
            return None

    def latest_completed(self) -> dict[str, Any] | None:
        if not self._output_root.is_dir():
            return None
        candidates = sorted(
            (
                path
                for path in self._output_root.iterdir()
                if path.is_dir() and (path / "results.json").is_file()
            ),
            key=lambda path: (path / "results.json").stat().st_mtime,
            reverse=True,
        )
        for run_dir in candidates:
            try:
                return build_gallery_payload(run_dir)
            except (OSError, ValueError, RuntimeError):
                continue
        return None

    def published_image_path(self, run_id: str, image_token: str) -> Path | None:
        run_dir = _resolve_run_directory(self._output_root, run_id)
        if run_dir is None:
            return None
        return _published_image_path(run_dir, image_token)


def build_parser() -> argparse.ArgumentParser:
    parser = build_batch_parser()
    parser.prog = "hikvision-camera-web"
    parser.description = (
        "启动本地网页控制台；在浏览器点击检测后批量抓取摄像头并运行 YOLO，"
        "只展示识别到人的标注图。"
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="网页服务监听地址（默认：127.0.0.1，仅本机可访问）",
    )
    parser.add_argument(
        "--server-port",
        type=int,
        default=8000,
        help="网页服务监听端口（默认：8000；摄像头 ISAPI 端口仍由 --port 指定）",
    )
    return parser


def create_app(*, args: argparse.Namespace | None = None, manager: BatchRunManager | None = None) -> FastAPI:
    if manager is None:
        if args is None:
            raise ValueError("create_app 需要 args 或 manager")
        manager = BatchRunManager(args)

    app = FastAPI(
        title="摄像头人数巡检",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.manager = manager

    @app.middleware("http")
    async def security_headers(request: Request, call_next: Callable[..., Any]):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = (
            "camera=(), microphone=(), geolocation=()"
        )
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self'; connect-src 'self'; base-uri 'none'; "
            "form-action 'none'; frame-ancestors 'none'"
        )
        if request.url.path == "/" or request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> HTMLResponse:
        return HTMLResponse(INDEX_HTML)

    @app.get("/assets/app.css", include_in_schema=False)
    def stylesheet() -> Response:
        return Response(
            APP_CSS,
            media_type="text/css",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/assets/app.js", include_in_schema=False)
    def javascript() -> Response:
        return Response(
            APP_JS,
            media_type="text/javascript",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/api/latest")
    def latest_result() -> dict[str, Any]:
        return {"run": manager.latest_completed()}

    @app.post("/api/runs", status_code=202)
    def start_run(request: Request) -> Any:
        if request.headers.get(REQUEST_HEADER) != REQUEST_HEADER_VALUE:
            raise HTTPException(status_code=403, detail="请求来源校验失败")
        try:
            return manager.start_run()
        except RunInProgressError as exc:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": "已有检测任务正在运行",
                    "run_id": exc.run_id,
                },
            )

    @app.get("/api/runs/{run_id}")
    def run_status(run_id: str) -> dict[str, Any]:
        payload = manager.get_run(run_id)
        if payload is None:
            raise HTTPException(status_code=404, detail="检测任务不存在")
        return payload

    @app.get("/api/runs/{run_id}/images/{image_token}")
    def annotated_image(run_id: str, image_token: str) -> FileResponse:
        image_path = manager.published_image_path(run_id, image_token)
        if image_path is None:
            raise HTTPException(status_code=404, detail="标注图不存在")
        return FileResponse(
            image_path,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    return app


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (OSError, ValueError):
                pass

    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    if not args.host.strip():
        parser.error("--host 不能为空")
    if not 1 <= args.server_port <= 65535:
        parser.error("--server-port 必须在 1 到 65535 之间")

    try:
        import uvicorn
    except ImportError:
        print(
            "hikvision-camera-web: 缺少 Web 依赖，请使用 uv run --extra demo 运行",
            file=sys.stderr,
        )
        return 1

    app = create_app(args=args)
    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    print(
        f"摄像头巡检网页：http://{display_host}:{args.server_port}",
        flush=True,
    )
    print("按 Ctrl+C 停止服务", flush=True)
    uvicorn.run(
        app,
        host=args.host,
        port=args.server_port,
        log_level="info",
        access_log=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
