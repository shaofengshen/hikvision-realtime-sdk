from __future__ import annotations

import argparse
import concurrent.futures
import ipaddress
import json
import re
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_FILE = REPO_ROOT / "camera-settings.json"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "work" / "camera-batch-yolo"
LOW_CONFIDENCE_REVIEW = 0.45
ProgressCallback = Callable[[dict[str, Any]], None]


_CONFIG_FIELDS = {"ip", "name", "username", "password", "enabled"}
_REQUIRED_CONFIG_FIELDS = {"ip", "username", "password"}


@dataclass(frozen=True, slots=True)
class CameraRecord:
    index: int
    ip: str
    name: str
    username: str = field(repr=False)
    password: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class CameraInventory:
    config_path: Path
    cameras: tuple[CameraRecord, ...]
    total_records: int
    enabled_records: int
    disabled_records: int


@dataclass(slots=True)
class CameraOutcome:
    camera: CameraRecord
    capture_status: str = "pending"
    capture_method: str = ""
    captured_at: str = ""
    capture_ms: float | None = None
    image_width: int | None = None
    image_height: int | None = None
    snapshot_path: str | None = None
    inference_status: str = "pending"
    inference_ms: float | None = None
    people_count: int | None = None
    annotated_path: str | None = None
    detections: list[dict[str, Any]] = field(default_factory=list)
    error: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def result_status(self) -> str:
        if self.capture_status != "captured":
            return "capture_failed"
        if self.inference_status != "completed":
            return "inference_failed"
        if self.people_count and self.people_count > 0:
            return "has_person"
        return "no_person"

    @property
    def has_person(self) -> bool | None:
        if self.inference_status != "completed" or self.people_count is None:
            return None
        return self.people_count > 0


@dataclass(frozen=True, slots=True)
class CaptureSettings:
    channel_id: str
    scheme: str
    port: int
    timeout_s: float
    retries: int
    snapshot_dir: Path
    capture_mode: str
    rtsp_timeout_s: float
    jpeg_quality: int


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _notify_progress(
    progress: ProgressCallback | None, event: dict[str, Any]
) -> None:
    if progress is None:
        return
    try:
        progress(dict(event))
    except Exception:
        # Progress reporting must never interrupt a camera batch.
        pass


def parse_image_size(value: str) -> tuple[int, int]:
    """Parse WIDTHxHEIGHT (or a square integer) into Ultralytics (height, width)."""

    parts = re.split(r"[xX×*,]", value.strip())
    if len(parts) == 1:
        parts.append(parts[0])
    if len(parts) != 2 or not all(parts):
        raise argparse.ArgumentTypeError(
            "--imgsz 格式应为 1280x736、1280,736 或单个整数"
        )
    try:
        width, height = (int(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--imgsz 宽高必须是整数") from exc
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("--imgsz 宽高必须大于 0")
    return height, width


def format_image_size(imgsz: tuple[int, int]) -> str:
    height, width = imgsz
    return f"{width}×{height}"


def _validated_ip(value: Any) -> str | None:
    text = value.strip() if isinstance(value, str) else ""
    if not text:
        return None
    try:
        return str(ipaddress.ip_address(text))
    except ValueError:
        return None


def load_cameras(
    config_path: Path,
    *,
    only_ips: set[str] | None = None,
    limit: int | None = None,
) -> CameraInventory:
    """Read and validate one standalone camera settings file."""

    resolved_path = config_path.expanduser().resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(
            f"摄像头设置文件不存在：{resolved_path}。"
            "请复制 camera-settings.example.json 后填写。"
        )
    if limit is not None and limit <= 0:
        raise ValueError("limit 必须大于 0")

    try:
        payload = json.loads(resolved_path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"摄像头设置文件 JSON 格式错误（第 {exc.lineno} 行，"
            f"第 {exc.colno} 列）：{exc.msg}"
        ) from None
    except UnicodeDecodeError as exc:
        raise ValueError("摄像头设置文件必须使用 UTF-8 编码") from exc

    if not isinstance(payload, dict):
        raise ValueError("摄像头设置文件顶层必须是 JSON 对象")
    unknown_root_fields = sorted(set(payload) - {"cameras"})
    if unknown_root_fields:
        raise ValueError(
            "摄像头设置文件顶层只支持 cameras 数组，不支持字段："
            + "、".join(unknown_root_fields)
        )
    raw_cameras = payload.get("cameras")
    if not isinstance(raw_cameras, list) or not raw_cameras:
        raise ValueError("摄像头设置文件中的 cameras 必须是非空数组")

    normalized_only: set[str] | None = None
    if only_ips:
        normalized_only = set()
        for value in only_ips:
            ip = _validated_ip(value)
            if ip is None:
                raise ValueError(f"--only-ip 不是有效 IP：{value!r}")
            normalized_only.add(ip)

    all_cameras: list[CameraRecord] = []
    selected_cameras: list[CameraRecord] = []
    seen: set[str] = set()
    enabled_records = 0
    for index, raw_record in enumerate(raw_cameras, start=1):
        if not isinstance(raw_record, dict):
            raise ValueError(f"第 {index} 条摄像头记录必须是 JSON 对象")
        unknown_fields = sorted(set(raw_record) - _CONFIG_FIELDS)
        if unknown_fields:
            raise ValueError(
                f"第 {index} 条摄像头记录包含不支持的字段："
                + "、".join(unknown_fields)
            )
        missing_fields = sorted(_REQUIRED_CONFIG_FIELDS - set(raw_record))
        if missing_fields:
            raise ValueError(
                f"第 {index} 条摄像头记录缺少必填字段："
                + "、".join(missing_fields)
            )

        ip = _validated_ip(raw_record.get("ip"))
        if ip is None:
            raise ValueError(f"第 {index} 条摄像头记录的 ip 不是有效 IP 地址")
        if ip in seen:
            raise ValueError(f"摄像头设置文件中存在重复 IP：{ip}")
        seen.add(ip)

        username = raw_record.get("username")
        if not isinstance(username, str) or not username:
            raise ValueError(f"第 {index} 条摄像头记录的 username 不能为空")
        password = raw_record.get("password")
        if not isinstance(password, str) or not password:
            raise ValueError(f"第 {index} 条摄像头记录的 password 不能为空")
        name = raw_record.get("name", "")
        if not isinstance(name, str):
            raise ValueError(f"第 {index} 条摄像头记录的 name 必须是字符串")
        enabled = raw_record.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError(f"第 {index} 条摄像头记录的 enabled 必须是布尔值")

        camera = CameraRecord(
            index=index,
            ip=ip,
            name=name.strip(),
            username=username,
            password=password,
        )
        all_cameras.append(camera)
        if not enabled:
            continue
        enabled_records += 1
        if normalized_only is not None and ip not in normalized_only:
            continue
        if limit is not None and len(selected_cameras) >= limit:
            continue
        selected_cameras.append(camera)

    total_records = len(all_cameras)
    return CameraInventory(
        config_path=resolved_path,
        cameras=tuple(selected_cameras),
        total_records=total_records,
        enabled_records=enabled_records,
        disabled_records=total_records - enabled_records,
    )


def isapi_base_url(
    ip: str, *, scheme: str = "http", port: int = 80
) -> str:
    host = f"[{ip}]" if ":" in ip else ip
    default_port = (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    authority = host if default_port else f"{host}:{port}"
    return f"{scheme}://{authority}"


def snapshot_url(
    ip: str, channel_id: str, *, scheme: str = "http", port: int = 80
) -> str:
    base = isapi_base_url(ip, scheme=scheme, port=port)
    return f"{base}/ISAPI/Streaming/channels/{channel_id}/picture"


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_stream_resolution(xml_content: bytes, channel_id: str) -> tuple[int, int]:
    """Return the configured width and height for an ISAPI streaming channel."""

    try:
        root = ET.fromstring(xml_content)
    except ET.ParseError as exc:
        raise RuntimeError("设备码流配置 XML 无法解析") from exc
    for node in root.iter():
        if _local_name(node.tag) != "StreamingChannel":
            continue
        fields = {
            _local_name(child.tag): (child.text or "").strip()
            for child in list(node)
        }
        if fields.get("id") != channel_id:
            continue
        video = next(
            (
                child
                for child in list(node)
                if _local_name(child.tag) == "Video"
            ),
            None,
        )
        if video is None:
            break
        video_fields = {
            _local_name(child.tag): (child.text or "").strip()
            for child in list(video)
        }
        try:
            width = int(video_fields["videoResolutionWidth"])
            height = int(video_fields["videoResolutionHeight"])
        except (KeyError, ValueError) as exc:
            raise RuntimeError(f"通道 {channel_id} 的分辨率配置无效") from exc
        if width <= 0 or height <= 0:
            raise RuntimeError(f"通道 {channel_id} 的分辨率配置无效")
        return width, height
    raise RuntimeError(f"设备码流配置中找不到通道 {channel_id}")


def fetch_stream_resolution(
    camera: CameraRecord, settings: CaptureSettings
) -> tuple[int, int]:
    import requests
    from requests.auth import HTTPDigestAuth

    base = isapi_base_url(
        camera.ip,
        scheme=settings.scheme,
        port=settings.port,
    )
    session = requests.Session()
    session.trust_env = False
    session.auth = HTTPDigestAuth(camera.username, camera.password)
    session.headers.update(
        {"User-Agent": "hikvision-camera-batch-yolo/1.0"}
    )
    try:
        response = session.get(
            f"{base}/ISAPI/Streaming/channels",
            timeout=(min(3.0, settings.timeout_s), settings.timeout_s),
        )
        if response.status_code in (401, 403):
            raise RuntimeError(f"读取码流配置时认证失败（HTTP {response.status_code}）")
        if response.status_code != 200:
            raise RuntimeError(f"读取码流配置失败（HTTP {response.status_code}）")
        return parse_stream_resolution(response.content, settings.channel_id)
    except requests.Timeout as exc:
        raise RuntimeError(f"读取码流配置超时（{settings.timeout_s:g} 秒）") from exc
    except requests.RequestException as exc:
        raise RuntimeError(
            f"读取码流配置失败：{_safe_error(exc, camera.password)}"
        ) from exc
    finally:
        session.close()


def _redact_passwords(message: str, passwords: Sequence[str]) -> str:
    for password in sorted(
        {value for value in passwords if value}, key=len, reverse=True
    ):
        message = message.replace(password, "***")
    return message


def _safe_error(error: BaseException, password: str) -> str:
    message = str(error).strip() or error.__class__.__name__
    return _redact_passwords(message, [password])[:500]


def _safe_error_many(error: BaseException, passwords: Sequence[str]) -> str:
    message = str(error).strip() or error.__class__.__name__
    return _redact_passwords(message, passwords)[:500]


def capture_camera(camera: CameraRecord, settings: CaptureSettings) -> CameraOutcome:
    """Fetch one fresh ISAPI JPEG snapshot for a camera."""

    try:
        import cv2
        import numpy
        import requests
        from requests.auth import HTTPDigestAuth
    except ImportError as exc:
        raise RuntimeError("抓图依赖缺失，请安装项目的 demo 依赖") from exc

    outcome = CameraOutcome(camera=camera, capture_method="isapi_snapshot")
    started = time.perf_counter()
    url = snapshot_url(
        camera.ip,
        settings.channel_id,
        scheme=settings.scheme,
        port=settings.port,
    )
    session = requests.Session()
    session.trust_env = False
    session.auth = HTTPDigestAuth(camera.username, camera.password)
    session.headers.update(
        {
            "User-Agent": "hikvision-camera-batch-yolo/1.0",
            "Accept": "image/jpeg,image/*;q=0.8",
        }
    )

    last_error = "抓图失败"
    attempts = settings.retries + 1
    try:
        for attempt in range(attempts):
            retryable = True
            try:
                response = session.get(
                    url,
                    timeout=(min(3.0, settings.timeout_s), settings.timeout_s),
                )
                status = int(response.status_code)
                if status == 200:
                    content = response.content
                    if len(content) < 1000:
                        last_error = f"抓图响应过小（{len(content)} 字节）"
                    else:
                        encoded = numpy.frombuffer(content, dtype=numpy.uint8)
                        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                        if image is None:
                            last_error = "抓图响应无法解码为图片"
                        else:
                            settings.snapshot_dir.mkdir(parents=True, exist_ok=True)
                            safe_ip = re.sub(r"[^A-Za-z0-9_.-]+", "_", camera.ip)
                            path = settings.snapshot_dir / (
                                f"{safe_ip}_{settings.channel_id}.jpg"
                            )
                            path.write_bytes(content)
                            outcome.capture_status = "captured"
                            outcome.captured_at = _now_iso()
                            outcome.image_height = int(image.shape[0])
                            outcome.image_width = int(image.shape[1])
                            outcome.snapshot_path = path.name
                            return outcome
                elif status in (401, 403):
                    last_error = f"认证失败（HTTP {status}）"
                    retryable = False
                elif status == 404:
                    last_error = "抓图路径不存在（HTTP 404）"
                    retryable = False
                else:
                    last_error = f"抓图接口返回 HTTP {status}"
            except requests.Timeout:
                last_error = f"抓图超时（{settings.timeout_s:g} 秒）"
            except requests.ConnectionError:
                last_error = "无法连接摄像头"
            except requests.RequestException as exc:
                last_error = f"抓图请求失败：{_safe_error(exc, camera.password)}"
            except OSError as exc:
                last_error = f"图片保存失败：{_safe_error(exc, camera.password)}"
                retryable = False

            if not retryable or attempt + 1 >= attempts:
                break
            time.sleep(0.35 * (attempt + 1))
    finally:
        session.close()

    outcome.capture_status = "failed"
    outcome.capture_ms = round((time.perf_counter() - started) * 1000.0, 1)
    outcome.error = last_error
    return outcome


def capture_camera_rtsp(
    camera: CameraRecord, settings: CaptureSettings, sdk: Any
) -> CameraOutcome:
    """Capture one native-resolution main-stream frame over RTSP."""

    outcome = CameraOutcome(camera=camera, capture_method="rtsp_main")
    started = time.perf_counter()
    session = None
    try:
        import cv2
        import numpy
        from realtime_video_sdk import (
            CameraConfig,
            PixelFormat,
            ReconnectPolicy,
            StreamType,
        )

        width, height = fetch_stream_resolution(camera, settings)
        suffix = settings.channel_id[-2:]
        channel_number = int(settings.channel_id[:-2] or "1")
        stream_type = StreamType.MAIN if suffix == "01" else StreamType.SUB
        config = CameraConfig(
            device_id=f"batch-{camera.index}",
            host=camera.ip,
            username=camera.username,
            password=camera.password,
            channel=channel_number,
            stream_type=stream_type,
            width=width,
            height=height,
            pixel_format=PixelFormat.BGR24,
            connect_timeout_s=settings.rtsp_timeout_s,
            no_data_timeout_s=settings.rtsp_timeout_s,
            reconnect=ReconnectPolicy(enabled=False),
        )
        session = sdk.open_session(config)
        session.start()
        if not session.wait_until_streaming(timeout_s=settings.rtsp_timeout_s):
            stats = session.get_statistics()
            raise RuntimeError(
                "RTSP 主码流连接失败："
                f"{stats.last_error_code or stats.state.value}"
            )
        frame = session.get_latest_frame(
            timeout_ms=min(5000.0, settings.rtsp_timeout_s * 1000.0)
        )
        if frame is None:
            raise RuntimeError("RTSP 主码流未返回可解码画面")
        if frame.width != width or frame.height != height:
            raise RuntimeError(
                f"RTSP 画面尺寸异常：{frame.width}×{frame.height}，"
                f"预期 {width}×{height}"
            )
        image = numpy.frombuffer(frame.pixel_buffer, dtype=numpy.uint8).reshape(
            frame.height, frame.width, 3
        )
        succeeded, encoded = cv2.imencode(
            ".jpg",
            image,
            [cv2.IMWRITE_JPEG_QUALITY, settings.jpeg_quality],
        )
        if not succeeded:
            raise RuntimeError("OpenCV 无法编码 RTSP 主码流图片")
        settings.snapshot_dir.mkdir(parents=True, exist_ok=True)
        safe_ip = re.sub(r"[^A-Za-z0-9_.-]+", "_", camera.ip)
        path = settings.snapshot_dir / f"{safe_ip}_{settings.channel_id}.jpg"
        path.write_bytes(encoded.tobytes())
        outcome.capture_status = "captured"
        outcome.captured_at = _now_iso()
        outcome.image_width = width
        outcome.image_height = height
        outcome.snapshot_path = path.name
    except Exception as exc:
        outcome.capture_status = "failed"
        outcome.error = _safe_error(exc, camera.password)
    finally:
        if session is not None:
            try:
                session.close()
            except Exception:
                pass
        outcome.capture_ms = round((time.perf_counter() - started) * 1000.0, 1)
    return outcome


def capture_camera_best(
    camera: CameraRecord, settings: CaptureSettings, sdk: Any | None
) -> CameraOutcome:
    if settings.capture_mode == "isapi":
        return capture_camera(camera, settings)

    rtsp_outcome = capture_camera_rtsp(camera, settings, sdk)
    if rtsp_outcome.capture_status == "captured":
        return rtsp_outcome
    if settings.capture_mode == "rtsp":
        return rtsp_outcome

    fallback = capture_camera(camera, settings)
    if rtsp_outcome.capture_ms is not None and fallback.capture_ms is not None:
        fallback.capture_ms = round(
            rtsp_outcome.capture_ms + fallback.capture_ms, 1
        )
    if fallback.capture_status == "captured":
        fallback.warnings.append(
            "RTSP 主码流抓图失败，已回退 ISAPI 快照："
            f"{rtsp_outcome.error or '未知错误'}"
        )
    else:
        fallback.error = (
            f"RTSP：{rtsp_outcome.error or '抓图失败'}；"
            f"ISAPI：{fallback.error or '抓图失败'}"
        )
    return fallback


def capture_all(
    cameras: Sequence[CameraRecord],
    settings: CaptureSettings,
    *,
    workers: int,
    progress: ProgressCallback | None = None,
) -> list[CameraOutcome]:
    mode_label = {
        "auto": "RTSP 主码流优先，失败时回退 ISAPI",
        "rtsp": "仅 RTSP 主码流",
        "isapi": "仅 ISAPI 快照",
    }[settings.capture_mode]
    print(
        f"开始抓取 {len(cameras)} 台摄像头，并发数 {workers}，模式：{mode_label} ...",
        flush=True,
    )
    _notify_progress(
        progress,
        {
            "phase": "capturing",
            "completed": 0,
            "total": len(cameras),
            "capture_success": 0,
            "capture_failed": 0,
        },
    )
    outcomes: dict[int, CameraOutcome] = {}
    sdk = None
    try:
        if settings.capture_mode in ("auto", "rtsp"):
            import imageio_ffmpeg
            from realtime_video_sdk import RealtimeVideoSDK, SDKOptions

            sdk = RealtimeVideoSDK()
            sdk.initialize(SDKOptions(ffmpeg_path=imageio_ffmpeg.get_ffmpeg_exe()))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {
                pool.submit(capture_camera_best, camera, settings, sdk): camera
                for camera in cameras
            }
            for completed, future in enumerate(
                concurrent.futures.as_completed(future_map), start=1
            ):
                camera = future_map[future]
                try:
                    outcome = future.result()
                except Exception as exc:
                    outcome = CameraOutcome(camera=camera)
                    outcome.capture_status = "failed"
                    outcome.error = _safe_error(exc, camera.password)
                outcomes[camera.index] = outcome
                captured_count = sum(
                    item.capture_status == "captured"
                    for item in outcomes.values()
                )
                _notify_progress(
                    progress,
                    {
                        "phase": "capturing",
                        "completed": completed,
                        "total": len(cameras),
                        "capture_success": captured_count,
                        "capture_failed": completed - captured_count,
                    },
                )
                if (
                    completed == len(cameras)
                    or completed % 10 == 0
                    or outcome.capture_status != "captured"
                ):
                    ok = sum(
                        item.capture_status == "captured"
                        for item in outcomes.values()
                    )
                    highres = sum(
                        item.capture_status == "captured"
                        and item.capture_method == "rtsp_main"
                        for item in outcomes.values()
                    )
                    fallback = ok - highres
                    detail = (
                        f"{outcome.image_width}×{outcome.image_height} "
                        f"{outcome.capture_method}"
                        if outcome.capture_status == "captured"
                        else (outcome.error or "抓图失败")
                    )
                    print(
                        f"[抓图 {completed}/{len(cameras)}] 成功 {ok}"
                        f"（主码流 {highres}，回退 {fallback}），"
                        f"失败 {completed - ok}：{camera.ip} {detail}",
                        flush=True,
                    )
    finally:
        if sdk is not None:
            sdk.shutdown()
    return [outcomes[camera.index] for camera in cameras]


def resolve_default_model() -> Path:
    openvino_model = REPO_ROOT / "yolo26x_openvino_model"
    if openvino_model.is_dir():
        return openvino_model
    pytorch_model = REPO_ROOT / "yolo26x.pt"
    if pytorch_model.is_file():
        return pytorch_model
    return Path("yolo26x.pt")


def resolve_device(requested: str, model_path: Path) -> str:
    if requested != "auto":
        return requested
    if model_path.is_dir():
        try:
            import openvino as ov

            devices = list(ov.Core().available_devices)
            if "GPU" in devices:
                return "xpu"
            return "cpu"
        except ImportError:
            return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return "0"
    except ImportError:
        pass
    return "cpu"


@dataclass(frozen=True, slots=True)
class YoloDetectorConfig:
    model_path: Path
    device: str
    imgsz: tuple[int, int]
    confidence: float
    iou: float
    max_det: int
    class_id: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_path", self.model_path.expanduser().resolve())


class YoloDetector:
    def __init__(self, config: YoloDetectorConfig) -> None:
        try:
            import numpy
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "YOLO 依赖缺失，请安装项目的 demo 依赖"
            ) from exc

        self.config = config
        self.device = resolve_device(config.device, config.model_path)
        print(
            f"加载 YOLO 模型：{config.model_path}（设备：{self.device}，"
            f"输入：{format_image_size(config.imgsz)}）",
            flush=True,
        )
        self.model = YOLO(str(config.model_path), task="detect")

        # Warm up with a blank frame so the first real image has stable latency.
        input_height, input_width = config.imgsz
        blank = numpy.zeros((input_height, input_width, 3), dtype=numpy.uint8)
        self.model.predict(
            source=blank,
            imgsz=config.imgsz,
            conf=config.confidence,
            iou=config.iou,
            max_det=config.max_det,
            classes=[config.class_id],
            device=self.device,
            verbose=False,
        )

    def predict(self, image_path: Path) -> list[dict[str, Any]]:
        results = self.model.predict(
            source=str(image_path),
            imgsz=self.config.imgsz,
            conf=self.config.confidence,
            iou=self.config.iou,
            max_det=self.config.max_det,
            classes=[self.config.class_id],
            device=self.device,
            verbose=False,
        )
        if not results:
            raise RuntimeError("YOLO 没有返回识别结果")
        result = results[0]
        boxes = result.boxes
        if boxes is None or not len(boxes):
            return []

        xyxy = boxes.xyxy.detach().cpu().numpy().tolist()
        scores = boxes.conf.detach().cpu().numpy().tolist()
        classes = boxes.cls.detach().cpu().numpy().astype(int).tolist()
        names = result.names
        filtered_boxes = suppress_overlapping_boxes(
            xyxy, scores, classes, self.config.iou
        )
        return [
            {
                "class_id": int(detected_class),
                "name": str(names.get(detected_class, detected_class)),
                "confidence": round(float(score), 4),
                "bbox": [round(float(value), 1) for value in box],
            }
            for box, score, detected_class in filtered_boxes
        ]


class YoloDetectorCache:
    """Keep one warmed model for repeated on-demand runs in one server."""

    def __init__(self) -> None:
        self._detector: YoloDetector | None = None

    def get_or_create(self, config: YoloDetectorConfig) -> YoloDetector:
        if self._detector is None or self._detector.config != config:
            self._detector = YoloDetector(config)
        return self._detector


def _draw_count_badge(cv2: Any, annotated: Any, count: int) -> Any:
    height, width = annotated.shape[:2]
    scale = max(0.65, min(1.25, width / 1600.0))
    thickness = max(2, int(round(scale * 2)))
    label = f"People: {count}"
    (text_width, text_height), baseline = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
    )
    x, y = 12, 14
    cv2.rectangle(
        annotated,
        (x - 6, y - 6),
        (x + text_width + 8, y + text_height + baseline + 8),
        (20, 20, 20),
        -1,
    )
    cv2.putText(
        annotated,
        label,
        (x, y + text_height),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )
    return annotated


def _save_annotated_image(
    cv2: Any,
    image_path: Path,
    detections: Sequence[dict[str, Any]],
    count: int,
    path: Path,
    jpeg_quality: int,
) -> None:
    annotated = cv2.imread(str(image_path))
    if annotated is None:
        raise RuntimeError("无法读取原始图片")
    height, width = annotated.shape[:2]
    scale = max(0.55, min(1.25, width / 1600.0))
    thickness = max(2, int(round(scale * 2)))
    for detection in detections:
        x1, y1, x2, y2 = [int(round(value)) for value in detection["bbox"]]
        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width - 1, x2))
        y2 = max(0, min(height - 1, y2))
        confidence = float(detection["confidence"])
        color = (0, 200, 0) if confidence >= LOW_CONFIDENCE_REVIEW else (0, 165, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
        label = f"person {confidence:.2f}"
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, thickness - 1)
        )
        label_y = max(y1, text_height + baseline + 4)
        cv2.rectangle(
            annotated,
            (x1, label_y - text_height - baseline - 4),
            (x1 + text_width + 8, label_y + 2),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 4, label_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )
    annotated = _draw_count_badge(cv2, annotated, count)
    succeeded, encoded = cv2.imencode(
        ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
    )
    if not succeeded:
        raise RuntimeError("OpenCV 无法编码标注图片")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())


def suppress_overlapping_boxes(
    boxes: Sequence[Sequence[float]],
    scores: Sequence[float],
    class_ids: Sequence[int],
    iou_threshold: float,
) -> list[tuple[list[float], float, int]]:
    """Apply class-aware NMS to YOLO26 end-to-end detections."""

    candidates = sorted(
        (
            ([float(value) for value in box], float(score), int(class_id))
            for box, score, class_id in zip(boxes, scores, class_ids)
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    kept: list[tuple[list[float], float, int]] = []
    for box, score, class_id in candidates:
        x1, y1, x2, y2 = box
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        duplicate = False
        for kept_box, _kept_score, kept_class_id in kept:
            if class_id != kept_class_id:
                continue
            kx1, ky1, kx2, ky2 = kept_box
            intersection_width = max(0.0, min(x2, kx2) - max(x1, kx1))
            intersection_height = max(0.0, min(y2, ky2) - max(y1, ky1))
            intersection = intersection_width * intersection_height
            kept_area = max(0.0, kx2 - kx1) * max(0.0, ky2 - ky1)
            union = area + kept_area - intersection
            if union > 0.0 and intersection / union > iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append((box, score, class_id))
    return kept


def run_yolo_inference(
    outcomes: Sequence[CameraOutcome],
    *,
    model_path: Path,
    device: str,
    imgsz: tuple[int, int],
    confidence: float,
    iou: float,
    max_det: int,
    class_id: int,
    run_dir: Path,
    save_annotated: bool,
    jpeg_quality: int,
    detector_cache: YoloDetectorCache | None = None,
    progress: ProgressCallback | None = None,
) -> str:
    captured = [item for item in outcomes if item.capture_status == "captured"]
    if not captured:
        _notify_progress(
            progress,
            {
                "phase": "inferencing",
                "completed": 0,
                "total": 0,
                "cameras_with_people": 0,
                "total_visible_people": 0,
            },
        )
        return "未加载模型（没有抓图成功）"
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV 依赖缺失，请安装项目的 demo 依赖") from exc

    detector_config = YoloDetectorConfig(
        model_path=model_path,
        device=device,
        imgsz=imgsz,
        confidence=confidence,
        iou=iou,
        max_det=max_det,
        class_id=class_id,
    )
    _notify_progress(
        progress,
        {
            "phase": "inferencing",
            "completed": 0,
            "total": len(captured),
            "cameras_with_people": 0,
            "total_visible_people": 0,
        },
    )
    detector = (
        detector_cache.get_or_create(detector_config)
        if detector_cache is not None
        else YoloDetector(detector_config)
    )
    resolved_device = detector.device

    snapshots_dir = run_dir / "snapshots"
    annotated_dir = run_dir / "annotated"
    for index, outcome in enumerate(captured, start=1):
        image_path = snapshots_dir / str(outcome.snapshot_path)
        started = time.perf_counter()
        try:
            detections = detector.predict(image_path)
            outcome.inference_ms = round(
                (time.perf_counter() - started) * 1000.0, 1
            )
            count = len(detections)
            outcome.people_count = count
            outcome.detections = detections
            outcome.inference_status = "completed"
            if detections:
                lowest = min(item["confidence"] for item in detections)
                if lowest < LOW_CONFIDENCE_REVIEW:
                    outcome.warnings.append(
                        f"存在低置信度检测（最低 {lowest:.2f}），建议复核标注图"
                    )
            if save_annotated:
                annotated_path = annotated_dir / image_path.name
                try:
                    _save_annotated_image(
                        cv2,
                        image_path,
                        detections,
                        count,
                        annotated_path,
                        jpeg_quality,
                    )
                    outcome.annotated_path = annotated_path.name
                except Exception as exc:
                    outcome.warnings.append(
                        f"标注图片保存失败：{_safe_error(exc, '')}"
                    )
        except Exception as exc:
            outcome.inference_status = "failed"
            outcome.error = f"YOLO 识别失败：{_safe_error(exc, '')}"

        completed_outcomes = captured[:index]
        _notify_progress(
            progress,
            {
                "phase": "inferencing",
                "completed": index,
                "total": len(captured),
                "cameras_with_people": sum(
                    item.inference_status == "completed"
                    and (item.people_count or 0) > 0
                    for item in completed_outcomes
                ),
                "total_visible_people": sum(
                    item.people_count or 0
                    for item in completed_outcomes
                    if item.inference_status == "completed"
                ),
            },
        )
        if (
            index == len(captured)
            or index % 20 == 0
            or outcome.result_status in ("has_person", "inference_failed")
        ):
            result_text = (
                f"{outcome.people_count} 人"
                if outcome.people_count is not None
                else (outcome.error or "识别失败")
            )
            if outcome.detections:
                scores = [item["confidence"] for item in outcome.detections]
                result_text += f"（置信度 {min(scores):.2f}～{max(scores):.2f}）"
            print(
                f"[识别 {index}/{len(captured)}] {outcome.camera.ip} "
                f"{outcome.camera.name or '-'}："
                f"{result_text}",
                flush=True,
            )
    return resolved_device


def summarize(outcomes: Sequence[CameraOutcome]) -> dict[str, int]:
    capture_ok = sum(item.capture_status == "captured" for item in outcomes)
    highres_ok = sum(
        item.capture_status == "captured" and item.capture_method == "rtsp_main"
        for item in outcomes
    )
    isapi_ok = sum(
        item.capture_status == "captured"
        and item.capture_method == "isapi_snapshot"
        for item in outcomes
    )
    inference_ok = sum(item.inference_status == "completed" for item in outcomes)
    with_person = sum(
        item.inference_status == "completed"
        and item.people_count is not None
        and item.people_count > 0
        for item in outcomes
    )
    total_visible_people = sum(
        item.people_count or 0
        for item in outcomes
        if item.inference_status == "completed"
    )
    return {
        "selected_cameras": len(outcomes),
        "capture_success": capture_ok,
        "highres_capture": highres_ok,
        "isapi_capture": isapi_ok,
        "capture_failed": len(outcomes) - capture_ok,
        "inference_success": inference_ok,
        "inference_failed": capture_ok - inference_ok,
        "cameras_with_people": with_person,
        "cameras_without_people": inference_ok - with_person,
        "total_visible_people": total_visible_people,
    }


def _status_label(status: str) -> str:
    return {
        "has_person": "识别成功",
        "no_person": "识别成功",
        "capture_failed": "抓图失败",
        "inference_failed": "识别失败",
    }.get(status, status)


def _capture_method_label(method: str) -> str:
    return {
        "rtsp_main": "RTSP 主码流",
        "isapi_snapshot": "ISAPI 快照",
    }.get(method, method)


def _outcome_as_dict(outcome: CameraOutcome) -> dict[str, Any]:
    return {
        "config_index": outcome.camera.index,
        "ip": outcome.camera.ip,
        "name": outcome.camera.name,
        "result_status": outcome.result_status,
        "capture_method": outcome.capture_method,
        "has_person": outcome.has_person,
        "people_count": outcome.people_count,
        "captured_at": outcome.captured_at,
        "capture_ms": outcome.capture_ms,
        "image_width": outcome.image_width,
        "image_height": outcome.image_height,
        "inference_ms": outcome.inference_ms,
        "snapshot_path": (
            f"snapshots/{outcome.snapshot_path}" if outcome.snapshot_path else None
        ),
        "annotated_path": (
            f"annotated/{outcome.annotated_path}"
            if outcome.annotated_path
            else None
        ),
        "detections": outcome.detections,
        "error": outcome.error,
        "warnings": outcome.warnings,
    }


def _ip_sort_key(ip: str) -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in ipaddress.ip_address(ip).exploded.split("."))
    except ValueError:
        return (999, 999, 999, 999)


def sorted_for_report(outcomes: Sequence[CameraOutcome]) -> list[CameraOutcome]:
    return sorted(
        outcomes,
        key=lambda item: (
            0 if item.result_status == "has_person" else 1,
            -(item.people_count or 0),
            _ip_sort_key(item.camera.ip),
        ),
    )


def write_json_report(
    path: Path,
    *,
    metadata: dict[str, Any],
    summary: dict[str, int],
    outcomes: Sequence[CameraOutcome],
) -> None:
    payload = {
        "metadata": metadata,
        "summary": summary,
        "cameras": [
            _outcome_as_dict(item) for item in sorted_for_report(outcomes)
        ],
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def write_excel_report(
    path: Path,
    *,
    metadata: dict[str, Any],
    summary: dict[str, int],
    outcomes: Sequence[CameraOutcome],
) -> None:
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter
    except ImportError as exc:
        raise RuntimeError("缺少 openpyxl，无法生成 Excel 结果") from exc

    workbook = Workbook()
    summary_sheet = workbook.active
    summary_sheet.title = "汇总"
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    person_fill = PatternFill("solid", fgColor="E2F0D9")
    empty_fill = PatternFill("solid", fgColor="F2F2F2")
    failure_fill = PatternFill("solid", fgColor="FCE4D6")

    summary_rows = [
        ("运行开始", metadata["started_at"]),
        ("运行结束", metadata["finished_at"]),
        ("总耗时（秒）", metadata["elapsed_s"]),
        ("抓图阶段耗时（秒）", metadata.get("capture_elapsed_s", "")),
        ("识别阶段耗时（秒）", metadata.get("inference_elapsed_s", "")),
        ("设置文件", metadata["source_config"]),
        ("配置摄像头数", metadata.get("configured_cameras", summary["selected_cameras"])),
        ("启用摄像头数", metadata.get("enabled_cameras", summary["selected_cameras"])),
        ("停用摄像头数", metadata.get("disabled_cameras", 0)),
        ("本次处理摄像头数", summary["selected_cameras"]),
        ("抓图成功", summary["capture_success"]),
        ("RTSP 主码流抓取", summary.get("highres_capture", 0)),
        ("ISAPI 快照抓取", summary.get("isapi_capture", 0)),
        ("抓图失败", summary["capture_failed"]),
        ("识别成功", summary["inference_success"]),
        ("识别失败", summary["inference_failed"]),
        ("有人的摄像头", summary["cameras_with_people"]),
        ("无人的摄像头", summary["cameras_without_people"]),
        ("识别到的人体框合计", summary["total_visible_people"]),
        ("模型", metadata["model"]),
        ("推理设备", metadata["device"]),
        ("输入尺寸", metadata["imgsz"]),
        ("置信度阈值", metadata["confidence"]),
        ("抓图模式", metadata.get("capture_mode", "")),
        ("抓图并发数", metadata.get("workers", "")),
        ("图片 JPEG 质量", metadata.get("jpeg_quality", "")),
    ]
    summary_sheet.append(["项目", "值"])
    for cell in summary_sheet[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center")
    for item in summary_rows:
        summary_sheet.append(list(item))
    summary_sheet.column_dimensions["A"].width = 25
    summary_sheet.column_dimensions["B"].width = 76
    summary_sheet.freeze_panes = "A2"

    result_sheet = workbook.create_sheet("摄像头结果")
    headers = [
        "序号",
        "配置序号",
        "IP地址",
        "摄像头名称",
        "状态",
        "抓图方式",
        "图像分辨率",
        "是否有人",
        "识别人数",
        "人体置信度",
        "抓图时间",
        "抓图耗时(ms)",
        "推理耗时(ms)",
        "原始图像",
        "标注图像",
        "错误/提示",
    ]
    result_sheet.append(headers)
    for cell in result_sheet[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for index, outcome in enumerate(sorted_for_report(outcomes), start=1):
        status = outcome.result_status
        has_person = "" if outcome.has_person is None else ("是" if outcome.has_person else "否")
        message = outcome.error or "；".join(outcome.warnings)
        confidence_text = ", ".join(
            f"{item['confidence']:.2f}" for item in outcome.detections
        )
        result_sheet.append(
            [
                index,
                outcome.camera.index,
                outcome.camera.ip,
                outcome.camera.name,
                _status_label(status),
                _capture_method_label(outcome.capture_method),
                (
                    f"{outcome.image_width}×{outcome.image_height}"
                    if outcome.image_width and outcome.image_height
                    else ""
                ),
                has_person,
                outcome.people_count,
                confidence_text,
                outcome.captured_at,
                outcome.capture_ms,
                outcome.inference_ms,
                f"snapshots/{outcome.snapshot_path}" if outcome.snapshot_path else "",
                f"annotated/{outcome.annotated_path}" if outcome.annotated_path else "",
                message,
            ]
        )
        row = result_sheet[result_sheet.max_row]
        fill = (
            failure_fill
            if status in ("capture_failed", "inference_failed")
            else person_fill
            if status == "has_person"
            else empty_fill
        )
        for cell in row:
            cell.fill = fill
            cell.alignment = Alignment(vertical="top", wrap_text=True)
        row[2].number_format = "@"

    widths = [
        8, 11, 17, 38, 14, 16, 15, 10, 10, 18, 24, 14, 14, 34, 34, 55
    ]
    for index, width in enumerate(widths, start=1):
        result_sheet.column_dimensions[get_column_letter(index)].width = width
    result_sheet.freeze_panes = "A2"
    result_sheet.auto_filter.ref = result_sheet.dimensions
    result_sheet.row_dimensions[1].height = 26
    workbook.save(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hikvision-camera-batch-yolo",
        description=(
            "读取独立的摄像头设置文件，批量抓取当前图片，并用 YOLO "
            "统计每台摄像头画面中的人数。"
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_FILE,
        help="摄像头设置文件；每台摄像头独立填写 IP、用户名和密码",
    )
    parser.add_argument(
        "--channel-id",
        default="101",
        help="抓图通道 ID（默认：101，可见光主码流）",
    )
    parser.add_argument(
        "--scheme", choices=("http", "https"), default="http", help="ISAPI 协议"
    )
    parser.add_argument("--port", type=int, default=80, help="ISAPI 端口（默认：80）")
    parser.add_argument(
        "--capture-mode",
        choices=("auto", "rtsp", "isapi"),
        default="auto",
        help=(
            "auto：优先 RTSP 主码流并在失败时回退 ISAPI；"
            "rtsp：仅主码流；isapi：仅快速低分辨率快照（默认：auto）"
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="并发抓图数量（默认：6，适合多路高分辨率 H.265 解码）",
    )
    parser.add_argument(
        "--timeout", type=float, default=10.0, help="单次抓图读取超时秒数（默认：10）"
    )
    parser.add_argument(
        "--retries", type=int, default=1, help="瞬时抓图失败后的重试次数（默认：1）"
    )
    parser.add_argument(
        "--rtsp-timeout",
        type=float,
        default=15.0,
        help="单台摄像头 RTSP 主码流连接超时秒数（默认：15）",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="保存原图和标注图的 JPEG 质量，1～100（默认：95）",
    )
    parser.add_argument(
        "--model",
        type=Path,
        help="YOLO 模型文件或 OpenVINO 模型目录；默认使用项目已有模型",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Ultralytics 设备，例如 auto、cpu、xpu、0（默认：auto）",
    )
    parser.add_argument(
        "--imgsz",
        type=parse_image_size,
        default=parse_image_size("1280x736"),
        help=(
            "YOLO 输入尺寸，格式为 宽x高（默认：1280x736，对应 736×1280 OpenVINO 模型）"
        ),
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.40,
        help="人体置信度阈值（默认：0.40，可减少静态设备误报）",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.50,
        help="NMS IoU 阈值（默认：0.50，用于抑制同一人的重叠框）",
    )
    parser.add_argument("--max-det", type=int, default=100, help="单图最大检测数")
    parser.add_argument(
        "--class-id", type=int, default=0, help="COCO person 类别 ID（默认：0）"
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="运行结果根目录；每次运行创建独立时间目录",
    )
    parser.add_argument(
        "--no-annotated",
        action="store_true",
        help="不保存带检测框的图片，仅保存原始快照",
    )
    parser.add_argument(
        "--only-ip",
        action="append",
        default=[],
        help="只处理指定 IP，可重复传入；用于单台或小批量验证",
    )
    parser.add_argument(
        "--limit", type=int, help="只处理筛选结果的前 N 台，用于快速验证"
    )
    parser.add_argument("--debug", action="store_true", help="出错时显示完整堆栈")
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not re.fullmatch(r"\d{3,6}", args.channel_id):
        parser.error("--channel-id 必须是 3 到 6 位数字，例如 101")
    if not 1 <= args.port <= 65535:
        parser.error("--port 必须在 1 到 65535 之间")
    if args.workers <= 0:
        parser.error("--workers 必须大于 0")
    if args.timeout <= 0:
        parser.error("--timeout 必须大于 0")
    if args.rtsp_timeout <= 0:
        parser.error("--rtsp-timeout 必须大于 0")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality 必须在 1 到 100 之间")
    if args.retries < 0:
        parser.error("--retries 不能小于 0")
    if any(value <= 0 or value % 32 != 0 for value in args.imgsz):
        parser.error("--imgsz 的宽和高必须是 32 的正整数倍")
    if not 0.0 <= args.conf <= 1.0:
        parser.error("--conf 必须在 0 到 1 之间")
    if not 0.0 <= args.iou <= 1.0:
        parser.error("--iou 必须在 0 到 1 之间")
    if args.max_det <= 0:
        parser.error("--max-det 必须大于 0")
    if args.class_id < 0:
        parser.error("--class-id 不能小于 0")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit 必须大于 0")
    for value in args.only_ip:
        if _validated_ip(value) is None:
            parser.error(f"--only-ip 不是有效 IP：{value!r}")


def _run_directory(output_root: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = output_root.expanduser().resolve() / stamp
    candidate = base
    suffix = 2
    while candidate.exists():
        candidate = base.with_name(f"{base.name}-{suffix}")
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate


def run_batch(
    args: argparse.Namespace,
    *,
    collected_passwords: list[str] | None = None,
    run_directory: Path | None = None,
    detector_cache: YoloDetectorCache | None = None,
    progress: ProgressCallback | None = None,
) -> Path:
    started_at = _now_iso()
    started = time.perf_counter()
    inventory = load_cameras(
        args.config,
        only_ips=set(args.only_ip) if args.only_ip else None,
        limit=args.limit,
    )
    if collected_passwords is not None:
        collected_passwords.extend(camera.password for camera in inventory.cameras)
    if not inventory.cameras:
        if inventory.enabled_records == 0:
            raise RuntimeError("设置文件中没有已启用的摄像头")
        raise RuntimeError("没有符合 --only-ip 或 --limit 条件的已启用摄像头")

    model_path = (args.model or resolve_default_model()).expanduser()
    if run_directory is None:
        run_dir = _run_directory(args.output_root)
    else:
        run_dir = run_directory.expanduser().resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
    snapshots_dir = run_dir / "snapshots"
    snapshots_dir.mkdir()
    print(
        f"设置文件：{inventory.config_path}\n"
        f"已配置 {inventory.total_records} 台，启用 {inventory.enabled_records} 台，"
        f"停用 {inventory.disabled_records} 台，本次处理 {len(inventory.cameras)} 台",
        flush=True,
    )

    capture_settings = CaptureSettings(
        channel_id=args.channel_id,
        scheme=args.scheme,
        port=args.port,
        timeout_s=args.timeout,
        retries=args.retries,
        snapshot_dir=snapshots_dir,
        capture_mode=args.capture_mode,
        rtsp_timeout_s=args.rtsp_timeout,
        jpeg_quality=args.jpeg_quality,
    )
    capture_started = time.perf_counter()
    outcomes = capture_all(
        inventory.cameras,
        capture_settings,
        workers=args.workers,
        progress=progress,
    )
    capture_elapsed = round(time.perf_counter() - capture_started, 2)
    inference_started = time.perf_counter()
    device_used = run_yolo_inference(
        outcomes,
        model_path=model_path,
        device=args.device,
        imgsz=args.imgsz,
        confidence=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        class_id=args.class_id,
        run_dir=run_dir,
        save_annotated=not args.no_annotated,
        jpeg_quality=args.jpeg_quality,
        detector_cache=detector_cache,
        progress=progress,
    )
    inference_elapsed = round(time.perf_counter() - inference_started, 2)
    finished_at = _now_iso()
    summary = summarize(outcomes)
    _notify_progress(
        progress,
        {
            "phase": "reporting",
            "completed": len(outcomes),
            "total": len(outcomes),
        },
    )
    metadata = {
        "started_at": started_at,
        "finished_at": finished_at,
        "elapsed_s": round(time.perf_counter() - started, 2),
        "capture_elapsed_s": capture_elapsed,
        "inference_elapsed_s": inference_elapsed,
        "source_config": str(inventory.config_path),
        "configured_cameras": inventory.total_records,
        "enabled_cameras": inventory.enabled_records,
        "disabled_cameras": inventory.disabled_records,
        "channel_id": args.channel_id,
        "workers": args.workers,
        "capture_mode": args.capture_mode,
        "rtsp_timeout_s": args.rtsp_timeout,
        "jpeg_quality": args.jpeg_quality,
        "model": str(model_path.expanduser().resolve()),
        "device": device_used,
        "imgsz": format_image_size(args.imgsz),
        "confidence": args.conf,
        "iou": args.iou,
        "max_det": args.max_det,
        "class_id": args.class_id,
    }
    json_path = run_dir / "results.json"
    excel_report_path = run_dir / "result.xlsx"
    write_json_report(
        json_path, metadata=metadata, summary=summary, outcomes=outcomes
    )
    write_excel_report(
        excel_report_path, metadata=metadata, summary=summary, outcomes=outcomes
    )

    people = [
        item
        for item in sorted_for_report(outcomes)
        if item.result_status == "has_person"
    ]
    print("", flush=True)
    print(
        f"完成：抓图成功 {summary['capture_success']}/{summary['selected_cameras']}，"
        f"RTSP 主码流 {summary['highres_capture']}、"
        f"ISAPI 快照 {summary['isapi_capture']}，"
        f"识别成功 {summary['inference_success']}，"
        f"有人 {summary['cameras_with_people']} 台，"
        f"画面人体框合计 {summary['total_visible_people']}（未跨镜头去重）",
        flush=True,
    )
    print(
        f"耗时：抓图 {capture_elapsed:.2f} 秒，识别 {inference_elapsed:.2f} 秒，"
        f"总计 {metadata['elapsed_s']:.2f} 秒",
        flush=True,
    )
    if people:
        print("有人的摄像头：", flush=True)
        for item in people:
            scores = [detection["confidence"] for detection in item.detections]
            confidence_text = (
                f"（置信度 {min(scores):.2f}～{max(scores):.2f}）" if scores else ""
            )
            print(
                f"  {item.camera.ip}  {item.camera.name or '-'}："
                f"{item.people_count} 人{confidence_text}",
                flush=True,
            )
    failure_count = summary["capture_failed"] + summary["inference_failed"]
    if failure_count:
        print(
            f"失败设备 {failure_count} 台，详情见结果表“错误/提示”列。",
            flush=True,
        )
    print(f"Excel 结果：{excel_report_path}", flush=True)
    print(f"JSON 结果：{json_path}", flush=True)
    print(f"图片目录：{run_dir}", flush=True)
    return run_dir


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
    collected_passwords: list[str] = []
    try:
        run_batch(args, collected_passwords=collected_passwords)
        return 0
    except KeyboardInterrupt:
        print("camera-batch-yolo: 已取消", file=sys.stderr)
        return 130
    except Exception as exc:
        message = _safe_error_many(exc, collected_passwords)
        print(f"camera-batch-yolo: {message}", file=sys.stderr)
        if args.debug:
            formatted = _redact_passwords(
                traceback.format_exc(), collected_passwords
            )
            print(formatted, file=sys.stderr, end="")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
