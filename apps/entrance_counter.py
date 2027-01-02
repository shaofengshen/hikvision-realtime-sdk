from __future__ import annotations

import argparse
import copy
import getpass
import json
import math
import os
import sys
import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from realtime_video_sdk import (
    CameraConfig,
    PixelFormat,
    RealtimeVideoSDK,
    RtspTransport,
    SDKOptions,
    StreamState,
    StreamType,
)

from .live_cli import _resolve_device, _resolve_ffmpeg, _resolve_model
from .yolo_demo import RollingFps, _frame_to_bgr, _load_demo_dependencies


PERSON_CLASSES = frozenset({0})
VEHICLE_CLASSES = frozenset({1, 2, 3, 5, 7})
ALL_CLASSES = tuple(sorted(PERSON_CLASSES | VEHICLE_CLASSES))


@dataclass(slots=True)
class CountTotals:
    people_in: int = 0
    people_out: int = 0
    vehicles_in: int = 0
    vehicles_out: int = 0

    def as_dict(self) -> dict[str, dict[str, int]]:
        return {
            "people": {
                "in": self.people_in,
                "out": self.people_out,
                "total": self.people_in + self.people_out,
            },
            "vehicles": {
                "in": self.vehicles_in,
                "out": self.vehicles_out,
                "total": self.vehicles_in + self.vehicles_out,
            },
        }


@dataclass(slots=True)
class TrackState:
    side: int
    x: float
    y: float
    last_seen: float
    class_name: str
    confidence: float


class CrossingCounter:
    """Count tracked object crossings with hysteresis to suppress boundary jitter."""

    def __init__(
        self,
        *,
        line_y: float,
        line_x_min: float,
        line_x_max: float,
        hysteresis_px: float = 8.0,
        max_track_gap_s: float = 2.0,
    ) -> None:
        if line_x_max <= line_x_min:
            raise ValueError("line_x_max must be greater than line_x_min")
        if hysteresis_px <= 0:
            raise ValueError("hysteresis_px must be positive")
        if max_track_gap_s <= 0:
            raise ValueError("max_track_gap_s must be positive")
        self.line_y = float(line_y)
        self.line_x_min = float(line_x_min)
        self.line_x_max = float(line_x_max)
        self.hysteresis_px = float(hysteresis_px)
        self.max_track_gap_s = float(max_track_gap_s)
        self.totals = CountTotals()
        self.recent_events: deque[dict[str, Any]] = deque(maxlen=50)
        self._tracks: dict[tuple[str, int], TrackState] = {}

    def _initial_side(self, y: float) -> int:
        if y < self.line_y - self.hysteresis_px:
            return -1
        if y > self.line_y + self.hysteresis_px:
            return 1
        return 0

    def _record_event(
        self,
        *,
        group: str,
        direction: str,
        track_id: int,
        class_id: int,
        class_name: str,
        confidence: float,
        x: float,
        y: float,
        now_s: float,
    ) -> dict[str, Any]:
        if group == "person":
            if direction == "in":
                self.totals.people_in += 1
            else:
                self.totals.people_out += 1
        elif direction == "in":
            self.totals.vehicles_in += 1
        else:
            self.totals.vehicles_out += 1

        event = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "monotonic_s": round(now_s, 3),
            "category": group,
            "direction": direction,
            "track_id": int(track_id),
            "class_id": int(class_id),
            "class_name": class_name,
            "confidence": round(float(confidence), 4),
            "anchor_x": round(float(x), 1),
            "anchor_y": round(float(y), 1),
        }
        self.recent_events.appendleft(event)
        return event

    def update(
        self,
        *,
        track_id: int,
        group: str,
        class_id: int,
        class_name: str,
        confidence: float,
        x: float,
        y: float,
        now_s: float,
    ) -> dict[str, Any] | None:
        if group not in {"person", "vehicle"}:
            raise ValueError(f"unsupported group: {group}")
        key = (group, int(track_id))
        previous = self._tracks.get(key)
        if previous is None or now_s - previous.last_seen > self.max_track_gap_s:
            side = self._initial_side(y)
        else:
            side = previous.side
            within_gate = self.line_x_min <= x <= self.line_x_max
            upper = self.line_y - self.hysteresis_px
            lower = self.line_y + self.hysteresis_px

            if side == 0:
                if y < upper:
                    side = -1
                elif y > lower:
                    side = 1
            elif side == -1 and y > lower:
                side = 1
                if within_gate:
                    self._tracks[key] = TrackState(
                        side, x, y, now_s, class_name, confidence
                    )
                    return self._record_event(
                        group=group,
                        direction="in",
                        track_id=track_id,
                        class_id=class_id,
                        class_name=class_name,
                        confidence=confidence,
                        x=x,
                        y=y,
                        now_s=now_s,
                    )
            elif side == 1 and y < upper:
                side = -1
                if within_gate:
                    self._tracks[key] = TrackState(
                        side, x, y, now_s, class_name, confidence
                    )
                    return self._record_event(
                        group=group,
                        direction="out",
                        track_id=track_id,
                        class_id=class_id,
                        class_name=class_name,
                        confidence=confidence,
                        x=x,
                        y=y,
                        now_s=now_s,
                    )

        self._tracks[key] = TrackState(
            side, x, y, now_s, class_name, confidence
        )
        if len(self._tracks) > 600:
            self._tracks = {
                track_key: state
                for track_key, state in self._tracks.items()
                if now_s - state.last_seen <= 10.0
            }
        return None


class RuntimeState:
    def __init__(self, camera_host: str, started_at: datetime, until: datetime) -> None:
        self._lock = threading.Lock()
        self._data: dict[str, Any] = {
            "status": "starting",
            "camera": camera_host,
            "started_at": started_at.isoformat(timespec="seconds"),
            "until": until.isoformat(timespec="seconds"),
            "updated_at": started_at.isoformat(timespec="seconds"),
            "finished_at": None,
            "stop_reason": None,
            "totals": CountTotals().as_dict(),
            "recent_events": [],
            "performance": {
                "processed_fps": 0.0,
                "inference_ms": 0.0,
                "source_fps": 0.0,
                "processed_frames": 0,
                "stream_state": "STARTING",
            },
            "config": {
                "line_x_min": 0,
                "line_x_max": 0,
                "line_y": 0,
                "direction": "in=top->bottom, out=bottom->top",
            },
        }

    def update(self, **values: Any) -> None:
        with self._lock:
            self._data.update(values)
            self._data["updated_at"] = datetime.now().astimezone().isoformat(
                timespec="seconds"
            )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._data)


def _write_text_atomic(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _format_text_report(snapshot: dict[str, Any]) -> str:
    people = snapshot["totals"]["people"]
    vehicles = snapshot["totals"]["vehicles"]
    perf = snapshot["performance"]
    status_labels = {
        "starting": "启动中",
        "running": "运行中",
        "finished": "已完成",
        "error": "异常",
    }
    lines = [
        "综合楼外大门 人员/车辆出入统计",
        f"摄像头: {snapshot['camera']}",
        f"统计开始: {snapshot['started_at']}",
        f"统计截止: {snapshot['until']}",
        f"状态: {status_labels.get(snapshot['status'], snapshot['status'])}",
        "",
        f"人员: 进入 {people['in']} | 离开 {people['out']} | 合计 {people['total']}",
        f"车辆: 进入 {vehicles['in']} | 离开 {vehicles['out']} | 合计 {vehicles['total']}",
        f"总计: 进入 {people['in'] + vehicles['in']} | 离开 {people['out'] + vehicles['out']} | 合计 {people['total'] + vehicles['total']}",
        "",
        "方向: 从上方向下穿过门口为进入，从下方向上穿过门口为离开。",
        f"运行性能: {perf['processed_fps']:.1f} FPS | 推理 {perf['inference_ms']:.1f} ms/帧 | 已处理 {perf['processed_frames']} 帧",
    ]
    if snapshot.get("stop_reason"):
        lines.append(f"停止原因: {snapshot['stop_reason']}")
    if snapshot.get("recent_events"):
        lines.extend(["", "最近事件:"])
        for event in snapshot["recent_events"][:10]:
            category = "人员" if event["category"] == "person" else "车辆"
            direction = "进入" if event["direction"] == "in" else "离开"
            lines.append(
                f"  {event['timestamp']}  {category} {direction}  "
                f"#{event['track_id']} {event['class_name']}"
            )
    return "\n".join(lines) + "\n"


def _persist_state(output_dir: Path, state: RuntimeState) -> dict[str, Any]:
    snapshot = state.snapshot()
    _write_text_atomic(
        output_dir / "counts.json",
        json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n",
    )
    _write_text_atomic(output_dir / "stats.txt", _format_text_report(snapshot))
    return snapshot


def _dashboard_html() -> str:
    return """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>综合楼外大门出入统计</title>
<style>
body{margin:0;background:#111827;color:#f3f4f6;font-family:"Microsoft YaHei",sans-serif}
main{max-width:1080px;margin:0 auto;padding:28px}
h1{font-size:28px;margin:0 0 8px}.sub{color:#9ca3af}.status{color:#34d399;font-weight:700}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;margin:24px 0}
.card{background:#1f2937;border:1px solid #374151;border-radius:16px;padding:22px}
.title{font-size:20px;color:#d1d5db}.total{font-size:56px;font-weight:800;margin:8px 0}
.split{display:flex;gap:28px;font-size:20px}.in{color:#4ade80}.out{color:#fbbf24}
.meta{background:#1f2937;border-radius:12px;padding:16px;line-height:1.8;color:#d1d5db}
h2{font-size:19px;margin:24px 0 10px}table{width:100%;border-collapse:collapse;background:#1f2937;border-radius:12px;overflow:hidden}
th,td{text-align:left;padding:11px 14px;border-bottom:1px solid #374151}th{color:#9ca3af}
@media(max-width:720px){.grid{grid-template-columns:1fr}.total{font-size:44px}}
</style>
</head>
<body><main>
<h1>综合楼外大门 · 人员与车辆出入统计</h1>
<div class="sub">实时更新 · <span class="status" id="status">连接中</span></div>
<div class="grid">
 <section class="card"><div class="title">人员</div><div class="total" id="peopleTotal">0</div><div class="split"><span class="in">进入 <b id="peopleIn">0</b></span><span class="out">离开 <b id="peopleOut">0</b></span></div></section>
 <section class="card"><div class="title">车辆</div><div class="total" id="vehicleTotal">0</div><div class="split"><span class="in">进入 <b id="vehicleIn">0</b></span><span class="out">离开 <b id="vehicleOut">0</b></span></div></section>
</div>
<div class="meta"><div>统计区间：<span id="window"></span></div><div>方向：从上方向下穿过门口为进入；从下方向上穿过为离开。</div><div>性能：<span id="perf"></span></div></div>
<h2>最近出入事件</h2><table><thead><tr><th>时间</th><th>类别</th><th>方向</th><th>目标</th></tr></thead><tbody id="events"><tr><td colspan="4">暂无事件</td></tr></tbody></table>
</main><script>
const labels={starting:'启动中',running:'运行中',finished:'已完成',error:'异常'};
const cat={person:'人员',vehicle:'车辆'},dir={in:'进入',out:'离开'};
function set(id,v){document.getElementById(id).textContent=v}
async function refresh(){try{const r=await fetch('/api/stats',{cache:'no-store'});if(!r.ok)throw 0;const s=await r.json();
set('status',labels[s.status]||s.status);set('peopleIn',s.totals.people.in);set('peopleOut',s.totals.people.out);set('peopleTotal',s.totals.people.total);
set('vehicleIn',s.totals.vehicles.in);set('vehicleOut',s.totals.vehicles.out);set('vehicleTotal',s.totals.vehicles.total);
set('window',new Date(s.started_at).toLocaleString()+' 至 '+new Date(s.until).toLocaleString());
const p=s.performance;set('perf',p.processed_fps.toFixed(1)+' FPS · 推理 '+p.inference_ms.toFixed(1)+' ms · '+p.stream_state);
const body=document.getElementById('events');if(s.recent_events.length){body.innerHTML=s.recent_events.slice(0,10).map(e=>`<tr><td>${new Date(e.timestamp).toLocaleString()}</td><td>${cat[e.category]}</td><td>${dir[e.direction]}</td><td>#${e.track_id} ${e.class_name}</td></tr>`).join('')}else{body.innerHTML='<tr><td colspan="4">暂无事件</td></tr>'}
}catch(e){set('status','连接中断')}}
refresh();setInterval(refresh,1000);
</script></body></html>"""


class DashboardServer:
    def __init__(
        self,
        host: str,
        port: int,
        state_provider: Any,
    ) -> None:
        provider = state_provider
        html = _dashboard_html().encode("utf-8")

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path.split("?", 1)[0] == "/api/stats":
                    payload = json.dumps(
                        provider(), ensure_ascii=False
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)

            def log_message(self, format: str, *args: Any) -> None:
                return

        self._server = ThreadingHTTPServer((host, port), Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="entrance-count-dashboard",
            daemon=True,
        )

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        shown_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
        return f"http://{shown_host}:{port}/"

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hikvision-entrance-count",
        description="Count people and vehicles entering/leaving through a camera gate line.",
    )
    parser.add_argument("host", help="camera IP address or hostname")
    parser.add_argument("username", nargs="?", default="admin", help="camera username")
    parser.add_argument("--until", help="ISO local date/time to stop; defaults to next 02:00")
    parser.add_argument("--port", type=int, default=554)
    parser.add_argument("--channel", type=int, default=1)
    parser.add_argument("--stream", choices=("main", "sub"), default="sub")
    parser.add_argument("--transport", choices=("tcp", "udp"), default="tcp")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--model")
    parser.add_argument("--device")
    parser.add_argument("--ffmpeg")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--line-y", type=float, default=152.0)
    parser.add_argument("--line-x-min", type=float, default=238.0)
    parser.add_argument("--line-x-max", type=float, default=450.0)
    parser.add_argument("--hysteresis-px", type=float, default=8.0)
    parser.add_argument("--output-dir", type=Path, default=Path("work/entrance-counts"))
    parser.add_argument("--dashboard-port", type=int, default=8765)
    parser.add_argument("--no-dashboard", action="store_true")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--no-hold-final", action="store_true")
    parser.add_argument("--duration", type=float, default=0.0, help="optional short test duration")
    parser.add_argument("--snapshot", type=Path, help="save first annotated frame")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue an existing run while preserving its start time, counts, and event log",
    )
    parser.add_argument("--debug", action="store_true")
    return parser


def _resolve_password() -> str:
    configured = os.environ.get("CAMERA_PASSWORD")
    if configured is not None:
        return configured
    if not sys.stdin.isatty():
        raise RuntimeError("CAMERA_PASSWORD must be set when standard input is not interactive")
    password = getpass.getpass("Camera password: ")
    if not password:
        raise RuntimeError("camera password must not be empty")
    return password


def _resolve_until(value: str | None) -> datetime:
    now = datetime.now().astimezone()
    if value:
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            parsed = parsed.astimezone()
        if parsed <= now:
            raise ValueError("--until must be in the future")
        return parsed
    deadline = now.replace(hour=2, minute=0, second=0, microsecond=0)
    if deadline <= now:
        deadline += timedelta(days=1)
    return deadline


def _is_person(class_id: int) -> bool:
    return class_id in PERSON_CLASSES


def _draw_tracks(
    cv2: Any,
    image: Any,
    detections: list[dict[str, Any]],
    counter: CrossingCounter,
) -> Any:
    canvas = image.copy()
    line_start = (int(counter.line_x_min), int(counter.line_y))
    line_end = (int(counter.line_x_max), int(counter.line_y))
    cv2.line(canvas, line_start, line_end, (0, 215, 255), 3, cv2.LINE_AA)
    cv2.circle(canvas, line_start, 5, (0, 215, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, line_end, 5, (0, 215, 255), -1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "OUTSIDE / OUT",
        (int(counter.line_x_min), int(counter.line_y) - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (0, 230, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "INSIDE / IN",
        (int(counter.line_x_min), int(counter.line_y) + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (80, 255, 120),
        1,
        cv2.LINE_AA,
    )

    for item in detections:
        x1, y1, x2, y2 = (int(round(value)) for value in item["xyxy"])
        color = (80, 235, 120) if item["group"] == "person" else (40, 165, 255)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        track_text = f"#{item['track_id']}" if item.get("track_id") is not None else "#-"
        label = f"{item['class_name']} {track_text} {item['confidence']:.2f}"
        text_y = max(16, y1 - 7)
        cv2.putText(
            canvas,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas


def _compose_live_view(
    cv2: Any,
    numpy_module: Any,
    image: Any,
    snapshot: dict[str, Any],
    remaining_s: float,
) -> Any:
    height, width = image.shape[:2]
    panel_height = 116
    canvas = numpy_module.empty((height + panel_height, width, 3), dtype=image.dtype)
    canvas[:height] = image
    canvas[height:] = (22, 24, 29)
    people = snapshot["totals"]["people"]
    vehicles = snapshot["totals"]["vehicles"]
    perf = snapshot["performance"]
    font = cv2.FONT_HERSHEY_SIMPLEX
    lines = [
        (
            f"LIVE {perf['processed_fps']:.1f} FPS | Infer {perf['inference_ms']:.1f} ms | "
            f"Source {perf['source_fps']:.1f} FPS | Stop in {max(0, remaining_s)/3600:.2f} h",
            (210, 220, 230),
        ),
        (
            f"PEOPLE   IN {people['in']}   OUT {people['out']}   TOTAL {people['total']}",
            (80, 235, 120),
        ),
        (
            f"VEHICLE  IN {vehicles['in']}   OUT {vehicles['out']}   TOTAL {vehicles['total']}",
            (40, 180, 255),
        ),
        (
            f"IN: top -> bottom | OUT: bottom -> top | {snapshot['status']} | Q/ESC stop",
            (175, 180, 190),
        ),
    ]
    for index, (text, color) in enumerate(lines):
        y = height + 25 + index * 27
        cv2.putText(
            canvas, text, (10, y), font, 0.49, color, 1, cv2.LINE_AA
        )
    return canvas


def _render_final_report(cv2: Any, numpy_module: Any, snapshot: dict[str, Any]) -> Any:
    image = numpy_module.full((540, 960, 3), (28, 31, 38), dtype=numpy_module.uint8)
    cv2.rectangle(image, (0, 0), (959, 86), (48, 55, 68), -1)
    cv2.putText(
        image,
        "GATE ENTRANCE / EXIT COUNT - FINISHED",
        (34, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.05,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    people = snapshot["totals"]["people"]
    vehicles = snapshot["totals"]["vehicles"]
    start_short = snapshot["started_at"][:19].replace("T", " ")
    until_short = snapshot["until"][:19].replace("T", " ")
    cv2.putText(
        image,
        f"Window: {start_short}  ->  {until_short}",
        (38, 128),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (190, 198, 210),
        1,
        cv2.LINE_AA,
    )

    def draw_card(x: int, title: str, stats: dict[str, int], accent: tuple[int, int, int]) -> None:
        cv2.rectangle(image, (x, 165), (x + 420, 420), (43, 48, 59), -1)
        cv2.rectangle(image, (x, 165), (x + 420, 420), accent, 2)
        cv2.putText(image, title, (x + 28, 214), cv2.FONT_HERSHEY_SIMPLEX, 0.82, accent, 2, cv2.LINE_AA)
        cv2.putText(image, str(stats["total"]), (x + 28, 315), cv2.FONT_HERSHEY_SIMPLEX, 2.6, (248, 248, 248), 4, cv2.LINE_AA)
        cv2.putText(image, "TOTAL", (x + 30, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (175, 182, 195), 1, cv2.LINE_AA)
        cv2.putText(image, f"IN  {stats['in']}", (x + 175, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (90, 235, 130), 2, cv2.LINE_AA)
        cv2.putText(image, f"OUT {stats['out']}", (x + 175, 352), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (70, 190, 255), 2, cv2.LINE_AA)

    draw_card(42, "PEOPLE", people, (80, 230, 125))
    draw_card(498, "VEHICLES", vehicles, (40, 170, 255))
    cv2.putText(
        image,
        "IN: top -> bottom (outside to inside)   OUT: bottom -> top",
        (42, 478),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.59,
        (190, 198, 210),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        f"Stop reason: {snapshot.get('stop_reason') or 'scheduled'} | Frames: {snapshot['performance']['processed_frames']}",
        (42, 515),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (150, 158, 172),
        1,
        cv2.LINE_AA,
    )
    return image


def _write_final_html(output_dir: Path, snapshot: dict[str, Any]) -> None:
    people = snapshot["totals"]["people"]
    vehicles = snapshot["totals"]["vehicles"]
    events = snapshot.get("recent_events", [])
    rows = "".join(
        f"<tr><td>{item['timestamp']}</td><td>{'人员' if item['category']=='person' else '车辆'}</td>"
        f"<td>{'进入' if item['direction']=='in' else '离开'}</td><td>#{item['track_id']} {item['class_name']}</td></tr>"
        for item in events[:30]
    ) or '<tr><td colspan="4">无事件</td></tr>'
    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>出入统计最终结果</title>
<style>body{{background:#111827;color:#f3f4f6;font-family:'Microsoft YaHei',sans-serif;padding:32px}}main{{max-width:1000px;margin:auto}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}.card{{background:#1f2937;border-radius:16px;padding:24px}}.n{{font-size:64px;font-weight:800}}.g{{color:#4ade80}}.o{{color:#fbbf24}}.m{{color:#9ca3af;line-height:1.9}}table{{width:100%;border-collapse:collapse;margin-top:14px}}td,th{{padding:10px;border-bottom:1px solid #374151;text-align:left}}</style></head><body><main>
<h1>综合楼外大门 · 最终统计结果</h1><div class="m">统计区间：{snapshot['started_at']} 至 {snapshot['until']}</div>
<div class="grid"><div class="card"><h2>人员</h2><div class="n">{people['total']}</div><p class="g">进入 {people['in']}</p><p class="o">离开 {people['out']}</p></div>
<div class="card"><h2>车辆</h2><div class="n">{vehicles['total']}</div><p class="g">进入 {vehicles['in']}</p><p class="o">离开 {vehicles['out']}</p></div></div>
<h2>事件明细（最近 30 条）</h2><table><tr><th>时间</th><th>类别</th><th>方向</th><th>目标</th></tr>{rows}</table>
</main></body></html>"""
    _write_text_atomic(output_dir / "final-report.html", html)


def _run(args: argparse.Namespace) -> dict[str, Any]:
    cv2, numpy_module, yolo_class = _load_demo_dependencies()
    password = _resolve_password()
    run_now = datetime.now().astimezone()
    started_at = run_now
    until = _resolve_until(args.until)
    if args.duration:
        duration_deadline = run_now + timedelta(seconds=args.duration)
        until = min(until, duration_deadline)

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    resume_snapshot: dict[str, Any] | None = None
    if args.resume:
        counts_path = output_dir / "counts.json"
        if not counts_path.exists():
            raise FileNotFoundError(f"cannot resume: {counts_path} does not exist")
        resume_snapshot = json.loads(counts_path.read_text(encoding="utf-8"))
        if resume_snapshot.get("camera") != args.host:
            raise ValueError(
                "cannot resume: existing counts belong to a different camera "
                f"({resume_snapshot.get('camera')!r} != {args.host!r})"
            )
        resumed_started_at = datetime.fromisoformat(str(resume_snapshot["started_at"]))
        if resumed_started_at.tzinfo is None:
            resumed_started_at = resumed_started_at.astimezone()
        started_at = resumed_started_at
    else:
        for stale_name in (
            "counts.json",
            "stats.txt",
            "events.jsonl",
            "final-report.png",
            "final-report.html",
        ):
            stale = output_dir / stale_name
            if stale.exists():
                stale.unlink()

    state = RuntimeState(args.host, started_at, until)
    state.update(
        config={
            "line_x_min": args.line_x_min,
            "line_x_max": args.line_x_max,
            "line_y": args.line_y,
            "hysteresis_px": args.hysteresis_px,
            "direction": "in=top->bottom, out=bottom->top",
            "classes": {"person": sorted(PERSON_CLASSES), "vehicle": sorted(VEHICLE_CLASSES)},
        }
    )
    counter = CrossingCounter(
        line_y=args.line_y,
        line_x_min=args.line_x_min,
        line_x_max=args.line_x_max,
        hysteresis_px=args.hysteresis_px,
    )
    base_processed_frames = 0
    if resume_snapshot is not None:
        previous_events: list[dict[str, Any]] = []
        events_path = output_dir / "events.jsonl"
        if events_path.exists():
            for line in events_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("category") in {"person", "vehicle"} and event.get("direction") in {"in", "out"}:
                    previous_events.append(event)
        if previous_events:
            for event in previous_events:
                if event["category"] == "person":
                    if event["direction"] == "in":
                        counter.totals.people_in += 1
                    else:
                        counter.totals.people_out += 1
                elif event["direction"] == "in":
                    counter.totals.vehicles_in += 1
                else:
                    counter.totals.vehicles_out += 1
            counter.recent_events.extend(reversed(previous_events[-50:]))
        else:
            previous_totals = resume_snapshot.get("totals", {})
            people = previous_totals.get("people", {})
            vehicles = previous_totals.get("vehicles", {})
            counter.totals.people_in = int(people.get("in", 0))
            counter.totals.people_out = int(people.get("out", 0))
            counter.totals.vehicles_in = int(vehicles.get("in", 0))
            counter.totals.vehicles_out = int(vehicles.get("out", 0))
            counter.recent_events.extend(resume_snapshot.get("recent_events", []))
        previous_performance = resume_snapshot.get("performance", {})
        base_processed_frames = int(previous_performance.get("processed_frames", 0))
        state.update(
            totals=counter.totals.as_dict(),
            recent_events=list(counter.recent_events),
            performance={
                "processed_fps": 0.0,
                "inference_ms": float(previous_performance.get("inference_ms", 0.0)),
                "source_fps": 0.0,
                "processed_frames": base_processed_frames,
                "stream_state": "RECONNECTING",
            },
        )
    rolling_fps = RollingFps(window_s=2.0)
    model_path = _resolve_model(args.model)
    device = _resolve_device(args.device, model_path)
    ffmpeg = _resolve_ffmpeg(args.ffmpeg)
    model = yolo_class(str(model_path), task="detect")
    model.predict(
        source=numpy_module.zeros((args.height, args.width, 3), dtype=numpy_module.uint8),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=device,
        classes=list(ALL_CLASSES),
        verbose=False,
    )

    events_path = output_dir / "events.jsonl"
    events_file = events_path.open("a", encoding="utf-8")
    dashboard: DashboardServer | None = None
    if not args.no_dashboard:
        try:
            dashboard = DashboardServer("127.0.0.1", args.dashboard_port, state.snapshot)
            dashboard.start()
        except OSError as exc:
            print(f"dashboard unavailable: {exc}", file=sys.stderr)

    camera_config = CameraConfig(
        device_id="entrance-counter",
        display_name="Entrance Counter",
        host=args.host,
        port=args.port,
        username=args.username,
        password=password,
        channel=args.channel,
        stream_type=StreamType(args.stream),
        width=args.width,
        height=args.height,
        pixel_format=PixelFormat.BGR24,
        rtsp_transport=RtspTransport(args.transport),
    )
    sdk = RealtimeVideoSDK(SDKOptions(ffmpeg_path=ffmpeg))
    session = None
    display_enabled = not args.no_display
    window_name = "Entrance Count - LIVE"
    final_window = "Entrance Count - FINISHED"
    stop_reason = "unknown"
    processed_frames = 0
    total_inference_ms = 0.0
    last_inference_ms = 0.0
    snapshot_written = False
    last_persist = 0.0
    recent_detections: list[dict[str, Any]] | None = None
    annotated_frame: Any | None = None

    try:
        state.update(status="running", stop_reason=None)
        _persist_state(output_dir, state)
        if display_enabled:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, min(args.width, 1280), min(args.height + 116, 820))

        sdk.initialize(SDKOptions(ffmpeg_path=ffmpeg))
        session = sdk.open_session(camera_config)
        session.start()
        if not session.wait_until_streaming(timeout_s=15.0):
            stats = session.get_statistics()
            raise RuntimeError(
                "camera stream did not start: "
                f"state={stats.state.value}, code={stats.last_error_code}, "
                f"message={stats.last_error_message}"
            )

        while True:
            now_wall = datetime.now().astimezone()
            if now_wall >= until:
                stop_reason = "scheduled"
                break

            frame = session.get_latest_frame(timeout_ms=30.0 if display_enabled else 1000.0)
            if frame is None:
                if session.get_state() is StreamState.FAILED:
                    stop_reason = "stream_failed"
                    break
                if display_enabled:
                    visible = cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE)
                    if visible < 1:
                        display_enabled = False
                continue

            image = _frame_to_bgr(frame, numpy_module)
            inference_started = time.perf_counter()
            results = model.track(
                source=image,
                persist=True,
                tracker="bytetrack.yaml",
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                max_det=100,
                classes=list(ALL_CLASSES),
                device=device,
                verbose=False,
            )
            last_inference_ms = (time.perf_counter() - inference_started) * 1000.0
            processed_frames += 1
            total_inference_ms += last_inference_ms
            now_s = time.monotonic()
            rolling_fps.record(now_s)

            detections: list[dict[str, Any]] = []
            if results:
                result = results[0]
                boxes = result.boxes
                if boxes is not None and len(boxes):
                    xyxy = boxes.xyxy.detach().cpu().numpy()
                    confidences = boxes.conf.detach().cpu().numpy()
                    class_ids = boxes.cls.detach().cpu().numpy().astype(int)
                    track_ids = (
                        boxes.id.detach().cpu().numpy().astype(int)
                        if boxes.id is not None
                        else numpy_module.full(len(class_ids), -1, dtype=int)
                    )
                    names = result.names
                    for index in range(len(xyxy)):
                        class_id = int(class_ids[index])
                        if class_id not in PERSON_CLASSES and class_id not in VEHICLE_CLASSES:
                            continue
                        x1, y1, x2, y2 = (float(v) for v in xyxy[index])
                        anchor_x = (x1 + x2) / 2.0
                        anchor_y = y2
                        raw_track_id = int(track_ids[index])
                        track_id = raw_track_id if raw_track_id >= 0 else None
                        group = "person" if _is_person(class_id) else "vehicle"
                        class_name = str(names.get(class_id, class_id))
                        confidence = float(confidences[index])
                        detections.append(
                            {
                                "xyxy": (x1, y1, x2, y2),
                                "class_id": class_id,
                                "class_name": class_name,
                                "confidence": confidence,
                                "track_id": track_id,
                                "group": group,
                            }
                        )
                        if track_id is None:
                            continue
                        event = counter.update(
                            track_id=track_id,
                            group=group,
                            class_id=class_id,
                            class_name=class_name,
                            confidence=confidence,
                            x=anchor_x,
                            y=anchor_y,
                            now_s=now_s,
                        )
                        if event is not None:
                            events_file.write(json.dumps(event, ensure_ascii=False) + "\n")
                            events_file.flush()

            statistics = session.get_statistics()
            state.update(
                totals=counter.totals.as_dict(),
                recent_events=list(counter.recent_events),
                performance={
                    "processed_fps": round(rolling_fps.rate(time.monotonic()), 2),
                    "inference_ms": round(last_inference_ms, 2),
                    "source_fps": round(statistics.current_fps, 2),
                    "processed_frames": base_processed_frames + processed_frames,
                    "stream_state": statistics.state.value,
                },
            )
            state_snapshot = state.snapshot()
            annotated_frame = _draw_tracks(cv2, image, detections, counter)
            live_view = _compose_live_view(
                cv2,
                numpy_module,
                annotated_frame,
                state_snapshot,
                (until - datetime.now().astimezone()).total_seconds(),
            )
            if args.snapshot is not None and not snapshot_written and processed_frames >= 2:
                args.snapshot.parent.mkdir(parents=True, exist_ok=True)
                success, encoded = cv2.imencode(".jpg", live_view, [cv2.IMWRITE_JPEG_QUALITY, 93])
                if success:
                    args.snapshot.write_bytes(encoded.tobytes())
                    snapshot_written = True

            if display_enabled:
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    display_enabled = False
                else:
                    cv2.imshow(window_name, live_view)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        stop_reason = "user"
                        break

            now_monotonic = time.monotonic()
            if now_monotonic - last_persist >= 1.0:
                _persist_state(output_dir, state)
                last_persist = now_monotonic

    except KeyboardInterrupt:
        stop_reason = "interrupted"
    except Exception as exc:
        stop_reason = "error"
        state.update(status="error", stop_reason=f"{type(exc).__name__}: {exc}")
        if args.debug:
            raise
        print(f"hikvision-entrance-count: {exc}", file=sys.stderr)
    finally:
        events_file.close()
        if session is not None:
            session.close()
        sdk.shutdown()
        if processed_frames:
            final_performance = state.snapshot()["performance"]
            state.update(
                totals=counter.totals.as_dict(),
                recent_events=list(counter.recent_events),
                performance={
                    "processed_fps": final_performance["processed_fps"],
                    "inference_ms": round(total_inference_ms / processed_frames, 2),
                    "source_fps": final_performance["source_fps"],
                    "processed_frames": base_processed_frames + processed_frames,
                    "stream_state": final_performance["stream_state"],
                },
            )
        state.update(
            status="finished" if stop_reason != "error" else "error",
            stop_reason=stop_reason,
            finished_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        )
        final_snapshot = _persist_state(output_dir, state)
        final_image = _render_final_report(cv2, numpy_module, final_snapshot)
        success, encoded = cv2.imencode(".png", final_image)
        if success:
            (output_dir / "final-report.png").write_bytes(encoded.tobytes())
        _write_final_html(output_dir, final_snapshot)

        if display_enabled:
            try:
                cv2.destroyWindow(window_name)
            except Exception:
                pass

    if not args.no_display and not args.no_hold_final:
        try:
            cv2.namedWindow(final_window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(final_window, 960, 540)
            cv2.imshow(final_window, final_image)
            while True:
                key = cv2.waitKey(50) & 0xFF
                if key in (ord("q"), 27):
                    break
                if cv2.getWindowProperty(final_window, cv2.WND_PROP_VISIBLE) < 1:
                    break
        except Exception:
            pass
        finally:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    if dashboard is not None:
        dashboard.close()
    return final_snapshot


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.width <= 0 or args.height <= 0:
        parser.error("--width and --height must be positive")
    if not 0.0 <= args.conf <= 1.0:
        parser.error("--conf must be between 0 and 1")
    if args.line_x_min < 0 or args.line_x_max > args.width or args.line_x_max <= args.line_x_min:
        parser.error("counting line x range must fall inside the frame")
    if args.line_y < 0 or args.line_y > args.height:
        parser.error("counting line y must fall inside the frame")
    try:
        summary = _run(args)
    except Exception as exc:
        if args.debug:
            raise
        print(f"hikvision-entrance-count: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary.get("status") != "error" else 2


if __name__ == "__main__":
    raise SystemExit(main())
