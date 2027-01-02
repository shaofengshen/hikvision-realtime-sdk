from __future__ import annotations

import ipaddress
import random
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .config import ReconnectPolicy, StreamType
from .errors import (
    PERMANENT_ERROR_CODES,
    ErrorCode,
    SDKError,
    SDKErrorInfo,
    StreamState,
    redact_text,
)
from .frames import Frame, LatestFrameSlot, PixelFormat, frame_bytes, frame_stride

if TYPE_CHECKING:
    from .sdk import RealtimeVideoSDK


_DEVICE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_HOST_FORBIDDEN_RE = re.compile(r"[\s/@?#\[\]]")
_DEFAULT_RECONNECT = ReconnectPolicy(
    enabled=True,
    max_attempts=None,
    initial_delay_s=0.2,
    max_delay_s=2.0,
    multiplier=2.0,
    jitter=0.1,
    stable_reset_s=5.0,
)


def _invalid(message: str, detail: str | None = None) -> SDKError:
    return SDKError(ErrorCode.CONFIG_INVALID, message, detail)


@dataclass(frozen=True, slots=True)
class IsapiSnapshotConfig:
    """Configuration for HTTP Digest ISAPI snapshot polling."""

    device_id: str
    host: str
    username: str
    password: str = field(repr=False)
    display_name: str = ""
    port: int = 80
    channel: int = 1
    stream_type: StreamType = StreamType.SUB
    width: int = 640
    height: int = 360
    poll_fps: float = 12.0
    request_timeout_s: float = 5.0
    stop_timeout_s: float = 3.0
    reconnect: ReconnectPolicy = _DEFAULT_RECONNECT

    def __post_init__(self) -> None:
        if not isinstance(self.device_id, str) or not _DEVICE_ID_RE.fullmatch(
            self.device_id
        ):
            raise _invalid(
                "device_id must match [A-Za-z0-9][A-Za-z0-9_.:-]{0,127}",
                repr(self.device_id),
            )
        if not isinstance(self.display_name, str) or _CONTROL_RE.search(
            self.display_name
        ):
            raise _invalid("display_name must not contain control characters")
        object.__setattr__(self, "host", self._normalize_host(self.host))
        if not isinstance(self.username, str) or not self.username:
            raise _invalid("username must be a non-empty string")
        if _CONTROL_RE.search(self.username):
            raise _invalid("username must not contain control characters")
        if not isinstance(self.password, str) or _CONTROL_RE.search(self.password):
            raise _invalid("password must be a string without control characters")
        if (
            isinstance(self.port, bool)
            or not isinstance(self.port, int)
            or not 1 <= self.port <= 65535
        ):
            raise _invalid("port must be between 1 and 65535")
        if (
            isinstance(self.channel, bool)
            or not isinstance(self.channel, int)
            or not 1 <= self.channel <= 9999
        ):
            raise _invalid("channel must be between 1 and 9999")
        try:
            stream_type = StreamType(self.stream_type)
        except (TypeError, ValueError) as exc:
            raise _invalid("stream_type must be 'main' or 'sub'") from exc
        object.__setattr__(self, "stream_type", stream_type)
        if (
            isinstance(self.width, bool)
            or isinstance(self.height, bool)
            or not isinstance(self.width, int)
            or not isinstance(self.height, int)
        ):
            raise _invalid("width and height must be integers")
        frame_bytes(PixelFormat.BGR24, self.width, self.height)
        for name, value in (
            ("poll_fps", self.poll_fps),
            ("request_timeout_s", self.request_timeout_s),
            ("stop_timeout_s", self.stop_timeout_s),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value <= 0
                or value != value
                or value == float("inf")
            ):
                raise _invalid(f"{name} must be a positive finite number")
        if not isinstance(self.reconnect, ReconnectPolicy):
            raise _invalid("reconnect must be a ReconnectPolicy")

    @staticmethod
    def _normalize_host(host: str) -> str:
        if not isinstance(host, str) or not host or _HOST_FORBIDDEN_RE.search(host):
            raise _invalid("host is invalid")
        if _CONTROL_RE.search(host):
            raise _invalid("host must not contain control characters")
        if ":" in host:
            try:
                ipaddress.IPv6Address(host)
            except ValueError as exc:
                raise _invalid("Invalid IPv6 host", host) from exc
            return host
        try:
            return host.encode("idna").decode("ascii").lower()
        except UnicodeError as exc:
            raise _invalid("Invalid host name", host) from exc

    @property
    def effective_path(self) -> str:
        suffix = 1 if self.stream_type is StreamType.MAIN else 2
        return f"/ISAPI/Streaming/channels/{self.channel}0{suffix}/picture"

    @property
    def url(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{host}:{self.port}{self.effective_path}"

    def to_dict(self, *, redact: bool = True) -> dict[str, Any]:
        del redact
        return {
            "device_id": self.device_id,
            "display_name": self.display_name,
            "host": self.host,
            "port": self.port,
            "channel": self.channel,
            "stream_type": self.stream_type.value,
            "path": self.effective_path,
            "url": self.url,
            "width": self.width,
            "height": self.height,
            "pixel_format": PixelFormat.BGR24.value,
            "poll_fps": self.poll_fps,
            "auth": "http-digest",
        }


@dataclass(frozen=True, slots=True)
class IsapiSourceStatistics:
    session_id: str
    host: str
    endpoint: str
    stream_type: str
    state: StreamState
    last_error_code: ErrorCode | None
    last_error_message: str | None
    last_error_detail: str | None
    last_error_at_unix_s: float | None
    frames_read: int
    frames_consumed: int
    dropped_stale_frames: int
    frames_overwritten: int
    frames_cleared: int
    bytes_received: int
    current_fps: float
    average_receive_fps: float
    last_frame_monotonic_ns: int | None
    last_frame_age_ms: float | None
    last_request_ms: float | None
    last_decode_ms: float | None
    reconnect_attempts: int
    reconnect_successes: int
    consecutive_failures: int
    total_failures: int
    segment: int
    width: int
    height: int
    pixel_format: str
    bytes_per_frame: int
    uptime_s: float

    def as_dict(self) -> dict[str, object]:
        return {
            "session_id": self.session_id,
            "host": self.host,
            "endpoint": self.endpoint,
            "stream_type": self.stream_type,
            "state": self.state.value,
            "last_error_code": (
                self.last_error_code.value if self.last_error_code else None
            ),
            "last_error_message": self.last_error_message,
            "last_error_detail": self.last_error_detail,
            "last_error_at_unix_s": self.last_error_at_unix_s,
            "frames_read": self.frames_read,
            "frames_consumed": self.frames_consumed,
            "dropped_stale_frames": self.dropped_stale_frames,
            "frames_overwritten": self.frames_overwritten,
            "frames_cleared": self.frames_cleared,
            "bytes_received": self.bytes_received,
            "current_fps": round(self.current_fps, 3),
            "average_receive_fps": round(self.average_receive_fps, 3),
            "last_frame_monotonic_ns": self.last_frame_monotonic_ns,
            "last_frame_age_ms": (
                round(self.last_frame_age_ms, 3)
                if self.last_frame_age_ms is not None
                else None
            ),
            "last_request_ms": (
                round(self.last_request_ms, 3)
                if self.last_request_ms is not None
                else None
            ),
            "last_decode_ms": (
                round(self.last_decode_ms, 3)
                if self.last_decode_ms is not None
                else None
            ),
            "reconnect_attempts": self.reconnect_attempts,
            "reconnect_successes": self.reconnect_successes,
            "consecutive_failures": self.consecutive_failures,
            "total_failures": self.total_failures,
            "segment": self.segment,
            "width": self.width,
            "height": self.height,
            "pixel_format": self.pixel_format,
            "bytes_per_frame": self.bytes_per_frame,
            "uptime_s": round(self.uptime_s, 3),
        }


class IsapiSnapshotSource:
    """Session-like source that polls and decodes ISAPI JPEG snapshots.

    The public methods intentionally mirror :class:`CameraSession`: callers use
    ``start()``, ``wait_until_streaming()``, ``get_latest_frame()``, and
    ``get_statistics()`` without depending on HTTP or image-library details.
    """

    def __init__(
        self,
        session_id: str,
        config: IsapiSnapshotConfig,
        sdk: RealtimeVideoSDK | None = None,
    ) -> None:
        self.session_id = session_id
        self.config = config
        self._sdk = sdk
        self._slot = LatestFrameSlot()
        self._condition = threading.Condition(threading.RLock())
        self._lifecycle_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False
        self._state = StreamState.STOPPED
        self._last_error: SDKErrorInfo | None = None
        self._last_error_at_unix_s: float | None = None
        self._frames_read = 0
        self._bytes_received = 0
        self._capture_timestamps: deque[float] = deque(maxlen=120)
        self._first_frame_monotonic: float | None = None
        self._last_frame_monotonic: float | None = None
        self._last_request_ms: float | None = None
        self._last_decode_ms: float | None = None
        self._reconnect_attempts = 0
        self._reconnect_successes = 0
        self._consecutive_failures = 0
        self._total_failures = 0
        self._segment = 0
        self._next_segment = 1
        self._next_sequence = 0
        self._started_monotonic: float | None = None
        self._stable_streaming_since: float | None = None
        self._awaiting_reconnect_success = False
        self._rng = random.Random()

    @property
    def closed(self) -> bool:
        with self._lifecycle_lock:
            return self._closed

    @property
    def last_error(self) -> SDKErrorInfo | None:
        with self._condition:
            return self._last_error

    def start(self) -> None:
        with self._lifecycle_lock:
            with self._condition:
                if self._closed:
                    raise _invalid("Cannot start a closed ISAPI snapshot source")
                if self._thread is not None and self._thread.is_alive():
                    return
                self._slot.clear(drop_pending=True)
                self._stop_event = threading.Event()
                self._thread = None
                self._consecutive_failures = 0
                self._reconnect_attempts = 0
                self._awaiting_reconnect_success = False
                self._stable_streaming_since = None
                self._started_monotonic = time.monotonic()
                self._segment = self._next_segment
                self._next_segment += 1
                self._state = StreamState.STARTING
                self._condition.notify_all()
                self._thread = threading.Thread(
                    target=self._run,
                    name=f"isapi-source-{self.session_id}",
                    daemon=True,
                )
                self._thread.start()

    def stop(self) -> None:
        with self._lifecycle_lock:
            with self._condition:
                thread = self._thread
                self._stop_event.set()
                if thread is not None and thread.is_alive():
                    self._state = StreamState.STOPPING
                    self._condition.notify_all()
            if (
                thread is not None
                and thread.is_alive()
                and thread is not threading.current_thread()
            ):
                timeout_s = max(
                    self.config.stop_timeout_s,
                    self.config.request_timeout_s + 0.5,
                )
                thread.join(timeout=timeout_s)
            with self._condition:
                if thread is None or not thread.is_alive():
                    self._thread = None
                    self._state = StreamState.STOPPED
                self._condition.notify_all()
            self._slot.clear(drop_pending=True)

    def close(self) -> None:
        with self._lifecycle_lock:
            if self._closed:
                return
            self.stop()
            self._closed = True
            self._slot.close()
        if self._sdk is not None:
            self._sdk._detach_isapi_source(self)

    def get_state(self) -> StreamState:
        with self._condition:
            return self._state

    def wait_until_streaming(self, timeout_s: float = 10.0) -> bool:
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._condition:
            while self._state not in (
                StreamState.STREAMING,
                StreamState.FAILED,
                StreamState.STOPPED,
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._condition.wait(remaining)
            return self._state is StreamState.STREAMING

    def get_latest_frame(self, timeout_ms: float = 1000.0) -> Frame | None:
        if timeout_ms < 0:
            raise _invalid(
                "timeout_ms must be non-negative", f"timeout_ms={timeout_ms}"
            )
        deadline = time.monotonic() + timeout_ms / 1000.0
        while True:
            with self._condition:
                terminal = self._state in (StreamState.STOPPED, StreamState.FAILED)
            if terminal and not self._slot.has_frame:
                return None
            remaining_ms = max(0.0, (deadline - time.monotonic()) * 1000.0)
            frame = self._slot.get_latest(min(remaining_ms, 50.0))
            if frame is not None:
                return frame
            if time.monotonic() >= deadline:
                return None

    def get_statistics(self) -> IsapiSourceStatistics:
        now = time.monotonic()
        slot_stats = self._slot.statistics()
        with self._condition:
            timestamps = [
                stamp
                for stamp in self._capture_timestamps
                if stamp >= now - 2.0
            ]
            current_fps = 0.0
            if len(timestamps) >= 2 and timestamps[-1] > timestamps[0]:
                current_fps = (len(timestamps) - 1) / (
                    timestamps[-1] - timestamps[0]
                )
            average_fps = 0.0
            if (
                self._first_frame_monotonic is not None
                and self._last_frame_monotonic is not None
                and self._last_frame_monotonic > self._first_frame_monotonic
            ):
                average_fps = (self._frames_read - 1) / (
                    self._last_frame_monotonic - self._first_frame_monotonic
                )
            age_ms = (
                max(0.0, (now - self._last_frame_monotonic) * 1000.0)
                if self._last_frame_monotonic is not None
                else None
            )
            uptime_s = (
                max(0.0, now - self._started_monotonic)
                if self._started_monotonic is not None
                else 0.0
            )
            return IsapiSourceStatistics(
                session_id=self.session_id,
                host=self.config.host,
                endpoint=self.config.url,
                stream_type=self.config.stream_type.value,
                state=self._state,
                last_error_code=(
                    self._last_error.code if self._last_error is not None else None
                ),
                last_error_message=(
                    self._last_error.message
                    if self._last_error is not None
                    else None
                ),
                last_error_detail=(
                    self._last_error.detail
                    if self._last_error is not None
                    else None
                ),
                last_error_at_unix_s=self._last_error_at_unix_s,
                frames_read=self._frames_read,
                frames_consumed=slot_stats.consumed,
                dropped_stale_frames=slot_stats.dropped_stale,
                frames_overwritten=slot_stats.overwritten,
                frames_cleared=slot_stats.cleared,
                bytes_received=self._bytes_received,
                current_fps=current_fps,
                average_receive_fps=average_fps,
                last_frame_monotonic_ns=(
                    int(self._last_frame_monotonic * 1_000_000_000)
                    if self._last_frame_monotonic is not None
                    else None
                ),
                last_frame_age_ms=age_ms,
                last_request_ms=self._last_request_ms,
                last_decode_ms=self._last_decode_ms,
                reconnect_attempts=self._reconnect_attempts,
                reconnect_successes=self._reconnect_successes,
                consecutive_failures=self._consecutive_failures,
                total_failures=self._total_failures,
                segment=self._segment,
                width=self.config.width,
                height=self.config.height,
                pixel_format=PixelFormat.BGR24.value,
                bytes_per_frame=frame_bytes(
                    PixelFormat.BGR24, self.config.width, self.config.height
                ),
                uptime_s=uptime_s,
            )

    def _redact(self, text: str | None) -> str | None:
        if text is None:
            return None
        return redact_text(text, (self.config.password,))[:300]

    def _record_failure(self, error: SDKError, *, retry: bool) -> tuple[bool, float]:
        delay = 0.0
        with self._condition:
            now = time.monotonic()
            self._stable_streaming_since = None
            self._consecutive_failures += 1
            self._total_failures += 1
            self._last_error = SDKErrorInfo(
                code=error.code,
                message=self._redact(error.message) or error.message,
                detail=self._redact(error.detail),
            )
            self._last_error_at_unix_s = time.time()
            policy = self.config.reconnect
            if (
                not retry
                or error.code in PERMANENT_ERROR_CODES
                or not policy.enabled
                or (
                    policy.max_attempts is not None
                    and self._reconnect_attempts >= policy.max_attempts
                )
            ):
                self._state = StreamState.FAILED
                self._condition.notify_all()
                return False, 0.0
            self._reconnect_attempts += 1
            self._awaiting_reconnect_success = True
            self._state = StreamState.RECONNECTING
            self._condition.notify_all()
            factor = self._rng.uniform(1.0 - policy.jitter, 1.0 + policy.jitter)
            delay = policy.delay_for(self._reconnect_attempts, factor)
        return True, delay

    def _run(self) -> None:
        try:
            import cv2
            import numpy
            import requests
            from requests.auth import HTTPDigestAuth
        except ImportError as exc:
            with self._condition:
                self._last_error = SDKErrorInfo(
                    code=ErrorCode.CONFIG_INVALID,
                    message="ISAPI snapshot dependencies are missing",
                    detail="install the 'isapi' or 'demo' optional dependencies",
                )
                self._last_error_at_unix_s = time.time()
                self._state = StreamState.FAILED
                self._condition.notify_all()
            return

        session: Any | None = None
        next_request_at = time.monotonic()
        while not self._stop_event.is_set():
            try:
                if session is None:
                    session = requests.Session()
                    session.auth = HTTPDigestAuth(
                        self.config.username, self.config.password
                    )
                    session.headers.update(
                        {"User-Agent": "hikvision-realtime-sdk-isapi/1.0"}
                    )
                request_started = time.perf_counter()
                response = session.get(
                    self.config.url,
                    timeout=(
                        min(3.0, self.config.request_timeout_s),
                        self.config.request_timeout_s,
                    ),
                )
                status = int(response.status_code)
                if status != 200:
                    if status in (401, 403):
                        raise SDKError(
                            ErrorCode.AUTH_FAILED,
                            "ISAPI authentication failed",
                            f"HTTP {status}",
                        )
                    if status == 404:
                        raise SDKError(
                            ErrorCode.STREAM_PATH_NOT_FOUND,
                            "ISAPI snapshot path was not found",
                            f"HTTP {status}",
                        )
                    raise SDKError(
                        ErrorCode.PIPE_READ_FAILED,
                        "ISAPI snapshot request failed",
                        f"HTTP {status}",
                    )
                decode_started = time.perf_counter()
                encoded = numpy.frombuffer(response.content, dtype=numpy.uint8)
                image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                decode_ms = (time.perf_counter() - decode_started) * 1000.0
                request_ms = (time.perf_counter() - request_started) * 1000.0
                if image is None:
                    raise SDKError(
                        ErrorCode.PIPE_READ_FAILED,
                        "ISAPI snapshot was not a decodable image",
                    )
                if image.shape[1] != self.config.width or image.shape[0] != self.config.height:
                    image = cv2.resize(
                        image,
                        (self.config.width, self.config.height),
                        interpolation=cv2.INTER_AREA,
                    )
                image = numpy.ascontiguousarray(image)
                now = time.monotonic()
                with self._condition:
                    if self._stop_event.is_set():
                        break
                    self._next_sequence += 1
                    frame = Frame(
                        session_id=self.session_id,
                        segment=self._segment,
                        sequence=self._next_sequence,
                        width=self.config.width,
                        height=self.config.height,
                        pixel_format=PixelFormat.BGR24,
                        stride=frame_stride(
                            PixelFormat.BGR24, self.config.width
                        ),
                        received_monotonic_ns=time.monotonic_ns(),
                        pixel_buffer=image.tobytes(),
                    )
                    self._frames_read += 1
                    self._bytes_received += len(response.content)
                    self._capture_timestamps.append(now)
                    if self._first_frame_monotonic is None:
                        self._first_frame_monotonic = now
                    self._last_frame_monotonic = now
                    self._last_request_ms = request_ms
                    self._last_decode_ms = decode_ms
                    if self._awaiting_reconnect_success:
                        self._reconnect_successes += 1
                        self._awaiting_reconnect_success = False
                    if self._stable_streaming_since is None:
                        self._stable_streaming_since = now
                    self._consecutive_failures = 0
                    self._last_error = None
                    self._state = StreamState.STREAMING
                    self._condition.notify_all()
                self._slot.publish(frame)
            except Exception as exc:
                if self._stop_event.is_set():
                    break
                if session is not None:
                    try:
                        session.close()
                    except Exception:
                        pass
                    session = None
                error = self._classify_exception(exc)
                retry, delay = self._record_failure(error, retry=True)
                if not retry:
                    break
                if self._stop_event.wait(delay):
                    break
                with self._condition:
                    self._segment = self._next_segment
                    self._next_segment += 1
                next_request_at = time.monotonic()
                continue

            with self._condition:
                stable = (
                    self._stable_streaming_since is not None
                    and time.monotonic() - self._stable_streaming_since
                    >= self.config.reconnect.stable_reset_s
                )
                if stable and self._reconnect_attempts:
                    self._reconnect_attempts = 0
            remaining = next_request_at + (1.0 / self.config.poll_fps) - time.monotonic()
            if remaining > 0.0:
                self._stop_event.wait(remaining)
            next_request_at = max(
                next_request_at + (1.0 / self.config.poll_fps),
                time.monotonic(),
            )

        if session is not None:
            try:
                session.close()
            except Exception:
                pass

    def _classify_exception(self, exc: Exception) -> SDKError:
        if isinstance(exc, SDKError):
            return SDKError(
                exc.code,
                self._redact(exc.message) or exc.message,
                self._redact(exc.detail),
            )
        type_name = type(exc).__name__.lower()
        detail = self._redact(f"{type(exc).__name__}: {exc}")
        if "timeout" in type_name:
            return SDKError(ErrorCode.CONNECT_TIMEOUT, "ISAPI request timed out", detail)
        if any(
            marker in type_name
            for marker in ("connection", "network", "proxy", "dns")
        ):
            return SDKError(
                ErrorCode.NETWORK_UNREACHABLE,
                "ISAPI endpoint is unreachable",
                detail,
            )
        return SDKError(
            ErrorCode.PIPE_READ_FAILED,
            "ISAPI snapshot capture failed",
            detail,
        )
