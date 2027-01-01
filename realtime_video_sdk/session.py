from __future__ import annotations

import logging
import random
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .config import CameraConfig
from .errors import (
    PERMANENT_ERROR_CODES,
    ErrorCode,
    SDKError,
    SDKErrorInfo,
    StreamState,
    classify_ffmpeg_text,
    redact_text,
)
from .frames import Frame, FrameReader, LatestFrameSlot
from .process import ProcessHandle, ProcessLauncher

if TYPE_CHECKING:
    from .sdk import RealtimeVideoSDK

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SessionStatistics:
    session_id: str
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
    bytes_read: int
    current_fps: float
    average_receive_fps: float
    last_frame_monotonic_ns: int | None
    last_frame_age_ms: float | None
    reconnect_attempts: int
    reconnect_successes: int
    consecutive_failures: int
    total_failures: int
    segment: int
    process_exit_code: int | None
    last_stderr_summary: str | None
    width: int
    height: int
    pixel_format: str
    bytes_per_frame: int
    uptime_s: float

    def as_dict(self) -> dict[str, object]:
        return {
            "session_id": self.session_id,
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
            "bytes_read": self.bytes_read,
            "current_fps": round(self.current_fps, 3),
            "average_receive_fps": round(self.average_receive_fps, 3),
            "last_frame_monotonic_ns": self.last_frame_monotonic_ns,
            "last_frame_age_ms": (
                round(self.last_frame_age_ms, 3)
                if self.last_frame_age_ms is not None
                else None
            ),
            "reconnect_attempts": self.reconnect_attempts,
            "reconnect_successes": self.reconnect_successes,
            "consecutive_failures": self.consecutive_failures,
            "total_failures": self.total_failures,
            "segment": self.segment,
            "process_exit_code": self.process_exit_code,
            "last_stderr_summary": self.last_stderr_summary,
            "width": self.width,
            "height": self.height,
            "pixel_format": self.pixel_format,
            "bytes_per_frame": self.bytes_per_frame,
            "uptime_s": round(self.uptime_s, 3),
        }


class _Attempt:
    def __init__(self, segment: int, is_reconnect: bool) -> None:
        self.segment = segment
        self.is_reconnect = is_reconnect
        self.started_monotonic = time.monotonic()
        self.stream_started_monotonic: float | None = None
        self.last_frame_monotonic: float | None = None
        self.handle: ProcessHandle | None = None
        self.watchdog_thread: threading.Thread | None = None
        self.stop_watchdog = threading.Event()
        self.terminate_event = threading.Event()
        self.lock = threading.Lock()
        self.stderr_lines: deque[str] = deque(maxlen=8)
        self.requested_error: ErrorCode | None = None
        self.watchdog_error: ErrorCode | None = None
        self.exit_code: int | None = None
        self.stable_reset_done = False
        self.reconnect_marked = False


class CameraSession:
    """Owns one camera's process, frame reader, state machine, and reconnect loop."""

    def __init__(
        self,
        session_id: str,
        config: CameraConfig,
        launcher: ProcessLauncher,
        sdk: RealtimeVideoSDK | None = None,
    ) -> None:
        self.session_id = session_id
        self.config = config
        self._launcher = launcher
        self._sdk = sdk
        self._logger = logger.getChild(session_id)
        self._slot = LatestFrameSlot()
        self._condition = threading.Condition(threading.RLock())
        self._lifecycle_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._active_attempt: _Attempt | None = None
        self._closed = False
        self._rng = random.Random()

        self._state = StreamState.STOPPED
        self._last_error: SDKErrorInfo | None = None
        self._last_error_at_unix_s: float | None = None
        self._frames_read = 0
        self._bytes_read = 0
        self._frame_timestamps: deque[float] = deque(maxlen=120)
        self._first_frame_monotonic: float | None = None
        self._last_frame_monotonic: float | None = None
        self._reconnect_attempts = 0
        self._reconnect_successes = 0
        self._consecutive_failures = 0
        self._total_failures = 0
        self._segment = 0
        self._next_segment = 1
        self._process_exit_code: int | None = None
        self._last_stderr_summary: str | None = None
        self._next_sequence = 0
        self._started_monotonic: float | None = None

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
                    raise SDKError(
                        ErrorCode.CONFIG_INVALID,
                        "Cannot start a closed camera session",
                    )
                if self._thread is not None and self._thread.is_alive():
                    return
                self._slot.clear(drop_pending=True)
                self._stop_event = threading.Event()
                self._thread = None
                self._active_attempt = None
                self._consecutive_failures = 0
                self._started_monotonic = time.monotonic()
                self._set_state_locked(StreamState.STARTING)
                self._thread = threading.Thread(
                    target=self._run,
                    name=f"camera-session-{self.session_id}",
                    daemon=True,
                )
                self._thread.start()

    def stop(self) -> None:
        with self._lifecycle_lock:
            with self._condition:
                thread = self._thread
                active = self._active_attempt
                self._stop_event.set()
                if thread is not None and thread.is_alive():
                    self._set_state_locked(StreamState.STOPPING)
            if active is not None and active.handle is not None:
                active.handle.terminate()
            if (
                thread is not None
                and thread.is_alive()
                and thread is not threading.current_thread()
            ):
                thread.join(timeout=max(3.0, self.config.stop_grace_s + 3.0))
                if thread.is_alive() and active is not None and active.handle is not None:
                    active.handle.kill()
                    thread.join(timeout=2.0)
            with self._condition:
                if thread is None or not thread.is_alive():
                    self._thread = None
                    self._active_attempt = None
                    self._set_state_locked(StreamState.STOPPED)
            self._slot.clear(drop_pending=True)

    def close(self) -> None:
        with self._lifecycle_lock:
            if self._closed:
                return
            self.stop()
            self._closed = True
            self._slot.close()
        if self._sdk is not None:
            self._sdk._detach_session(self)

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
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return self._state is StreamState.STREAMING

    def get_latest_frame(self, timeout_ms: float = 1000.0) -> Frame | None:
        if timeout_ms < 0:
            raise SDKError(
                ErrorCode.CONFIG_INVALID,
                "timeout_ms must be non-negative",
                f"timeout_ms={timeout_ms}",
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

    def get_statistics(self) -> SessionStatistics:
        with self._condition:
            state = self._state
            last_error = self._last_error
            last_error_at = self._last_error_at_unix_s
            frames_read = self._frames_read
            bytes_read = self._bytes_read
            timestamps = list(self._frame_timestamps)
            first_frame = self._first_frame_monotonic
            last_frame = self._last_frame_monotonic
            reconnect_attempts = self._reconnect_attempts
            reconnect_successes = self._reconnect_successes
            consecutive_failures = self._consecutive_failures
            total_failures = self._total_failures
            segment = self._segment
            process_exit_code = self._process_exit_code
            stderr_summary = self._last_stderr_summary
            started = self._started_monotonic

        now = time.monotonic()
        current_fps = 0.0
        if len(timestamps) >= 2 and timestamps[-1] > timestamps[0]:
            current_fps = (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])
        average_fps = 0.0
        if frames_read >= 2 and first_frame is not None and now > first_frame:
            average_fps = (frames_read - 1) / (now - first_frame)

        slot_stats = self._slot.statistics()
        return SessionStatistics(
            session_id=self.session_id,
            state=state,
            last_error_code=last_error.code if last_error else None,
            last_error_message=last_error.message if last_error else None,
            last_error_detail=last_error.detail if last_error else None,
            last_error_at_unix_s=last_error_at,
            frames_read=frames_read,
            frames_consumed=slot_stats.consumed,
            dropped_stale_frames=slot_stats.dropped_stale,
            frames_overwritten=slot_stats.overwritten,
            frames_cleared=slot_stats.cleared,
            bytes_read=bytes_read,
            current_fps=current_fps,
            average_receive_fps=average_fps,
            last_frame_monotonic_ns=(
                last_frame * 1_000_000_000 if last_frame is not None else None
            ),
            last_frame_age_ms=(
                (now - last_frame) * 1000.0 if last_frame is not None else None
            ),
            reconnect_attempts=reconnect_attempts,
            reconnect_successes=reconnect_successes,
            consecutive_failures=consecutive_failures,
            total_failures=total_failures,
            segment=segment,
            process_exit_code=process_exit_code,
            last_stderr_summary=stderr_summary,
            width=self.config.width,
            height=self.config.height,
            pixel_format=self.config.pixel_format.value,
            bytes_per_frame=self.config.bytes_per_frame,
            uptime_s=max(0.0, now - started) if started is not None else 0.0,
        )

    def _set_state_locked(self, state: StreamState) -> None:
        self._state = state
        self._condition.notify_all()

    def _build_command(self) -> list[str]:
        cfg = self.config
        args = [
            self._launcher.executable,
            "-hide_banner",
            "-nostdin",
            "-nostats",
            "-loglevel",
            cfg.log_level,
            "-rtsp_transport",
            cfg.rtsp_transport.value,
            "-timeout",
            str(max(1, int(cfg.connect_timeout_s * 1_000_000))),
        ]
        for key, value in cfg.extra_input_options.items():
            args.extend((f"-{key}", value))
        args.extend(
            [
                "-i",
                cfg.url,
                "-map",
                "0:v:0",
                "-an",
                "-sn",
                "-dn",
                "-vf",
                f"scale={cfg.width}:{cfg.height}:flags=bilinear",
                "-pix_fmt",
                cfg.pixel_format.value,
                "-fps_mode",
                "passthrough",
                "-c:v",
                "rawvideo",
                "-f",
                "rawvideo",
                "pipe:1",
            ]
        )
        return args

    def _run(self) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    attempt = self._start_attempt()
                except SDKError as exc:
                    detail = redact_text(exc.detail or "", (self.config.password,))[:300]
                    delay, keep_going = self._record_failure(exc.code, detail)
                    if not keep_going:
                        return
                    if self._stop_event.wait(delay):
                        return
                    continue

                frame_error: tuple[ErrorCode, str | None] | None = None
                try:
                    frame_error = self._consume_attempt(attempt)
                finally:
                    self._teardown_attempt(attempt)

                if self._stop_event.is_set():
                    return

                code, detail = self._classify_attempt_failure(attempt, frame_error)
                delay, keep_going = self._record_failure(code, detail)
                if not keep_going:
                    return
                if self._stop_event.wait(delay):
                    return
        finally:
            with self._condition:
                self._active_attempt = None
                if self._state not in (StreamState.FAILED, StreamState.STOPPED):
                    self._set_state_locked(StreamState.STOPPED)

    def _start_attempt(self) -> _Attempt:
        with self._condition:
            self._set_state_locked(StreamState.CONNECTING)
            segment = self._next_segment
            self._next_segment += 1
            self._segment = segment
            is_reconnect = self._reconnect_attempts > 0
        attempt = _Attempt(segment=segment, is_reconnect=is_reconnect)

        def on_stderr_line(raw_line: str) -> None:
            safe_line = redact_text(raw_line, (self.config.password,))[:1000]
            with attempt.lock:
                attempt.stderr_lines.append(safe_line)
            classified = classify_ffmpeg_text((safe_line,))
            if classified in PERMANENT_ERROR_CODES:
                with attempt.lock:
                    if attempt.requested_error is None:
                        attempt.requested_error = classified
                attempt.terminate_event.set()
            self._logger.debug("ffmpeg[%s]: %s", self.config.device_id, safe_line)

        handle = self._launcher.start(self._build_command(), on_stderr_line)
        attempt.handle = handle
        with self._condition:
            self._active_attempt = attempt

        attempt.watchdog_thread = threading.Thread(
            target=self._watchdog,
            args=(attempt,),
            name=f"camera-watchdog-{self.session_id}-{segment}",
            daemon=True,
        )
        attempt.watchdog_thread.start()
        return attempt

    def _watchdog(self, attempt: _Attempt) -> None:
        handle = attempt.handle
        if handle is None:
            return
        poll_s = min(
            0.1,
            max(0.01, min(self.config.connect_timeout_s, self.config.no_data_timeout_s) / 8),
        )
        while not attempt.stop_watchdog.is_set():
            if attempt.terminate_event.wait(poll_s):
                if not attempt.stop_watchdog.is_set():
                    handle.terminate()
                return
            if handle.poll() is not None:
                return
            now = time.monotonic()
            with attempt.lock:
                last_frame = attempt.last_frame_monotonic
            anchor = last_frame if last_frame is not None else attempt.started_monotonic
            if last_frame is not None:
                timeout_s = self.config.no_data_timeout_s
                timeout_code = ErrorCode.NO_DATA_TIMEOUT
            else:
                timeout_s = self.config.connect_timeout_s
                timeout_code = ErrorCode.CONNECT_TIMEOUT
            if now - anchor > timeout_s:
                with attempt.lock:
                    attempt.watchdog_error = timeout_code
                handle.terminate()
                return

    def _consume_attempt(
        self, attempt: _Attempt
    ) -> tuple[ErrorCode, str | None] | None:
        handle = attempt.handle
        if handle is None:
            return ErrorCode.PROCESS_EXITED, "FFmpeg process was not started"

        reader = FrameReader(
            stream=handle.stdout,
            session_id=self.session_id,
            segment=attempt.segment,
            width=self.config.width,
            height=self.config.height,
            pixel_format=self.config.pixel_format,
            start_sequence=self._next_sequence,
        )

        while not self._stop_event.is_set():
            try:
                frame = reader.read_frame()
            except SDKError as exc:
                if self._stop_event.is_set():
                    return None
                return exc.code, exc.detail
            except (OSError, ValueError) as exc:
                if self._stop_event.is_set():
                    return None
                return ErrorCode.PIPE_READ_FAILED, redact_text(
                    str(exc), (self.config.password,)
                )[:300]

            if frame is None:
                return None

            now = time.monotonic()
            with attempt.lock:
                first_frame = attempt.stream_started_monotonic is None
                if first_frame:
                    attempt.stream_started_monotonic = now
                attempt.last_frame_monotonic = now

            self._next_sequence = frame.sequence + 1
            self._record_frame(frame)
            self._slot.publish(frame)
            self._maybe_reset_backoff(attempt, now)
        return None

    def _record_frame(self, frame: Frame) -> None:
        now = time.monotonic()
        with self._condition:
            if self._first_frame_monotonic is None:
                self._first_frame_monotonic = now
            self._frames_read += 1
            self._bytes_read += frame.bytes_per_frame
            self._frame_timestamps.append(now)
            self._last_frame_monotonic = now
            if self._state is not StreamState.STREAMING:
                self._set_state_locked(StreamState.STREAMING)
            attempt = self._active_attempt
            if attempt is not None and attempt.stream_started_monotonic is not None:
                if attempt.is_reconnect and not attempt.reconnect_marked:
                    self._reconnect_successes += 1
                    attempt.reconnect_marked = True
            self._condition.notify_all()

    def _maybe_reset_backoff(self, attempt: _Attempt, now: float) -> None:
        with attempt.lock:
            if attempt.stable_reset_done or attempt.stream_started_monotonic is None:
                return
            if (
                now - attempt.stream_started_monotonic
                < self.config.reconnect.stable_reset_s
            ):
                return
            attempt.stable_reset_done = True
        with self._condition:
            if self._consecutive_failures:
                self._consecutive_failures = 0

    def _teardown_attempt(self, attempt: _Attempt) -> None:
        handle = attempt.handle
        attempt.stop_watchdog.set()
        attempt.terminate_event.set()
        if attempt.watchdog_thread is not None:
            attempt.watchdog_thread.join(timeout=1.0)
        if handle is None:
            return
        if handle.poll() is None:
            handle.stop(self.config.stop_grace_s)
        else:
            handle.wait(timeout=0.2)
        handle.join_stderr(timeout=1.0)
        attempt.exit_code = handle.returncode
        with attempt.lock:
            lines = list(attempt.stderr_lines)
            summary = redact_text("\n".join(lines), (self.config.password,))[:1600]
        with self._condition:
            self._process_exit_code = attempt.exit_code
            self._last_stderr_summary = summary or None
            if self._active_attempt is attempt:
                self._active_attempt = None
        handle.close()

    def _classify_attempt_failure(
        self,
        attempt: _Attempt,
        frame_error: tuple[ErrorCode, str | None] | None,
    ) -> tuple[ErrorCode, str]:
        with attempt.lock:
            requested = attempt.requested_error
            watchdog = attempt.watchdog_error
            lines = list(attempt.stderr_lines)
        last_line = lines[-1][:300] if lines else None

        if requested is not None:
            return requested, last_line or "FFmpeg reported a permanent error"
        if watchdog is not None:
            if watchdog is ErrorCode.CONNECT_TIMEOUT:
                return watchdog, (
                    f"no frame received within {self.config.connect_timeout_s:g}s"
                )
            return watchdog, (
                f"stream produced no frame for {self.config.no_data_timeout_s:g}s"
            )
        classified = classify_ffmpeg_text(lines)
        if classified is not None:
            return classified, last_line or "FFmpeg diagnostic matched a known error"
        if frame_error is not None:
            return frame_error[0], frame_error[1] or "frame pipe read failed"
        return (
            ErrorCode.PROCESS_EXITED,
            f"FFmpeg exited with code {attempt.exit_code}",
        )

    def _record_failure(self, code: ErrorCode, detail: str) -> tuple[float, bool]:
        policy = self.config.reconnect
        jitter_factor = (
            self._rng.uniform(1.0 - policy.jitter, 1.0 + policy.jitter)
            if policy.jitter
            else 1.0
        )
        with self._condition:
            self._total_failures += 1
            self._consecutive_failures += 1
            failure_number = self._consecutive_failures
            self._last_error = SDKErrorInfo(code, "FFmpeg capture failed", detail or None)
            self._last_error_at_unix_s = time.time()

            permanent = code in PERMANENT_ERROR_CODES
            within_limit = (
                policy.max_attempts is None
                or failure_number <= policy.max_attempts
            )
            can_retry = policy.enabled and not permanent and within_limit
            if not can_retry:
                if (
                    policy.enabled
                    and not permanent
                    and policy.max_attempts is not None
                    and self._reconnect_attempts > 0
                ):
                    previous = code.value
                    self._last_error = SDKErrorInfo(
                        ErrorCode.RECONNECT_EXHAUSTED,
                        "Reconnect attempts were exhausted",
                        f"last_error={previous}: {detail}",
                    )
                self._set_state_locked(StreamState.FAILED)
                return 0.0, False

            delay = policy.delay_for(failure_number, jitter_factor)
            self._reconnect_attempts += 1
            self._set_state_locked(StreamState.RECONNECTING)
            return delay, True
