from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Iterable


class ErrorCode(str, Enum):
    CONFIG_INVALID = "CONFIG_INVALID"
    FFMPEG_NOT_FOUND = "FFMPEG_NOT_FOUND"
    FFMPEG_START_FAILED = "FFMPEG_START_FAILED"
    NETWORK_UNREACHABLE = "NETWORK_UNREACHABLE"
    CONNECT_TIMEOUT = "CONNECT_TIMEOUT"
    AUTH_FAILED = "AUTH_FAILED"
    STREAM_PATH_NOT_FOUND = "STREAM_PATH_NOT_FOUND"
    UNSUPPORTED_CODEC = "UNSUPPORTED_CODEC"
    NO_DATA_TIMEOUT = "NO_DATA_TIMEOUT"
    FRAME_SIZE_MISMATCH = "FRAME_SIZE_MISMATCH"
    PIPE_READ_FAILED = "PIPE_READ_FAILED"
    PROCESS_EXITED = "PROCESS_EXITED"
    RECONNECT_EXHAUSTED = "RECONNECT_EXHAUSTED"


class StreamState(str, Enum):
    STOPPED = "STOPPED"
    STARTING = "STARTING"
    CONNECTING = "CONNECTING"
    STREAMING = "STREAMING"
    RECONNECTING = "RECONNECTING"
    FAILED = "FAILED"
    STOPPING = "STOPPING"


PERMANENT_ERROR_CODES = frozenset(
    {
        ErrorCode.CONFIG_INVALID,
        ErrorCode.FFMPEG_NOT_FOUND,
        ErrorCode.FFMPEG_START_FAILED,
        ErrorCode.AUTH_FAILED,
        ErrorCode.STREAM_PATH_NOT_FOUND,
        ErrorCode.UNSUPPORTED_CODEC,
        ErrorCode.FRAME_SIZE_MISMATCH,
    }
)


@dataclass(frozen=True, slots=True)
class SDKErrorInfo:
    code: ErrorCode
    message: str
    detail: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {"code": self.code.value, "message": self.message, "detail": self.detail}


class SDKError(RuntimeError):
    def __init__(
        self,
        code: ErrorCode,
        message: str,
        detail: str | None = None,
    ) -> None:
        self.code = code
        self.message = message
        self.detail = detail
        text = f"{code.value}: {message}"
        if detail:
            text = f"{text} ({detail})"
        super().__init__(text)

    def as_info(self) -> SDKErrorInfo:
        return SDKErrorInfo(self.code, self.message, self.detail)


_URL_CREDENTIALS_RE = re.compile(r"(rtsp://)[^\s/\r\n]*@", re.IGNORECASE)
_BASIC_AUTH_RE = re.compile(r"(Authorization:\s*Basic\s+)[A-Za-z0-9+/=]+", re.IGNORECASE)


def redact_text(text: str, secrets: Iterable[str] = ()) -> str:
    """Remove credentials and caller-provided secrets from diagnostic text."""
    redacted = _URL_CREDENTIALS_RE.sub(r"\1***:***@", text)
    redacted = _BASIC_AUTH_RE.sub(r"\1***", redacted)
    for secret in secrets:
        if secret:
            redacted = redacted.replace(secret, "***")
    return redacted


def classify_ffmpeg_text(lines: Iterable[str]) -> ErrorCode | None:
    """Map common FFmpeg diagnostics to the stable public error taxonomy."""
    text = "\n".join(lines).lower()
    if not text:
        return None

    if any(
        marker in text
        for marker in (
            "401 unauthorized",
            "403 forbidden",
            "method describe failed: 401",
            "method describe failed: 403",
            "authentication failed",
            "authorization failed",
        )
    ):
        return ErrorCode.AUTH_FAILED

    if any(
        marker in text
        for marker in (
            "404 not found",
            "method describe failed: 404",
            "stream not found",
            "no such stream",
        )
    ):
        return ErrorCode.STREAM_PATH_NOT_FOUND

    if any(
        marker in text
        for marker in (
            "unknown decoder",
            "decoder is not found",
            "decoder not found",
            "could not find codec parameters",
            "unsupported codec",
            "error while opening decoder",
            "decoding requested, but no decoder",
        )
    ):
        return ErrorCode.UNSUPPORTED_CODEC

    if any(
        marker in text
        for marker in (
            "option not found",
            "unrecognized option",
            "protocol not found",
        )
    ):
        return ErrorCode.FFMPEG_START_FAILED

    if any(
        marker in text
        for marker in (
            "network is unreachable",
            "no route to host",
            "connection refused",
            "failed to resolve hostname",
            "name or service not known",
            "temporary failure in name resolution",
        )
    ):
        return ErrorCode.NETWORK_UNREACHABLE

    if any(
        marker in text
        for marker in (
            "connection timed out",
            "operation timed out",
            "connection timeout",
            "timed out",
        )
    ):
        return ErrorCode.CONNECT_TIMEOUT

    return None

