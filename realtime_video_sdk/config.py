from __future__ import annotations

import ipaddress
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any
from urllib.parse import quote

from .errors import ErrorCode, SDKError
from .frames import PixelFormat, frame_bytes


class RtspTransport(str, Enum):
    TCP = "tcp"
    UDP = "udp"


class StreamType(str, Enum):
    MAIN = "main"
    SUB = "sub"


_LOG_LEVELS = frozenset(
    {"quiet", "panic", "fatal", "error", "warning", "info", "verbose", "debug", "trace"}
)
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_HOST_FORBIDDEN_RE = re.compile(r"[\s/@?#\[\]]")
_DEVICE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_PATH_SAFE_RE = re.compile(r"^/[^\s#\x00-\x1f\x7f]*$")
_DECIMAL_RE = re.compile(r"^\d+$")
_SIZE_RE = re.compile(r"^\d+[kKmMgG]?$")
_FLAGS_RE = re.compile(r"^[A-Za-z0-9_+]+$")
_MEDIA_TYPES_RE = re.compile(r"^(?:video|audio|data)(?:\+(?:video|audio|data))*$")

_EXTRA_OPTION_RULES: dict[str, re.Pattern[str]] = {
    "probesize": _SIZE_RE,
    "analyzeduration": _SIZE_RE,
    "fflags": _FLAGS_RE,
    "flags": _FLAGS_RE,
    "threads": _DECIMAL_RE,
    "thread_type": re.compile(r"^(?:auto|slice|frame)(?:\+(?:auto|slice|frame))*$"),
    "max_delay": _SIZE_RE,
    "buffer_size": _SIZE_RE,
    "rtsp_flags": re.compile(
        r"^(?:prefer_tcp|listen|filter_src|satip_raw)(?:\+(?:prefer_tcp|listen|filter_src|satip_raw))*$"
    ),
    "allowed_media_types": _MEDIA_TYPES_RE,
    "listen_timeout": _SIZE_RE,
    "reorder_queue_size": _DECIMAL_RE,
}


def _invalid(message: str, detail: str | None = None) -> SDKError:
    return SDKError(ErrorCode.CONFIG_INVALID, message, detail)


@dataclass(frozen=True, slots=True)
class ReconnectPolicy:
    enabled: bool = True
    max_attempts: int | None = 5
    initial_delay_s: float = 0.5
    max_delay_s: float = 30.0
    multiplier: float = 2.0
    jitter: float = 0.2
    stable_reset_s: float = 30.0

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise _invalid("reconnect.enabled must be bool")
        if self.max_attempts is not None and (
            isinstance(self.max_attempts, bool)
            or not isinstance(self.max_attempts, int)
            or self.max_attempts < 0
        ):
            raise _invalid("reconnect.max_attempts must be non-negative or None")
        for name, value in (
            ("initial_delay_s", self.initial_delay_s),
            ("max_delay_s", self.max_delay_s),
            ("multiplier", self.multiplier),
            ("jitter", self.jitter),
            ("stable_reset_s", self.stable_reset_s),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise _invalid(f"reconnect.{name} must be numeric")
        if self.initial_delay_s < 0 or self.max_delay_s < 0:
            raise _invalid("Reconnect delays must be non-negative")
        if self.max_delay_s < self.initial_delay_s:
            raise _invalid("reconnect.max_delay_s must be >= initial_delay_s")
        if self.multiplier < 1:
            raise _invalid("reconnect.multiplier must be >= 1")
        if not 0 <= self.jitter <= 1:
            raise _invalid("reconnect.jitter must be between 0 and 1")
        if self.stable_reset_s < 0:
            raise _invalid("reconnect.stable_reset_s must be non-negative")

    def delay_for(self, failure_number: int, factor: float) -> float:
        exponent = max(0, failure_number - 1)
        base = min(self.max_delay_s, self.initial_delay_s * (self.multiplier**exponent))
        return max(0.0, min(self.max_delay_s, base * factor))


@dataclass(frozen=True, slots=True)
class CameraConfig:
    device_id: str
    host: str
    username: str
    password: str = field(repr=False)
    display_name: str = ""
    port: int = 554
    channel: int = 1
    stream_type: StreamType = StreamType.SUB
    rtsp_path: str | None = None
    width: int = 640
    height: int = 360
    pixel_format: PixelFormat = PixelFormat.BGR24
    rtsp_transport: RtspTransport = RtspTransport.TCP
    connect_timeout_s: float = 10.0
    no_data_timeout_s: float = 10.0
    stop_grace_s: float = 2.0
    log_level: str = "warning"
    ffmpeg_path: str | None = None
    extra_input_options: Mapping[str, str | int] = field(default_factory=dict)
    reconnect: ReconnectPolicy = field(default_factory=ReconnectPolicy)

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

        normalized_host = self._normalize_host(self.host)
        object.__setattr__(self, "host", normalized_host)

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
            pixel_format = PixelFormat(self.pixel_format)
            rtsp_transport = RtspTransport(self.rtsp_transport)
        except (TypeError, ValueError) as exc:
            raise _invalid("An enum configuration value is invalid", str(exc)) from exc
        object.__setattr__(self, "stream_type", stream_type)
        object.__setattr__(self, "pixel_format", pixel_format)
        object.__setattr__(self, "rtsp_transport", rtsp_transport)

        if self.rtsp_path is not None:
            if not isinstance(self.rtsp_path, str) or not _PATH_SAFE_RE.fullmatch(
                self.rtsp_path
            ):
                raise _invalid("rtsp_path must start with '/' and contain no whitespace or '#'")

        if (
            isinstance(self.width, bool)
            or isinstance(self.height, bool)
            or not isinstance(self.width, int)
            or not isinstance(self.height, int)
        ):
            raise _invalid("width and height must be integers")
        frame_bytes(pixel_format, self.width, self.height)

        for name, value in (
            ("connect_timeout_s", self.connect_timeout_s),
            ("no_data_timeout_s", self.no_data_timeout_s),
            ("stop_grace_s", self.stop_grace_s),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value <= 0
            ):
                raise _invalid(f"{name} must be positive")

        if self.log_level not in _LOG_LEVELS:
            raise _invalid(
                "log_level is not supported",
                f"allowed={sorted(_LOG_LEVELS)}",
            )
        if self.ffmpeg_path is not None and (
            not isinstance(self.ffmpeg_path, str) or not self.ffmpeg_path
        ):
            raise _invalid("ffmpeg_path must be a non-empty string or None")
        if not isinstance(self.reconnect, ReconnectPolicy):
            raise _invalid("reconnect must be a ReconnectPolicy")

        if not isinstance(self.extra_input_options, Mapping):
            raise _invalid("extra_input_options must be a mapping")
        normalized_options: dict[str, str] = {}
        for raw_key, raw_value in self.extra_input_options.items():
            key = str(raw_key).lstrip("-")
            rule = _EXTRA_OPTION_RULES.get(key)
            if rule is None:
                raise _invalid(
                    "extra FFmpeg option is not allowlisted",
                    f"option={raw_key!r}",
                )
            if isinstance(raw_value, bool) or not isinstance(raw_value, (str, int)):
                raise _invalid(
                    "extra FFmpeg option value must be a string or integer",
                    f"option={key}, value_type={type(raw_value).__name__}",
                )
            value = str(raw_value)
            if not value or len(value) > 128 or not rule.fullmatch(value):
                raise _invalid(
                    "extra FFmpeg option value failed validation",
                    f"option={key}, value={value!r}",
                )
            normalized_options[key] = value
        object.__setattr__(
            self, "extra_input_options", MappingProxyType(normalized_options)
        )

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
    def effective_rtsp_path(self) -> str:
        if self.rtsp_path is not None:
            return self.rtsp_path
        suffix = "1" if self.stream_type is StreamType.MAIN else "2"
        return f"/Streaming/Channels/{self.channel}0{suffix}"

    @property
    def url(self) -> str:
        return RtspUriBuilder(self).build()

    @property
    def redacted_url(self) -> str:
        return RtspUriBuilder(self).build_redacted()

    @property
    def bytes_per_frame(self) -> int:
        return frame_bytes(self.pixel_format, self.width, self.height)

    def to_dict(self, *, redact: bool = True) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "display_name": self.display_name,
            "host": self.host,
            "port": self.port,
            "channel": self.channel,
            "stream_type": self.stream_type.value,
            "rtsp_path": self.effective_rtsp_path,
            "url": self.redacted_url if redact else self.url,
            "width": self.width,
            "height": self.height,
            "pixel_format": self.pixel_format.value,
            "rtsp_transport": self.rtsp_transport.value,
            "bytes_per_frame": self.bytes_per_frame,
        }


class RtspUriBuilder:
    def __init__(self, config: CameraConfig) -> None:
        self._config = config

    @property
    def _host_literal(self) -> str:
        host = self._config.host
        return f"[{host}]" if ":" in host else host

    def build(self) -> str:
        userinfo = (
            f"{quote(self._config.username, safe='')}:"
            f"{quote(self._config.password, safe='')}"
        )
        return (
            f"rtsp://{userinfo}@{self._host_literal}:{self._config.port}"
            f"{self._config.effective_rtsp_path}"
        )

    def build_redacted(self) -> str:
        return (
            f"rtsp://***:***@{self._host_literal}:{self._config.port}"
            f"{self._config.effective_rtsp_path}"
        )
