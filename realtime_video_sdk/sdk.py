from __future__ import annotations

import atexit
import itertools
import threading
from dataclasses import dataclass
from typing import Callable

from .config import CameraConfig
from .errors import ErrorCode, SDKError
from .isapi import IsapiSnapshotConfig, IsapiSnapshotSource
from .process import FFmpegInfo, ProcessLauncher
from .session import CameraSession
from .version import SDK_VERSION

LauncherFactory = Callable[[str], ProcessLauncher]


@dataclass(frozen=True, slots=True)
class SDKOptions:
    ffmpeg_path: str = "ffmpeg"
    min_ffmpeg_version: tuple[int, int] | tuple[int, int, int] = (5, 0)
    register_atexit: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.ffmpeg_path, str) or not self.ffmpeg_path:
            raise SDKError(
                ErrorCode.CONFIG_INVALID,
                "SDKOptions.ffmpeg_path must be a non-empty string",
            )
        version = self.min_ffmpeg_version
        if (
            not isinstance(version, tuple)
            or len(version) not in (2, 3)
            or any(
                isinstance(part, bool)
                or not isinstance(part, int)
                or part < 0
                for part in version
            )
        ):
            raise SDKError(
                ErrorCode.CONFIG_INVALID,
                "SDKOptions.min_ffmpeg_version must be a 2- or 3-integer tuple",
            )
        if not isinstance(self.register_atexit, bool):
            raise SDKError(
                ErrorCode.CONFIG_INVALID,
                "SDKOptions.register_atexit must be bool",
            )


@dataclass(frozen=True, slots=True)
class InitializeResult:
    sdk_version: str
    ffmpeg_executable: str
    ffmpeg_version: str
    ffmpeg_version_tuple: tuple[int, ...] | None

    def as_dict(self) -> dict[str, object]:
        return {
            "sdk_version": self.sdk_version,
            "ffmpeg_executable": self.ffmpeg_executable,
            "ffmpeg_version": self.ffmpeg_version,
            "ffmpeg_version_tuple": self.ffmpeg_version_tuple,
        }


class RealtimeVideoSDK:
    """Lifecycle owner for multiple isolated RTSP camera sessions."""

    def __init__(
        self,
        options: SDKOptions | None = None,
        *,
        _launcher_factory: LauncherFactory | None = None,
    ) -> None:
        self._options = options
        self._launcher_factory: LauncherFactory = (
            _launcher_factory or ProcessLauncher
        )
        self._lock = threading.RLock()
        self._default_launcher: ProcessLauncher | None = None
        self._session_launchers: dict[str, ProcessLauncher] = {}
        self._ffmpeg_info: FFmpegInfo | None = None
        self._sessions: dict[str, CameraSession] = {}
        self._isapi_sources: dict[str, IsapiSnapshotSource] = {}
        self._session_ids = itertools.count(1)
        self._initialized = False
        self._atexit_registered = False
        self._result: InitializeResult | None = None

    def initialize(self, options: SDKOptions | None = None) -> InitializeResult:
        with self._lock:
            if self._initialized and self._result is not None:
                return self._result
            selected = options or self._options or SDKOptions()
            if not isinstance(selected, SDKOptions):
                raise SDKError(
                    ErrorCode.CONFIG_INVALID,
                    "initialize(options) expects SDKOptions",
                )
            launcher = self._launcher_factory(selected.ffmpeg_path)
            info = launcher.probe_version(selected.min_ffmpeg_version)
            self._options = selected
            self._default_launcher = launcher
            self._session_launchers.clear()
            self._ffmpeg_info = info
            self._initialized = True
            self._result = InitializeResult(
                sdk_version=SDK_VERSION,
                ffmpeg_executable=info.executable,
                ffmpeg_version=info.version,
                ffmpeg_version_tuple=info.version_tuple,
            )
            if selected.register_atexit:
                atexit.register(self.shutdown)
                self._atexit_registered = True
            return self._result

    def open_session(self, camera_config: CameraConfig) -> CameraSession:
        if not isinstance(camera_config, CameraConfig):
            raise SDKError(
                ErrorCode.CONFIG_INVALID,
                "open_session expects CameraConfig",
            )
        with self._lock:
            if not self._initialized or self._default_launcher is None:
                raise SDKError(
                    ErrorCode.CONFIG_INVALID,
                    "SDK is not initialized; call initialize() first",
                )
            options = self._options or SDKOptions()
            if camera_config.ffmpeg_path is None:
                launcher = self._default_launcher
            else:
                launcher = self._session_launchers.get(camera_config.ffmpeg_path)
                if launcher is None:
                    launcher = self._launcher_factory(camera_config.ffmpeg_path)
                    launcher.probe_version(options.min_ffmpeg_version)
                    self._session_launchers[camera_config.ffmpeg_path] = launcher

            session_id = f"{camera_config.device_id}-{next(self._session_ids)}"
            session = CameraSession(
                session_id=session_id,
                config=camera_config,
                launcher=launcher,
                sdk=self,
            )
            self._sessions[session_id] = session
            return session

    def sessions(self) -> tuple[CameraSession, ...]:
        with self._lock:
            return tuple(self._sessions.values())

    def open_isapi_source(
        self, source_config: IsapiSnapshotConfig
    ) -> IsapiSnapshotSource:
        """Open an ISAPI snapshot source without requiring FFmpeg initialization."""
        if not isinstance(source_config, IsapiSnapshotConfig):
            raise SDKError(
                ErrorCode.CONFIG_INVALID,
                "open_isapi_source expects IsapiSnapshotConfig",
            )
        with self._lock:
            source_id = f"{source_config.device_id}-{next(self._session_ids)}"
            source = IsapiSnapshotSource(
                session_id=source_id,
                config=source_config,
                sdk=self,
            )
            self._isapi_sources[source_id] = source
            return source

    def isapi_sources(self) -> tuple[IsapiSnapshotSource, ...]:
        with self._lock:
            return tuple(self._isapi_sources.values())

    def shutdown(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
            isapi_sources = list(self._isapi_sources.values())
            self._sessions.clear()
            self._isapi_sources.clear()
            registered = self._atexit_registered
            self._atexit_registered = False
            self._initialized = False
            self._result = None
            self._default_launcher = None
            self._session_launchers.clear()
            self._ffmpeg_info = None
            if registered:
                try:
                    atexit.unregister(self.shutdown)
                except (AttributeError, ValueError):
                    pass
            for session in sessions:
                try:
                    session.close()
                except Exception:
                    # Shutdown must attempt to close every remaining session.
                    continue
            for source in isapi_sources:
                try:
                    source.close()
                except Exception:
                    # Shutdown must attempt to close every remaining source.
                    continue

    def _detach_session(self, session: CameraSession) -> None:
        with self._lock:
            self._sessions.pop(session.session_id, None)

    def _detach_isapi_source(self, source: IsapiSnapshotSource) -> None:
        with self._lock:
            self._isapi_sources.pop(source.session_id, None)


_default_sdk = RealtimeVideoSDK()


def initialize(options: SDKOptions | None = None) -> InitializeResult:
    return _default_sdk.initialize(options)


def open_session(camera_config: CameraConfig) -> CameraSession:
    return _default_sdk.open_session(camera_config)


def open_isapi_source(source_config: IsapiSnapshotConfig) -> IsapiSnapshotSource:
    return _default_sdk.open_isapi_source(source_config)


def shutdown() -> None:
    _default_sdk.shutdown()

