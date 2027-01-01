from __future__ import annotations

import logging
import os
import re
import shutil
import signal
import subprocess
import threading
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable, Sequence

from .errors import ErrorCode, SDKError

logger = logging.getLogger(__name__)

_VERSION_PATTERN = re.compile(r"\bffmpeg version\s+([^\s]+)", re.IGNORECASE)
_NUMERIC_VERSION_PATTERN = re.compile(r"^(\d+)\.(\d+)(?:\.(\d+))?(?:[-+._].*)?$")


def _popen_platform_kwargs(*, new_process_group: bool) -> dict[str, object]:
    if os.name == "nt":
        return {
            "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        }
    if new_process_group:
        return {"start_new_session": True}
    return {}


@dataclass(frozen=True, slots=True)
class FFmpegInfo:
    executable: str
    version: str
    version_tuple: tuple[int, ...] | None
    first_line: str

    def as_dict(self) -> dict[str, object]:
        return {
            "executable": self.executable,
            "version": self.version,
            "version_tuple": self.version_tuple,
            "first_line": self.first_line,
        }


def resolve_executable(executable: str) -> str:
    if not isinstance(executable, str) or not executable:
        raise SDKError(
            ErrorCode.FFMPEG_NOT_FOUND,
            "FFmpeg executable path must be a non-empty string",
        )

    path = Path(executable)
    if path.is_absolute() or path.parent != Path("."):
        if path.is_file():
            return str(path.resolve())
    else:
        located = shutil.which(executable)
        if located:
            return str(Path(located).resolve())
        if path.is_file():
            return str(path.resolve())

    raise SDKError(
        ErrorCode.FFMPEG_NOT_FOUND,
        "FFmpeg executable was not found",
        f"executable={executable!r}",
    )


def probe_ffmpeg(
    executable: str,
    min_version: tuple[int, int] | tuple[int, int, int] = (5, 0),
) -> FFmpegInfo:
    resolved = resolve_executable(executable)
    try:
        completed = subprocess.run(
            [resolved, "-version"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=5.0,
            check=False,
            shell=False,
            **_popen_platform_kwargs(new_process_group=False),
        )
    except FileNotFoundError as exc:
        raise SDKError(
            ErrorCode.FFMPEG_NOT_FOUND,
            "FFmpeg executable was not found",
            f"executable={resolved!r}",
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise SDKError(
            ErrorCode.FFMPEG_START_FAILED,
            "FFmpeg version check timed out",
            f"executable={resolved!r}",
        ) from exc
    except OSError as exc:
        raise SDKError(
            ErrorCode.FFMPEG_START_FAILED,
            "FFmpeg could not be started for version validation",
            str(exc),
        ) from exc

    output = (completed.stdout or b"").decode("utf-8", errors="replace")
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    first_line = lines[0] if lines else ""
    if completed.returncode != 0 or not first_line:
        raise SDKError(
            ErrorCode.FFMPEG_START_FAILED,
            "FFmpeg version check failed",
            f"exit_code={completed.returncode}",
        )

    match = _VERSION_PATTERN.search(first_line)
    version = match.group(1) if match else "unknown"
    numeric = _NUMERIC_VERSION_PATTERN.match(version)
    parsed: tuple[int, ...] | None
    if numeric:
        parsed = tuple(int(part) for part in numeric.groups(default="0"))
        required = tuple(min_version) + (0,) * (3 - len(min_version))
        comparable = parsed + (0,) * max(0, len(required) - len(parsed))
        if comparable < required:
            raise SDKError(
                ErrorCode.FFMPEG_START_FAILED,
                "FFmpeg version is older than the supported minimum",
                f"found={version}, required>={'.'.join(map(str, min_version))}",
            )
    else:
        # Nightly/git builds do not expose a SemVer number. They are newer than
        # the minimum when the version banner was recognized.
        parsed = None

    return FFmpegInfo(
        executable=resolved,
        version=version,
        version_tuple=parsed,
        first_line=first_line,
    )


class ProcessHandle:
    """Owns one FFmpeg child process and its asynchronous stderr drain thread."""

    def __init__(
        self,
        process: subprocess.Popen[bytes],
        on_stderr_line: Callable[[str], None] | None,
    ) -> None:
        self._process = process
        self._signal_lock = threading.RLock()
        self._stop_lock = threading.Lock()
        self._windows_job_handle: int | None = (
            self._assign_windows_kill_on_close_job() if os.name == "nt" else None
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            args=(on_stderr_line,),
            name=f"ffmpeg-stderr-{process.pid}",
            daemon=True,
        )
        self._stderr_thread.start()

    def _assign_windows_kill_on_close_job(self) -> int | None:
        """Ask Windows to terminate the child if this host process exits abruptly."""
        if os.name != "nt":
            return None

        class BasicLimitInformation(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IoCounters(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_ulonglong),
                ("WriteOperationCount", ctypes.c_ulonglong),
                ("OtherOperationCount", ctypes.c_ulonglong),
                ("ReadTransferCount", ctypes.c_ulonglong),
                ("WriteTransferCount", ctypes.c_ulonglong),
                ("OtherTransferCount", ctypes.c_ulonglong),
            ]

        class JobObjectExtendedLimitInformation(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BasicLimitInformation),
                ("IoInfo", IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
            kernel32.CreateJobObjectW.restype = wintypes.HANDLE
            kernel32.SetInformationJobObject.argtypes = [
                wintypes.HANDLE,
                ctypes.c_int,
                ctypes.c_void_p,
                wintypes.DWORD,
            ]
            kernel32.SetInformationJobObject.restype = wintypes.BOOL
            kernel32.AssignProcessToJobObject.argtypes = [
                wintypes.HANDLE,
                wintypes.HANDLE,
            ]
            kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL

            job = kernel32.CreateJobObjectW(None, None)
            if not job:
                return None
            information = JobObjectExtendedLimitInformation()
            information.BasicLimitInformation.LimitFlags = 0x2000
            if not kernel32.SetInformationJobObject(
                job, 9, ctypes.byref(information), ctypes.sizeof(information)
            ):
                kernel32.CloseHandle(job)
                return None
            process_handle = wintypes.HANDLE(int(self._process._handle))
            if not kernel32.AssignProcessToJobObject(job, process_handle):
                kernel32.CloseHandle(job)
                return None
            return int(job)
        except (AttributeError, OSError, ValueError):
            return None

    @property
    def pid(self) -> int:
        return self._process.pid

    @property
    def stdout(self) -> BinaryIO:
        if self._process.stdout is None:
            raise SDKError(
                ErrorCode.FFMPEG_START_FAILED,
                "FFmpeg stdout pipe is unavailable",
            )
        return self._process.stdout

    @property
    def returncode(self) -> int | None:
        return self._process.poll()

    def poll(self) -> int | None:
        return self._process.poll()

    def wait(self, timeout: float | None = None) -> int | None:
        try:
            return self._process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return None

    def _drain_stderr(self, on_stderr_line: Callable[[str], None] | None) -> None:
        stream = self._process.stderr
        if stream is None:
            return
        try:
            while True:
                raw_line = stream.readline()
                if not raw_line:
                    return
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if on_stderr_line is not None:
                    try:
                        on_stderr_line(line)
                    except Exception:
                        logger.debug("stderr callback failed", exc_info=True)
        except (OSError, ValueError):
            return

    def _signal_process(self, *, force: bool) -> None:
        with self._signal_lock:
            if self._process.poll() is not None:
                return
            try:
                if os.name == "posix":
                    sig = signal.SIGKILL if force else signal.SIGTERM
                    try:
                        os.killpg(self._process.pid, sig)
                    except ProcessLookupError:
                        return
                    except OSError:
                        if force:
                            self._process.kill()
                        else:
                            self._process.terminate()
                elif force:
                    self._process.kill()
                else:
                    self._process.terminate()
            except (OSError, ProcessLookupError):
                return

    def terminate(self) -> None:
        self._signal_process(force=False)

    def kill(self) -> None:
        self._signal_process(force=True)

    def stop(self, grace_s: float) -> int | None:
        with self._stop_lock:
            self.terminate()
            result = self.wait(timeout=max(0.0, grace_s))
            if result is None:
                self.kill()
                result = self.wait(timeout=2.0)
            return result

    def join_stderr(self, timeout: float = 1.0) -> bool:
        self._stderr_thread.join(timeout)
        return not self._stderr_thread.is_alive()

    def close(self) -> None:
        for stream in (self._process.stdout, self._process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        if self._windows_job_handle is not None and os.name == "nt":
            try:
                ctypes.WinDLL("kernel32").CloseHandle(
                    wintypes.HANDLE(self._windows_job_handle)
                )
            except (AttributeError, OSError, ValueError):
                pass
            self._windows_job_handle = None


class ProcessLauncher:
    """Starts FFmpeg with an argument vector and no shell interpreter."""

    def __init__(self, executable: str) -> None:
        self.executable = resolve_executable(executable)

    def probe_version(
        self,
        min_version: tuple[int, int] | tuple[int, int, int] = (5, 0),
    ) -> FFmpegInfo:
        return probe_ffmpeg(self.executable, min_version)

    def start(
        self,
        args: Sequence[str],
        on_stderr_line: Callable[[str], None] | None = None,
    ) -> ProcessHandle:
        if not args:
            raise SDKError(
                ErrorCode.FFMPEG_START_FAILED,
                "FFmpeg command must not be empty",
            )
        try:
            first = str(Path(args[0]).resolve())
            expected = str(Path(self.executable).resolve())
        except OSError as exc:
            raise SDKError(
                ErrorCode.FFMPEG_START_FAILED,
                "FFmpeg command executable is invalid",
                str(exc),
            ) from exc
        if os.path.normcase(first) != os.path.normcase(expected):
            raise SDKError(
                ErrorCode.FFMPEG_START_FAILED,
                "FFmpeg command executable does not match the validated launcher",
            )

        try:
            process = subprocess.Popen(
                list(args),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                shell=False,
                **_popen_platform_kwargs(new_process_group=True),
            )
        except FileNotFoundError as exc:
            raise SDKError(
                ErrorCode.FFMPEG_NOT_FOUND,
                "FFmpeg executable disappeared before launch",
                f"executable={self.executable!r}",
            ) from exc
        except OSError as exc:
            raise SDKError(
                ErrorCode.FFMPEG_START_FAILED,
                "FFmpeg process could not be started",
                str(exc),
            ) from exc

        return ProcessHandle(process, on_stderr_line)

