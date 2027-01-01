from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum
from typing import BinaryIO

from .errors import ErrorCode, SDKError


class PixelFormat(str, Enum):
    BGR24 = "bgr24"
    RGB24 = "rgb24"
    NV12 = "nv12"
    YUV420P = "yuv420p"


_PACKED_FORMATS = frozenset({PixelFormat.BGR24, PixelFormat.RGB24})
_SEMIPLANAR_OR_PLANAR_FORMATS = frozenset({PixelFormat.NV12, PixelFormat.YUV420P})


def frame_stride(pixel_format: PixelFormat, width: int) -> int:
    if pixel_format in _PACKED_FORMATS:
        return width * 3
    return width


def frame_bytes(pixel_format: PixelFormat, width: int, height: int) -> int:
    if width <= 0 or height <= 0:
        raise SDKError(
            ErrorCode.CONFIG_INVALID,
            "Frame width and height must be positive",
            f"width={width}, height={height}",
        )
    if pixel_format in _PACKED_FORMATS:
        return width * height * 3
    if width % 2 or height % 2:
        raise SDKError(
            ErrorCode.CONFIG_INVALID,
            f"{pixel_format.value} requires even width and height",
            f"width={width}, height={height}",
        )
    return width * height * 3 // 2


@dataclass(frozen=True, slots=True)
class Frame:
    session_id: str
    segment: int
    sequence: int
    width: int
    height: int
    pixel_format: PixelFormat
    stride: int
    received_monotonic_ns: int
    pixel_buffer: bytes = field(repr=False)

    @property
    def bytes_per_frame(self) -> int:
        return len(self.pixel_buffer)

    @property
    def buffer_view(self) -> memoryview:
        return memoryview(self.pixel_buffer)

    @property
    def lifetime_or_copy_semantics(self) -> str:
        return "owned-immutable-copy"


class FrameReader:
    """Read fixed-size raw frames from a byte stream without assuming read boundaries."""

    def __init__(
        self,
        stream: BinaryIO,
        session_id: str,
        segment: int,
        width: int,
        height: int,
        pixel_format: PixelFormat,
        start_sequence: int = 0,
    ) -> None:
        self._stream = stream
        self._session_id = session_id
        self._segment = segment
        self._width = width
        self._height = height
        self._pixel_format = pixel_format
        self._next_sequence = start_sequence
        self._frame_bytes = frame_bytes(pixel_format, width, height)
        self._stride = frame_stride(pixel_format, width)

    @property
    def frame_bytes(self) -> int:
        return self._frame_bytes

    @property
    def next_sequence(self) -> int:
        return self._next_sequence

    def read_frame(self) -> Frame | None:
        buffer = bytearray(self._frame_bytes)
        view = memoryview(buffer)
        offset = 0

        while offset < self._frame_bytes:
            remaining = self._frame_bytes - offset
            try:
                readinto = self._stream.readinto
            except AttributeError:
                readinto = None

            if readinto is not None:
                count = readinto(view[offset:])
                if count is None:
                    raise SDKError(
                        ErrorCode.PIPE_READ_FAILED,
                        "Frame pipe returned no data in blocking mode",
                        f"offset={offset}, frame_bytes={self._frame_bytes}",
                    )
                if count < 0 or count > remaining:
                    raise SDKError(
                        ErrorCode.FRAME_SIZE_MISMATCH,
                        "Frame pipe returned an invalid byte count",
                        f"count={count}, remaining={remaining}",
                    )
            else:
                chunk = self._stream.read(remaining)
                if chunk is None:
                    raise SDKError(
                        ErrorCode.PIPE_READ_FAILED,
                        "Frame pipe returned no data in blocking mode",
                        f"offset={offset}, frame_bytes={self._frame_bytes}",
                    )
                count = len(chunk)
                if count:
                    view[offset : offset + count] = chunk

            if count == 0:
                if offset == 0:
                    return None
                raise SDKError(
                    ErrorCode.PIPE_READ_FAILED,
                    "Unexpected EOF while assembling a frame",
                    f"read={offset}, expected={self._frame_bytes}",
                )
            offset += count

        frame = Frame(
            session_id=self._session_id,
            segment=self._segment,
            sequence=self._next_sequence,
            width=self._width,
            height=self._height,
            pixel_format=self._pixel_format,
            stride=self._stride,
            received_monotonic_ns=time.monotonic_ns(),
            pixel_buffer=bytes(buffer),
        )
        self._next_sequence += 1
        return frame

    def __iter__(self) -> Iterator[Frame]:
        while True:
            frame = self.read_frame()
            if frame is None:
                return
            yield frame


@dataclass(frozen=True, slots=True)
class FrameSlotStatistics:
    published: int
    consumed: int
    overwritten: int
    cleared: int

    @property
    def dropped_stale(self) -> int:
        return self.overwritten + self.cleared


class LatestFrameSlot:
    """Thread-safe capacity-one slot that overwrites unread frames."""

    def __init__(self) -> None:
        self._condition = threading.Condition(threading.Lock())
        self._frame: Frame | None = None
        self._closed = False
        self._published = 0
        self._consumed = 0
        self._overwritten = 0
        self._cleared = 0

    @property
    def has_frame(self) -> bool:
        with self._condition:
            return self._frame is not None

    def publish(self, frame: Frame) -> None:
        with self._condition:
            if self._closed:
                self._cleared += 1
                return
            if self._frame is not None:
                self._overwritten += 1
            self._frame = frame
            self._published += 1
            self._condition.notify_all()

    def get_latest(self, timeout_ms: float) -> Frame | None:
        if timeout_ms < 0:
            raise SDKError(
                ErrorCode.CONFIG_INVALID,
                "timeout_ms must be non-negative",
                f"timeout_ms={timeout_ms}",
            )
        deadline = time.monotonic() + timeout_ms / 1000.0
        with self._condition:
            while self._frame is None and not self._closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(remaining)
            if self._frame is None:
                return None
            frame = self._frame
            self._frame = None
            self._consumed += 1
            return frame

    def clear(self, drop_pending: bool = True) -> None:
        with self._condition:
            if drop_pending and self._frame is not None:
                self._cleared += 1
            self._frame = None
            self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def statistics(self) -> FrameSlotStatistics:
        with self._condition:
            return FrameSlotStatistics(
                published=self._published,
                consumed=self._consumed,
                overwritten=self._overwritten,
                cleared=self._cleared,
            )

