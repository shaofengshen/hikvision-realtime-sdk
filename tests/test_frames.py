from __future__ import annotations

import threading
import time
import unittest

from realtime_video_sdk.errors import ErrorCode, SDKError
from realtime_video_sdk.frames import (
    Frame,
    FrameReader,
    LatestFrameSlot,
    PixelFormat,
    frame_bytes,
)


class ChunkedStream:
    def __init__(self, data: bytes, chunk_size: int) -> None:
        self._data = data
        self._position = 0
        self._chunk_size = chunk_size

    def readinto(self, target: memoryview | bytearray) -> int:
        remaining = len(self._data) - self._position
        if remaining <= 0:
            return 0
        count = min(remaining, self._chunk_size, len(target))
        target[:count] = self._data[self._position : self._position + count]
        self._position += count
        return count


class ReadOnlyStream:
    def __init__(self, data: bytes, chunk_size: int) -> None:
        self._data = data
        self._position = 0
        self._chunk_size = chunk_size

    def read(self, size: int = -1) -> bytes:
        remaining = len(self._data) - self._position
        if remaining <= 0:
            return b""
        count = min(remaining, self._chunk_size, size if size >= 0 else remaining)
        result = self._data[self._position : self._position + count]
        self._position += count
        return result


def make_frame(sequence: int) -> Frame:
    width = 2
    height = 2
    return Frame(
        session_id="session",
        segment=1,
        sequence=sequence,
        width=width,
        height=height,
        pixel_format=PixelFormat.BGR24,
        stride=6,
        received_monotonic_ns=time.monotonic_ns(),
        pixel_buffer=bytes([sequence % 256]) * frame_bytes(
            PixelFormat.BGR24, width, height
        ),
    )


class FrameReaderTests(unittest.TestCase):
    def test_frame_size_contract_for_all_formats(self) -> None:
        self.assertEqual(frame_bytes(PixelFormat.BGR24, 4, 2), 24)
        self.assertEqual(frame_bytes(PixelFormat.RGB24, 4, 2), 24)
        self.assertEqual(frame_bytes(PixelFormat.NV12, 4, 2), 12)
        self.assertEqual(frame_bytes(PixelFormat.YUV420P, 4, 2), 12)
        with self.assertRaises(SDKError) as raised:
            frame_bytes(PixelFormat.YUV420P, 3, 2)
        self.assertEqual(raised.exception.code, ErrorCode.CONFIG_INVALID)

    def test_reassembles_frames_across_arbitrary_pipe_chunks(self) -> None:
        first = bytes(range(12))
        second = bytes(range(12, 24))
        stream = ChunkedStream(first + second, chunk_size=5)
        reader = FrameReader(
            stream, "s1", 3, 2, 2, PixelFormat.BGR24, start_sequence=10
        )

        frame1 = reader.read_frame()
        frame2 = reader.read_frame()
        self.assertIsNotNone(frame1)
        self.assertIsNotNone(frame2)
        assert frame1 is not None and frame2 is not None
        self.assertEqual(frame1.pixel_buffer, first)
        self.assertEqual(frame2.pixel_buffer, second)
        self.assertEqual((frame1.sequence, frame2.sequence), (10, 11))
        self.assertEqual((frame1.segment, frame1.stride), (3, 6))
        self.assertGreater(frame1.received_monotonic_ns, 0)
        self.assertIsNone(reader.read_frame())

    def test_read_fallback_and_partial_eof(self) -> None:
        data = bytes(range(12))
        reader = FrameReader(
            ReadOnlyStream(data, 4), "s1", 1, 2, 2, PixelFormat.BGR24
        )
        frame = reader.read_frame()
        self.assertIsNotNone(frame)
        assert frame is not None
        self.assertEqual(frame.pixel_buffer, data)
        self.assertIsNone(reader.read_frame())

        partial = FrameReader(
            ChunkedStream(b"abc", 2), "s1", 1, 2, 2, PixelFormat.BGR24
        )
        with self.assertRaises(SDKError) as raised:
            partial.read_frame()
        self.assertEqual(raised.exception.code, ErrorCode.PIPE_READ_FAILED)

    def test_partial_error_does_not_advance_sequence(self) -> None:
        reader = FrameReader(
            ChunkedStream(bytes(range(12)) + b"xyz", 3),
            "s1",
            1,
            2,
            2,
            PixelFormat.BGR24,
            start_sequence=7,
        )
        frame = reader.read_frame()
        self.assertIsNotNone(frame)
        self.assertEqual(reader.next_sequence, 8)
        with self.assertRaises(SDKError):
            reader.read_frame()
        self.assertEqual(reader.next_sequence, 8)


class LatestFrameSlotTests(unittest.TestCase):
    def test_overwrites_unread_and_never_repeats_a_frame(self) -> None:
        slot = LatestFrameSlot()
        first = make_frame(1)
        second = make_frame(2)
        slot.publish(first)
        slot.publish(second)

        stats = slot.statistics()
        self.assertEqual(stats.published, 2)
        self.assertEqual(stats.overwritten, 1)
        self.assertEqual(stats.dropped_stale, 1)
        self.assertEqual(slot.get_latest(10), second)
        self.assertIsNone(slot.get_latest(20))
        self.assertEqual(slot.statistics().consumed, 1)
        self.assertIsInstance(second.pixel_buffer, bytes)
        self.assertTrue(second.pixel_buffer)

    def test_clear_counts_dropped_stale_and_close_unblocks(self) -> None:
        slot = LatestFrameSlot()
        slot.publish(make_frame(1))
        slot.clear()
        self.assertEqual(slot.statistics().cleared, 1)
        self.assertIsNone(slot.get_latest(0))

        result: list[Frame | None] = []

        def wait_for_frame() -> None:
            result.append(slot.get_latest(1000))

        thread = threading.Thread(target=wait_for_frame)
        thread.start()
        time.sleep(0.03)
        slot.close()
        thread.join(timeout=1.0)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result, [None])

    def test_invalid_timeout(self) -> None:
        slot = LatestFrameSlot()
        with self.assertRaises(SDKError) as raised:
            slot.get_latest(-1)
        self.assertEqual(raised.exception.code, ErrorCode.CONFIG_INVALID)


if __name__ == "__main__":
    unittest.main()

