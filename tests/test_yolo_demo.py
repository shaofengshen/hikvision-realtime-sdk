from __future__ import annotations

import argparse
import importlib.util
import unittest

from realtime_video_sdk import Frame, PixelFormat
from realtime_video_sdk.yolo_demo import (
    RollingFps,
    _draw_hud,
    _frame_to_bgr,
    _parse_class_list,
    build_parser,
)


class ClassListTests(unittest.TestCase):
    def test_parse_class_list_deduplicates_and_sorts(self) -> None:
        self.assertEqual(_parse_class_list("2,0,2"), (0, 2))

    def test_parse_class_list_rejects_invalid_values(self) -> None:
        for value in ("", "0,,2", "person", "-1"):
            with self.subTest(value=value):
                with self.assertRaises(argparse.ArgumentTypeError):
                    _parse_class_list(value)

    def test_parser_collects_repeated_class_lists(self) -> None:
        args = build_parser().parse_args(
            ["--host", "192.0.2.10", "--classes", "0,2", "--classes", "2,3"]
        )
        classes = sorted({item for group in args.classes for item in group})
        self.assertEqual(classes, [0, 2, 3])


class RollingFpsTests(unittest.TestCase):
    def test_rate_uses_only_timestamps_inside_window(self) -> None:
        fps = RollingFps(window_s=2.0)
        for timestamp in (0.0, 0.5, 1.0, 1.5):
            fps.record(timestamp)
        self.assertAlmostEqual(fps.rate(1.5), 2.0)
        self.assertAlmostEqual(fps.rate(2.5), 2.0)
        self.assertAlmostEqual(fps.rate(3.6), 0.0)

    def test_reset_discards_samples(self) -> None:
        fps = RollingFps()
        fps.record(1.0)
        fps.record(1.1)
        fps.reset()
        self.assertEqual(fps.rate(1.2), 0.0)


@unittest.skipUnless(
    importlib.util.find_spec("numpy") is not None, "numpy is not installed"
)
class FrameConversionTests(unittest.TestCase):
    def test_bgr24_frame_becomes_height_width_channel_array(self) -> None:
        import numpy

        pixels = bytes(range(2 * 2 * 3))
        frame = Frame(
            session_id="test-1",
            segment=1,
            sequence=7,
            width=2,
            height=2,
            pixel_format=PixelFormat.BGR24,
            stride=6,
            received_monotonic_ns=0,
            pixel_buffer=pixels,
        )
        image = _frame_to_bgr(frame, numpy)
        self.assertEqual(image.shape, (2, 2, 3))
        self.assertEqual(image.tobytes(), pixels)

    def test_non_bgr24_frame_is_rejected(self) -> None:
        import numpy

        frame = Frame(
            session_id="test-1",
            segment=1,
            sequence=7,
            width=2,
            height=2,
            pixel_format=PixelFormat.RGB24,
            stride=6,
            received_monotonic_ns=0,
            pixel_buffer=b"\x00" * 12,
        )
        with self.assertRaises(ValueError):
            _frame_to_bgr(frame, numpy)


@unittest.skipUnless(
    importlib.util.find_spec("numpy") is not None
    and importlib.util.find_spec("cv2") is not None,
    "numpy or opencv is not installed",
)
class HudTests(unittest.TestCase):
    def test_hud_is_added_below_frame_without_touching_pixels(self) -> None:
        import cv2
        import numpy

        image = numpy.full((10, 100, 3), (1, 2, 3), dtype=numpy.uint8)
        displayed = _draw_hud(cv2, image, ["x" * 100])
        self.assertEqual(displayed.shape[1], 100)
        self.assertGreater(displayed.shape[0], 10)
        numpy.testing.assert_array_equal(displayed[:10], image)


if __name__ == "__main__":
    unittest.main()
