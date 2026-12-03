"""截图后台写入可与识别重叠，但结束前必须保存完整且回传错误。"""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
from shop_frame_writer import ShopFrameWriter, _write_png


class ShopFrameWriterTests(unittest.TestCase):
    def test_returns_before_encoding_and_saves_a_copy_of_the_original_image(self):
        started, release = Event(), Event()

        def blocked(image, path):
            started.set()
            if not release.wait(3):
                raise TimeoutError("test encoder not released")
            _write_png(image, path)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "完整截图.png"
            writer = ShopFrameWriter()
            original = np.zeros((24, 40, 3), dtype=np.uint8)
            with patch("shop_frame_writer._write_png", side_effect=blocked):
                try:
                    self.assertEqual(writer.submit(original, path), str(path))
                    self.assertTrue(started.wait(1))
                    self.assertFalse(path.exists())
                    original[:] = 255
                finally:
                    release.set()
                    writer.close()
            saved = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertFalse(np.any(saved))

    def test_bounded_queue_waits_instead_of_dropping_a_screenshot(self):
        started, release, returned = Event(), Event(), Event()

        def blocked(image, path):
            started.set()
            if not release.wait(3):
                raise TimeoutError("test encoder not released")
            _write_png(image, path)

        with TemporaryDirectory() as directory:
            writer = ShopFrameWriter(max_pending=1)
            image = np.zeros((24, 40, 3), dtype=np.uint8)
            first, second = [Path(directory) / f"{i}.png" for i in range(2)]
            errors = []

            def submit_second():
                try:
                    writer.submit(image, second)
                except Exception as error:
                    errors.append(error)
                finally:
                    returned.set()

            with patch("shop_frame_writer._write_png", side_effect=blocked):
                writer.submit(image, first)
                self.assertTrue(started.wait(1))
                thread = Thread(target=submit_second)
                thread.start()
                try:
                    self.assertFalse(returned.wait(.05))
                finally:
                    release.set()
                    thread.join(3)
                    writer.close()
                self.assertFalse(thread.is_alive())
            self.assertEqual(errors, [])
            self.assertTrue(first.is_file() and second.is_file())

    def test_close_waits_for_every_image_and_is_idempotent(self):
        with TemporaryDirectory() as directory:
            writer = ShopFrameWriter()
            paths = [Path(directory) / f"{index}.png" for index in range(9)]
            for index, path in enumerate(paths):
                writer.submit(np.full((20, 30, 3), index, dtype=np.uint8), path)
            writer.close()
            writer.close()
            for index, path in enumerate(paths):
                saved = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
                self.assertTrue(np.all(saved == index))
            with self.assertRaises(RuntimeError):
                writer.submit(np.zeros((20, 30, 3), dtype=np.uint8), paths[0])

    def test_background_write_failure_is_reported_at_close_and_check(self):
        with TemporaryDirectory() as directory:
            writer = ShopFrameWriter()
            with patch("shop_frame_writer._write_png", side_effect=OSError("disk full")):
                writer.submit(np.zeros((20, 30, 3), dtype=np.uint8), Path(directory) / "failed.png")
                with self.assertRaisesRegex(OSError, "disk full"):
                    writer.close()
            with self.assertRaisesRegex(OSError, "disk full"):
                writer.check()
            with self.assertRaisesRegex(OSError, "disk full"):
                writer.close()

    def test_failed_png_encoding_is_not_silently_accepted(self):
        with TemporaryDirectory() as directory:
            writer = ShopFrameWriter()
            with patch("shop_frame_writer.cv2.imencode", return_value=(False, None)):
                writer.submit(np.zeros((20, 30, 3), dtype=np.uint8), Path(directory) / "failed.png")
                with self.assertRaisesRegex(OSError, "PNG"):
                    writer.close()


if __name__ == "__main__":
    unittest.main()
