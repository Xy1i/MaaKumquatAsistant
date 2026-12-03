"""用临时图片验证待核对样本的保存、持久去重与失败恢复。"""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from agent.sample_store import SampleStore


class SampleStoreTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="maa-sample-store-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "待核对样本"
        self.image = np.arange(24 * 32 * 3, dtype=np.uint8).reshape(24, 32, 3)
        self.roi = [4, 3, 12, 9]
        self.store = SampleStore(self.root)

    def capture(self, store=None, *, image=None, roi=None, mode="大橘大利",
                category="英雄", name="测试英雄", metadata=None):
        return (store or self.store).capture(
            self.image if image is None else image,
            self.roi if roi is None else roi,
            mode, category, name, metadata,
        )

    def read_metadata(self, saved):
        self.assertIsNotNone(saved)
        return json.loads((saved / "metadata.json").read_text(encoding="utf-8"))

    @staticmethod
    def read_png(path):
        return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)

    def test_saves_original_crop_and_review_metadata_under_chinese_path(self):
        metadata = {"source": "generated-test-image", "game_version": "unknown"}
        saved = self.capture(name=" 测试英雄 ", metadata=metadata)
        data = self.read_metadata(saved)
        self.assertTrue(saved.resolve().is_relative_to(self.root.resolve()))
        self.assertEqual(data["status"], "待核对")
        self.assertEqual(data["ocr_name"], " 测试英雄 ")
        self.assertEqual(data["normalized_name"], "测试英雄")
        self.assertEqual(data["metadata"], metadata)
        self.assertEqual(data["image_size"], [32, 24])
        self.assertEqual(data["roi"], self.roi)
        np.testing.assert_array_equal(
            self.read_png(saved / data["files"]["full"]), self.image,
        )
        np.testing.assert_array_equal(
            self.read_png(saved / data["files"]["roi"]), self.image[3:12, 4:16],
        )

    def test_normalized_names_remain_deduplicated_after_restart(self):
        self.assertIsNotNone(self.capture(name=" 测 试 Ａ\u200b "))
        restarted = SampleStore(self.root)
        self.assertIsNone(self.capture(restarted, name="测试A"))
        self.assertIsNone(self.capture(restarted, mode="daju_dali", name="测试a"))
        self.assertIsNotNone(self.capture(restarted, name="测试B"))
        self.assertEqual(len(list(self.root.rglob("metadata.json"))), 2)

    def test_same_name_is_separate_per_mode_category_and_level_suffix(self):
        self.assertIsNotNone(self.capture(name="测试I"))
        restarted = SampleStore(self.root)
        for mode, category, name in (
            ("s19", "英雄", "测试I"),
            ("大橘大利", "海克斯", "测试I"),
            ("大橘大利", "时间卡牌", "测试I"),
            ("大橘大利", "英雄", "测试II"),
        ):
            with self.subTest(mode=mode, category=category, name=name):
                self.assertIsNotNone(self.capture(
                    restarted, mode=mode, category=category, name=name,
                ))
        self.assertEqual(len(list(self.root.rglob("metadata.json"))), 5)

    def test_unnamed_views_deduplicate_by_crop_even_when_full_frame_changes(self):
        store = SampleStore(self.root, unknown_interval_seconds=0)
        saved = self.capture(store, name=None)
        data = self.read_metadata(saved)
        self.assertEqual(data["normalized_name"], "")
        self.assertTrue(all(filename.endswith("_无法识别.png") for filename in data["files"].values()))
        changed = self.image.copy()
        changed[:2, :] = 255
        restarted = SampleStore(self.root, unknown_interval_seconds=0)
        self.assertIsNone(self.capture(restarted, image=changed, name=""))
        self.assertIsNone(self.capture(restarted, image=changed, name="未识别"))
        self.assertEqual(len(list(self.root.rglob("metadata.json"))), 1)

    def test_unnamed_rate_limit_survives_restart_and_eventually_allows_new_view(self):
        different = np.full_like(self.image, 255)
        with patch("agent.sample_store.time.time", return_value=1_000_000_000) as clock:
            self.assertIsNotNone(self.capture(name=None))
            clock.return_value += 10
            restarted = SampleStore(self.root, unknown_interval_seconds=30)
            self.assertIsNone(self.capture(restarted, image=different, name=None))
            clock.return_value += 21
            restarted = SampleStore(self.root, unknown_interval_seconds=30)
            self.assertIsNotNone(self.capture(restarted, image=different, name=None))
        self.assertEqual(len(list(self.root.rglob("metadata.json"))), 2)

    def test_png_failure_does_not_publish_partial_sample_or_prevent_retry(self):
        encoded = cv2.imencode(".png", self.image)
        with patch("agent.sample_store.cv2.imencode", side_effect=[encoded, OSError("disk full")]):
            with self.assertLogs("agent.sample_store", level="WARNING"):
                self.assertIsNone(self.capture())
        self.assertEqual(list(self.root.rglob("*.png")), [])
        self.assertEqual(list(self.root.rglob("metadata.json")), [])
        saved = self.capture()
        self.read_metadata(saved)
        self.assertIsNone(self.capture(SampleStore(self.root)))

    def test_metadata_failure_does_not_mark_name_seen(self):
        with patch("agent.sample_store.Path.write_text", side_effect=OSError("read only")):
            with self.assertLogs("agent.sample_store", level="WARNING"):
                self.assertIsNone(self.capture())
        self.assertEqual(list(self.root.rglob("*.png")), [])
        self.assertEqual(list(self.root.rglob("metadata.json")), [])
        self.read_metadata(self.capture())

    def test_rejects_directory_traversal_and_keeps_ocr_name_inside_sample(self):
        for mode, category in (
            ("../outside", "英雄"),
            ("大橘大利", "../outside"),
            ("大橘大利", "未知类别"),
        ):
            with self.subTest(mode=mode, category=category):
                with self.assertLogs("agent.sample_store", level="WARNING"):
                    self.assertIsNone(self.capture(mode=mode, category=category))
        self.assertFalse(self.root.exists())
        saved = self.capture(name='../../测试\\名字:*?"<>|')
        data = self.read_metadata(saved)
        for filename in data["files"].values():
            self.assertEqual(Path(filename).name, filename)
            self.assertTrue((saved / filename).resolve().is_relative_to(self.root.resolve()))
            self.assertTrue((saved / filename).is_file())

    def test_clips_partly_visible_roi_and_rejects_empty_or_outside_roi(self):
        for requested, expected in (
            ([-4, -3, 11, 10], [0, 0, 7, 7]),
            ([28, 20, 10, 10], [28, 20, 4, 4]),
        ):
            with self.subTest(roi=requested):
                saved = self.capture(roi=requested, name=str(requested))
                data = self.read_metadata(saved)
                self.assertEqual(data["requested_roi"], requested)
                self.assertEqual(data["roi"], expected)
                x, y, width, height = expected
                np.testing.assert_array_equal(
                    self.read_png(saved / data["files"]["roi"]),
                    self.image[y:y + height, x:x + width],
                )
        for roi in ([0, 0, 0, 10], [0, 0, -1, 10], [100, 100, 10, 10]):
            with self.subTest(roi=roi):
                with self.assertLogs("agent.sample_store", level="WARNING"):
                    self.assertIsNone(self.capture(roi=roi, name="不应保存"))
        self.assertEqual(len(list(self.root.rglob("metadata.json"))), 2)


if __name__ == "__main__":
    unittest.main()
