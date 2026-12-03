"""画面更新门只延迟昂贵 OCR；所有成功确认仍交给完整商店核验。"""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
from shop_frame_gate import ShopFrameGate
from shop_vision import ShopLayout


class ShopFrameGateTests(unittest.TestCase):
    def setUp(self):
        self.layout = ShopLayout()
        self.image = np.full((720, 1266, 3), 90, dtype=np.uint8)
        for x, y, _, _ in self.layout.name_boxes:
            self.image[y + 7:y + 19, x + 3:x + 14] = 240

    def title_change(self, slot):
        changed = self.image.copy()
        x, y, _, _ = self.layout.name_boxes[slot]
        changed[y + 7:y + 19, x + 3:x + 14] = 90
        changed[y + 7:y + 19, x + 28:x + 39] = 240
        return changed

    def test_same_titles_and_hover_background_keep_waiting(self):
        gate = ShopFrameGate(self.image, self.layout, "refresh")
        self.assertFalse(gate.probe(self.image, 150).ready)
        changed = self.image.copy()
        for x, y, width, height in self.layout.name_boxes:
            region = changed[y:y + height, x:x + width]
            region[np.all(region == 90, axis=2)] = 135
        result = gate.probe(changed, 225)
        self.assertFalse(result.ready)
        self.assertEqual(result.changes, [0.] * 5)

    def test_board_gold_and_countdown_changes_do_not_trigger_shop_ocr(self):
        gate = ShopFrameGate(self.image, self.layout, "refresh")
        changed = self.image.copy()
        changed[100:350, 400:800] = 250
        for box in (self.layout.rois["gold"], self.layout.rois["stage"]):
            x, y, width, height = box
            changed[y:y + height, x:x + width] = 250
        self.assertFalse(gate.probe(changed, 225).ready)

    def test_refresh_only_needs_one_changed_title_to_request_full_ocr(self):
        gate = ShopFrameGate(self.image, self.layout, "refresh")
        result = gate.probe(self.title_change(3), 225)
        self.assertTrue(result.ready)
        self.assertEqual(result.reason, "titles_changed")
        self.assertGreater(result.changes[3], .03)

    def test_purchase_ignores_other_card_titles(self):
        gate = ShopFrameGate(self.image, self.layout, "buy", slot=1)
        self.assertFalse(gate.probe(self.title_change(3), 225).ready)
        self.assertTrue(gate.probe(self.title_change(1), 225).ready)

    def test_purchase_waits_for_old_card_but_empty_target_requests_ocr(self):
        gate = ShopFrameGate(self.image, self.layout, "buy", slot=1)
        self.assertFalse(gate.probe(self.image, 150).ready)
        changed = self.image.copy()
        x, y, width, height = self.layout.card_boxes[1]
        changed[y:y + height, x:x + width] = 20
        result = gate.probe(changed, 225)
        self.assertTrue(result.ready)
        self.assertEqual(result.reason, "target_slot_empty")

    def test_timeout_forces_full_ocr_even_when_the_shop_stays_identical(self):
        gate = ShopFrameGate(self.image, self.layout, "refresh", max_wait_ms=600)
        self.assertFalse(gate.probe(self.image, 599).ready)
        self.assertEqual(gate.probe(self.image, 600).reason, "timeout")
        self.assertTrue(gate.probe(self.image, 600).ready)

    def test_shape_change_and_selection_overlay_request_full_check(self):
        gate = ShopFrameGate(self.image, self.layout, "refresh")
        resized = cv2.resize(self.image, (2532, 1440))
        self.assertEqual(gate.probe(resized, 150).reason, "shape_changed")
        with patch("shop_frame_gate.selection_overlay", return_value=True):
            result = gate.probe(self.image, 150)
        self.assertEqual(result.reason, "selection_overlay")
        self.assertTrue(result.ready)

    def test_title_regions_scale_with_the_capture_size(self):
        before = cv2.resize(self.image, (2532, 1440), interpolation=cv2.INTER_NEAREST)
        changed = cv2.resize(self.title_change(2), (2532, 1440), interpolation=cv2.INTER_NEAREST)
        result = ShopFrameGate(before, self.layout, "refresh").probe(changed, 225)
        self.assertTrue(result.ready)
        self.assertGreater(result.changes[2], .03)

    def test_bad_input_does_not_silently_mark_a_frame_ready(self):
        for image in (None, np.zeros((0, 1, 3), dtype=np.uint8), self.image.astype(np.float32)):
            with self.subTest(image=type(image)), self.assertRaises(ValueError):
                ShopFrameGate(image, self.layout, "refresh")
        for kind, slot in (("bad", None), ("buy", None), ("buy", True), ("buy", 5), ("refresh", 1)):
            with self.subTest(kind=kind, slot=slot), self.assertRaises(ValueError):
                ShopFrameGate(self.image, self.layout, kind, slot)
        gate = ShopFrameGate(self.image, self.layout, "refresh")
        for elapsed in (-1, float("nan"), float("inf"), True):
            with self.subTest(elapsed=elapsed), self.assertRaises(ValueError):
                gate.probe(self.image, elapsed)
        with self.assertRaises(ValueError):
            gate.probe(None, 150)

    def test_before_image_can_be_reused_without_changing_saved_title_masks(self):
        gate = ShopFrameGate(self.image, self.layout, "refresh")
        unchanged = self.image.copy()
        self.image[:] = 0
        self.assertFalse(gate.probe(unchanged, 150).ready)


class RecordedFrameGateTests(unittest.TestCase):
    directory = ROOT / "install/debug/搜牌运行/20261203T075321558020Z_200000001"

    def image(self, number, label):
        path = self.directory / f"{number:04d}_{label}.png"
        if not path.is_file():
            self.skipTest("Requires the captured delayed live shop frames")
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(image)
        return image

    def test_four_delayed_refreshes_skip_old_titles_and_release_changed_titles(self):
        for before, old, new in ((4, 5, 6), (7, 8, 9), (12, 13, 14), (15, 16, 17)):
            with self.subTest(before=before):
                gate = ShopFrameGate(self.image(before, "点击前"), ShopLayout(), "refresh")
                pending = gate.probe(self.image(old, "观察"), 150)
                changed = gate.probe(self.image(new, "观察"), 225)
                self.assertFalse(pending.ready, pending)
                self.assertTrue(changed.ready, changed)
                self.assertEqual(changed.reason, "titles_changed")

    def test_delayed_purchase_stays_pending_until_the_target_slot_is_empty(self):
        gate = ShopFrameGate(self.image(20, "点击前"), ShopLayout(), "buy", slot=0)
        old = gate.probe(self.image(21, "观察"), 150)
        new = gate.probe(self.image(22, "观察"), 225)
        self.assertFalse(old.ready, old)
        self.assertTrue(new.ready, new)
        self.assertEqual(new.reason, "target_slot_empty")


if __name__ == "__main__":
    unittest.main()
