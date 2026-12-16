"""只用模拟 OCR 和本地图像核对商店解析，不连接模拟器。"""

from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))

from shop_overlay import selection_overlay
from shop_vision import DEFAULT_ROIS, ShopLayout, ShopReader
from ocr_batch_helpers import batch_response


class FakeOCRContext:
    def __init__(self, image, layout=None):
        self.image = image
        self.layout = layout or ShopLayout()
        self.values = {
            "gold": "40", "level": "4级", "stage": "2-3", "refresh_cost": "2",
            "free_refreshes": "0", "refresh_label": "刷新", "experience_label": "购买经验",
            **{f"hero_{i}": name for i, name in enumerate(("巴德", "蔚", "烬", "慎", "兰博"))},
            **{f"price_{i}": str(cost) for i, cost in enumerate((6, 2, 1, 2, 3))},
        }
        self.calls = []
        self.overrides = {}
        self.force_misses = set()
        self.return_none = set()
        self.raw_details = {}
        job = SimpleNamespace(wait=lambda: None, get=lambda: self.image)
        self.tasker = SimpleNamespace(controller=SimpleNamespace(post_screencap=lambda: job))

    def run_recognition(self, entry, image, *, pipeline_override):
        params = pipeline_override[entry]
        if params["recognition"] == "And":
            return batch_response(params, lambda spec: self.run_recognition(
                entry, image, pipeline_override={entry: spec}))
        roi = tuple(params["roi"])
        boxes = {key: self.layout.roi(key, image) for key in DEFAULT_ROIS}
        boxes.update({f"hero_{i}": self.layout.scale_rect(box, image)
                      for i, box in enumerate(self.layout.name_boxes)})
        boxes.update({f"price_{i}": self.layout.scale_rect(box, image)
                      for i, box in enumerate(self.layout.price_boxes)})
        key = next(key for key, box in boxes.items() if box == roi)
        self.calls.append(key)
        if key in self.return_none:
            return None
        value = self.values[key]
        raw = ([{"text": value, "score": 0.99, "box": roi}] if value else [])
        raw = self.overrides.get(key, raw)
        matching = [item for item in raw if isinstance(item, dict)
                    and isinstance(item.get("text"), str)
                    and (not params.get("expected")
                         or re.search(params["expected"][0], item["text"]))]
        best = max(matching, key=lambda item: item.get("score", 0)) if matching else None
        hit = best is not None and key not in self.force_misses
        return SimpleNamespace(hit=hit,
                               best_result=SimpleNamespace(**best) if hit else None,
                               raw_detail=self.raw_details.get(key, {"all": raw}))


class ShopVisionTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((720, 1266, 3), (0, 100, 0), dtype=np.uint8)
        self.context = FakeOCRContext(self.image)
        self.reader = ShopReader(self.context)

    def test_reads_all_five_names_and_actual_prices(self):
        snapshot = self.reader.read()
        self.assertTrue(snapshot.is_open)
        self.assertEqual((snapshot.gold, snapshot.level, snapshot.stage), (40, 4, "2-3"))
        self.assertEqual([card.name for card in snapshot.cards], ["巴德", "蔚", "烬", "慎", "兰博"])
        self.assertEqual([card.price for card in snapshot.cards], [6, 2, 1, 2, 3])
        self.assertEqual(snapshot.errors, ())
        self.assertEqual(len(self.context.calls), 17)
        self.assertEqual(sum(key.startswith("price_") for key in self.context.calls), 5)

    def test_missing_text_on_a_visible_card_is_not_an_empty_slot(self):
        self.context.values["hero_2"] = ""
        self.context.values["price_2"] = ""
        snapshot = self.reader.read()
        self.assertFalse(snapshot.cards[2].empty)
        self.assertIn("unreadable_slot_2", snapshot.errors)

    def test_empty_slot_requires_dark_card_and_absent_name_and_price(self):
        x, y, width, height = self.reader.layout.card_boxes[2]
        self.image[y:y + height, x:x + width] = 0
        self.context.values["hero_2"] = ""
        self.context.values["price_2"] = ""
        snapshot = self.reader.read()
        self.assertTrue(snapshot.cards[2].empty)
        self.assertNotIn("unreadable_slot_2", snapshot.errors)
        self.context.values["price_2"] = "2"
        snapshot = self.reader.read()
        self.assertFalse(snapshot.cards[2].empty)
        self.assertIn("unreadable_slot_2", snapshot.errors)

    def test_low_confidence_and_outside_title_box_stay_unknown(self):
        roi = self.reader.layout.name_boxes[0]
        self.context.overrides["hero_0"] = [{"text": "巴德", "score": 0.84, "box": roi}]
        self.assertIn("unreadable_slot_0", self.reader.read().errors)
        self.context.overrides["hero_0"] = [{"text": "巴德", "score": 0.99,
                                            "box": (roi[0] - 1, roi[1], 92, 30)}]
        self.assertIn("unreadable_slot_0", self.reader.read().errors)

    def test_invalid_price_text_on_a_dark_card_does_not_confirm_empty(self):
        x, y, width, height = self.reader.layout.card_boxes[2]
        self.image[y:y + height, x:x + width] = 0
        self.context.values["hero_2"] = ""
        self.context.values["price_2"] = "-1"
        snapshot = self.reader.read()
        self.assertFalse(snapshot.cards[2].empty)
        self.assertIn("unreadable_slot_2", snapshot.errors)
        self.assertTrue(self.reader.last_reads["price_2"].has_text)

    def test_low_score_raw_candidate_on_a_dark_card_does_not_confirm_empty(self):
        x, y, width, height = self.reader.layout.card_boxes[2]
        self.image[y:y + height, x:x + width] = 0
        self.context.values["price_2"] = ""
        roi = self.reader.layout.name_boxes[2]
        self.context.overrides["hero_2"] = [{"text": "巴德", "score": 0.84, "box": roi}]
        self.context.force_misses.add("hero_2")
        snapshot = self.reader.read()
        self.assertFalse(snapshot.cards[2].empty)
        self.assertIn("unreadable_slot_2", snapshot.errors)
        self.assertFalse(self.reader.last_reads["hero_2"].valid)
        self.assertTrue(self.reader.last_reads["hero_2"].has_text)

    def test_native_only_rec_blank_candidate_is_successful_absence_not_failure(self):
        # MaaFramework 5.16.1 的真实空白价格 ROI 返回结构。
        x, y, width, height = self.reader.layout.card_boxes[1]
        self.image[y:y + height, x:x + width] = 0
        self.context.values["hero_1"] = self.context.values["price_1"] = ""
        self.context.force_misses.add("price_1")
        self.context.raw_details["price_1"] = {
            "all": [{"box": [609, 684, 20, 24], "score": 0.0, "text": ""}],
            "best": None,
            "filtered": [],
        }
        snapshot = self.reader.read()
        self.assertTrue(snapshot.cards[1].empty)
        self.assertNotIn("unreadable_slot_1", snapshot.errors)
        self.assertTrue(self.reader.last_reads["price_1"].read_succeeded)
        self.assertFalse(self.reader.last_reads["price_1"].has_text)

    def test_missing_ocr_response_on_a_dark_card_is_failure_not_empty(self):
        x, y, width, height = self.reader.layout.card_boxes[2]
        self.image[y:y + height, x:x + width] = 0
        self.context.values["hero_2"] = self.context.values["price_2"] = ""
        for key in ("hero_2", "price_2"):
            with self.subTest(key=key):
                self.context.return_none = {key}
                snapshot = self.reader.read()
                self.assertFalse(snapshot.cards[2].empty)
                self.assertIn("unreadable_slot_2", snapshot.errors)
                self.assertFalse(self.reader.last_reads[key].read_succeeded)

    def test_missing_or_malformed_raw_empty_response_does_not_confirm_empty(self):
        x, y, width, height = self.reader.layout.card_boxes[2]
        self.image[y:y + height, x:x + width] = 0
        self.context.values["hero_2"] = self.context.values["price_2"] = ""
        roi = self.reader.layout.name_boxes[2]
        malformed = (None, {}, {"all": None}, {"all": [{}]},
                     {"all": [{"text": "", "score": True, "box": roi}]},
                     {"all": [{"text": "", "score": 0.0, "box": None}]},
                     {"all": [{"text": "", "score": 0.0, "box": [0, 0, 1, 1]}]})
        for raw in malformed:
            with self.subTest(raw=raw):
                self.context.raw_details["hero_2"] = raw
                snapshot = self.reader.read()
                self.assertFalse(snapshot.cards[2].empty)
                self.assertIn("unreadable_slot_2", snapshot.errors)
                self.assertFalse(self.reader.last_reads["hero_2"].read_succeeded)

    def test_invalid_ocr_score_type_or_value_stays_unknown(self):
        roi = self.reader.layout.name_boxes[0]
        for score in (True, float("nan"), 1.1):
            self.context.overrides["hero_0"] = [{"text": "巴德", "score": score, "box": roi}]
            self.assertIn("unreadable_slot_0", self.reader.read().errors)

    def test_stage_ignores_countdown_and_normalizes_full_width_dash(self):
        roi = self.reader.layout.rois["stage"]
        self.context.overrides["stage"] = [
            {"text": "24", "score": 0.99, "box": roi},
            {"text": " 2 － 3 ", "score": 0.97, "box": roi},
        ]
        self.assertEqual(self.reader.read().stage, "2-3")
        self.context.overrides["stage"] = [{"text": "24", "score": 0.99, "box": roi}]
        self.image[roi[1], roi[0]] += 1
        self.assertIn("unreadable_stage", self.reader.read().errors)

    def test_different_stage_candidates_are_rejected(self):
        roi = self.reader.layout.rois["stage"]
        self.context.overrides["stage"] = [{"text": text, "score": 0.99, "box": roi}
                                            for text in ("2-3", "2-4")]
        self.assertIsNone(self.reader.read().stage)

    def test_known_selection_panel_blocks_shop_even_when_labels_are_visible(self):
        for x, y, width, height in ((295, 498, 81, 38), (594, 498, 81, 38), (893, 498, 81, 38)):
            cv2.rectangle(self.image, (x, y), (x + width - 1, y + height - 1), (160, 160, 160), 2)
        self.assertTrue(selection_overlay(self.image))
        snapshot = self.reader.read()
        self.assertFalse(snapshot.is_open)
        self.assertIn("selection_overlay", snapshot.errors)

    def test_resized_screenshot_scales_all_ocr_regions(self):
        image = cv2.resize(self.image, (2532, 1440))
        context = FakeOCRContext(image)
        reader = ShopReader(context)
        snapshot = reader.read()
        self.assertTrue(snapshot.is_open)
        self.assertEqual(snapshot.cards[0].box, (718, 1200, 268, 222))
        self.assertEqual(reader.layout.refresh_center(image), (632, 1370))

    def test_gold_can_be_disabled_after_the_start_read(self):
        self.reader.read()
        self.reader.read_gold = False
        self.context.calls.clear()
        self.context.values["gold"] = ""
        snapshot = self.reader.read()
        self.assertIsNone(snapshot.gold)
        self.assertNotIn("gold", self.context.calls)
        self.assertNotIn("unreadable_gold", snapshot.errors)
        self.assertEqual(sum(key.startswith("price_") for key in self.reader.last_reads), 5)
        self.assertEqual(sum(key.startswith("price_") for key in self.context.calls), 0)

    def test_refresh_point_rejects_boundary_outside_and_negative_coordinates(self):
        for point in ((1266, 685), (316, 720), (1267, 721), (-1, 685), (316, -1)):
            with self.subTest(point=point):
                with self.assertRaises(ValueError):
                    ShopLayout.from_mapping({"refresh_point": point})
                with self.assertRaises(ValueError):
                    ShopLayout(refresh_point=point).refresh_center(self.image)
        self.assertEqual(ShopLayout(refresh_point=(1265, 719)).refresh_center(self.image), (1265, 719))

    def test_rounded_refresh_point_must_still_fit_the_actual_screenshot(self):
        small = np.zeros((100, 100, 3), dtype=np.uint8)
        layout = ShopLayout.from_mapping({"refresh_point": (1265, 719)})
        with self.assertRaises(ValueError):
            layout.refresh_center(small)

    def test_missing_shop_label_or_invalid_number_is_not_accepted(self):
        self.context.values["refresh_label"] = ""
        self.assertFalse(self.reader.read().is_open)
        self.context.values["refresh_label"] = "刷新"
        self.context.values["price_1"] = "-1"
        x, y, _, _ = self.reader.layout.price_boxes[1]
        self.image[y, x] += 1
        self.assertIn("unreadable_slot_1", self.reader.read().errors)

    def test_layout_and_image_validation_reject_bad_inputs(self):
        for value in ({"width": 0}, {"rois": {"unknown": [0, 0, 1, 1]}},
                      {"name_boxes": [[0, 0, 1, 1]]}, {"refresh_point": [True, 3]}):
            with self.assertRaises(ValueError):
                ShopLayout.from_mapping(value)
        for image in (None, np.zeros((720, 1266)), np.zeros((720, 1266, 3), dtype=np.float32)):
            if image is None:
                continue
            with self.assertRaises(ValueError):
                self.reader.read(image)
        with self.assertRaises(ValueError):
            ShopReader(self.context, min_score=0.5)
        self.context.image = None
        with self.assertRaises(ValueError):
            self.reader.capture()


if __name__ == "__main__":
    unittest.main()
