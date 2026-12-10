"""候选比对只用于真实商店中价格明确、名称不确定的卡槽。"""

from pathlib import Path
import csv
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
from shop_vision import DEFAULT_ROIS, ShopLayout, ShopReader
from shop_name_matcher import CatalogueNameMatcher
from ocr_batch_helpers import batch_response


class FakeOCRContext:
    def __init__(self):
        layout = ShopLayout()
        self.values = {
            DEFAULT_ROIS["gold"]: ("15", .99), DEFAULT_ROIS["level"]: ("3级", .99),
            DEFAULT_ROIS["stage"]: ("2-1", .99), DEFAULT_ROIS["refresh_cost"]: ("2", .99),
            DEFAULT_ROIS["free_refreshes"]: ("0", .99),
            DEFAULT_ROIS["refresh_label"]: ("刷新", .99),
            DEFAULT_ROIS["experience_label"]: ("购买经验", .99),
        }
        for roi, name in zip(layout.name_boxes, ["烬", "蔚", "娑娜", "亚索", "提莫"]):
            self.values[roi] = (name, .99)
        self.values.update({roi: ("2", .99) for roi in layout.price_boxes})
        self.boxes = {roi: (roi[0]+1, roi[1]+7, 14, 15) for roi in layout.name_boxes}
        self.calls = []

    def run_recognition(self, entry, image, pipeline_override):
        params = pipeline_override[entry]
        if not hasattr(self, "requests"):
            self.requests = []
        self.requests.append(params.copy())
        if params["recognition"] == "And":
            return batch_response(params, self.one)
        return self.one(params)

    def one(self, params):
        roi = tuple(params["roi"])
        self.calls.append(params.copy())
        text, score = self.values.get(roi, ("", 0.))
        box = self.boxes.get(roi, roi)
        all_results = [{"text": text, "score": score, "box": box}] if text and box is not None else []
        expected = params.get("expected", [])
        hit = bool(all_results and score >= params["threshold"]
                   and (not expected or any(re.search(pattern, text) for pattern in expected)))
        best = all_results[0] if hit else None
        return SimpleNamespace(hit=hit, best_result=SimpleNamespace(**best) if best else None,
                               raw_detail={"all": all_results, "filtered": [best] if best else [], "best": best})


class NameFallbackTests(unittest.TestCase):
    def setUp(self):
        self.context = FakeOCRContext()
        self.matcher = SimpleNamespace(names=frozenset(["烬", "蔚", "娑娜", "亚索", "提莫"]), match=Mock())
        self.matcher.match.return_value = {
            "accepted":True, "name":"蔚", "first":{"name":"蔚","score":.415},
            "second":{"name":"慎","score":.001}, "margin":.414, "elapsed_ms":30.,
        }
        self.image = np.zeros((720,1266,3), dtype=np.uint8)
        for x, y, width, height in ShopLayout().card_boxes:
            self.image[y:y + height, x:x + width] = 100
        self.reader = ShopReader(self.context, name_matcher=self.matcher)
        self.first_roi = ShopLayout().name_boxes[0]

    def read(self):
        with patch("shop_vision.selection_overlay", return_value=False):
            return self.reader.read(self.image)

    def test_normal_catalogue_name_does_not_invoke_candidate_model(self):
        snapshot = self.read()
        self.assertEqual(snapshot.cards[0].name, "烬")
        self.matcher.match.assert_not_called()
        self.assertFalse(self.reader.last_name_matches)

    def test_normal_ocr_works_without_candidate_dictionary_or_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            resource = Path(temporary)
            (resource / "catalogue").mkdir()
            with (resource / "catalogue/大橘大利_英雄.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["名称"])
                writer.writerows([[name] for name in self.matcher.names])
            matcher = CatalogueNameMatcher(resource)
            self.reader = ShopReader(self.context, name_matcher=matcher)
            snapshot = self.read()
            self.assertFalse(snapshot.errors)
            self.assertIsNone(matcher._candidates)
            self.assertIsNone(matcher._session)

    def test_missing_dictionary_is_logged_only_when_fallback_is_needed(self):
        with tempfile.TemporaryDirectory() as temporary:
            resource = Path(temporary)
            (resource / "catalogue").mkdir()
            with (resource / "catalogue/大橘大利_英雄.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["名称"])
                writer.writerows([[name] for name in self.matcher.names])
            matcher = CatalogueNameMatcher(resource)
            self.reader = ShopReader(self.context, name_matcher=matcher)
            self.context.values[self.first_roi] = ("蔚", .4)
            snapshot = self.read()
            self.assertIn("unreadable_slot_0", snapshot.errors)
            self.assertIn("OCR 字典", self.reader.last_name_matches[0]["reason"])
            self.assertIsNone(matcher._session)

    def test_low_score_keeps_native_box_and_accepts_candidate_margin(self):
        self.context.values[self.first_roi] = ("蔚", .4149)
        snapshot = self.read()
        self.assertEqual((snapshot.cards[0].name, snapshot.cards[0].price), ("蔚",2))
        self.assertTrue(snapshot.cards[0].available)
        self.assertNotIn("unreadable_slot_0", snapshot.errors)
        self.assertAlmostEqual(snapshot.cards[0].confidence, .415)
        self.assertAlmostEqual(self.reader.last_name_matches[0]["raw_score"], .4149)
        self.assertEqual(self.matcher.match.call_args.args[0].shape, (15,14,3))
        self.assertTrue(all(call["threshold"] == .85 for call in self.context.calls))

    def test_low_score_best_result_keeps_box_even_when_native_reports_hit(self):
        original = self.context.one
        def force_hit(params):
            detail = original(params)
            if tuple(params["roi"]) == self.first_roi:
                detail.hit = True
                detail.best_result = SimpleNamespace(text="蔚", score=.4, box=self.context.boxes[self.first_roi])
            return detail
        with patch.object(self.context, "one", side_effect=force_hit):
            snapshot = self.read()
        self.assertEqual(snapshot.cards[0].name, "蔚")
        self.assertEqual(self.matcher.match.call_args.args[0].shape, (15, 14, 3))

    def test_english_or_numeric_ocr_misread_keeps_its_detected_name_box(self):
        for text in ("B", "3"):
            with self.subTest(text=text):
                self.matcher.match.reset_mock()
                self.context.values[self.first_roi] = (text, .4)
                snapshot = self.read()
                self.assertEqual(snapshot.cards[0].name, "蔚")
                self.assertEqual(self.reader.last_name_matches[0]["raw_text"], text)
                self.assertEqual(self.matcher.match.call_args.args[0].shape, (15, 14, 3))

    def test_high_score_name_outside_catalogue_also_uses_candidates(self):
        self.context.values[self.first_roi] = ("萌", .96)
        snapshot = self.read()
        self.assertEqual(snapshot.cards[0].name, "蔚")
        self.assertEqual(self.reader.last_name_matches[0]["raw_text"], "萌")

    def test_rejected_candidate_remains_unknown(self):
        self.context.values[self.first_roi] = ("蔚", .4)
        self.matcher.match.return_value = {
            "accepted":False,"name":"","first":{"name":"蔚","score":.4},
            "second":{"name":"慎","score":.3},"margin":.1,"elapsed_ms":30.,
        }
        snapshot = self.read()
        self.assertFalse(snapshot.cards[0].available)
        self.assertEqual(snapshot.cards[0].name, "")
        self.assertIn("unreadable_slot_0", snapshot.errors)

    def test_price_failure_does_not_invoke_candidate_model(self):
        self.context.values[self.first_roi] = ("蔚", .4)
        self.context.values[ShopLayout().price_boxes[0]] = ("2", .2)
        self.read()
        self.matcher.match.assert_not_called()

    def test_nonshop_screen_does_not_invoke_candidate_model(self):
        self.context.values[self.first_roi] = ("蔚", .4)
        self.context.values[DEFAULT_ROIS["refresh_label"]] = ("未知画面", .99)
        snapshot = self.read()
        self.assertFalse(snapshot.is_open)
        self.matcher.match.assert_not_called()

    def test_empty_slot_does_not_invoke_candidate_model(self):
        self.context.values[self.first_roi] = ("", 0.)
        self.context.values[ShopLayout().price_boxes[0]] = ("", 0.)
        x, y, width, height = ShopLayout().card_boxes[0]
        self.image[y:y + height, x:x + width] = 0
        snapshot = self.read()
        self.assertTrue(snapshot.cards[0].empty)
        self.matcher.match.assert_not_called()

    def test_dark_slot_with_false_text_and_price_does_not_guess_a_hero(self):
        self.context.values[self.first_roi] = ("蔚", .4)
        x, y, width, height = ShopLayout().card_boxes[0]
        self.image[y:y + height, x:x + width] = 0
        snapshot = self.read()
        self.assertIn("unreadable_slot_0", snapshot.errors)
        self.matcher.match.assert_not_called()

    def test_no_detected_text_box_is_not_guessed_from_whole_title(self):
        self.context.values[self.first_roi] = ("蔚", .4)
        self.context.boxes[self.first_roi] = None
        snapshot = self.read()
        self.assertIn("unreadable_slot_0", snapshot.errors)
        self.matcher.match.assert_not_called()
        self.assertFalse(self.reader.last_name_matches[0]["accepted"])

    def test_model_failure_is_logged_and_remains_unknown(self):
        self.context.values[self.first_roi] = ("蔚", .4)
        self.matcher.match.side_effect = RuntimeError("模型不可用")
        snapshot = self.read()
        self.assertIn("unreadable_slot_0", snapshot.errors)
        self.assertIn("模型不可用", self.reader.last_name_matches[0]["reason"])


if __name__ == "__main__":
    unittest.main()
