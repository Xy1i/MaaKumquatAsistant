"""批量请求与原逐项 OCR 对照；画面变化后重新识别。"""

from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
from shop_vision import DEFAULT_ROIS, STAGE_PATTERN, ShopLayout, ShopReader
from test_name_fallback import FakeOCRContext


class IndividualReader(ShopReader):
    def _prepare_batch(self, image):
        pass


class BrokenBatchContext(FakeOCRContext):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def run_recognition(self, entry, image, pipeline_override):
        result = super().run_recognition(entry, image, pipeline_override)
        if pipeline_override[entry]["recognition"] != "And":
            return result
        if self.mode == "exception":
            raise RuntimeError("当前引擎不支持批量识别")
        if self.mode == "missing":
            return None
        if self.mode == "short":
            result.raw_detail.pop()
        elif self.mode == "swapped":
            result.raw_detail[0], result.raw_detail[1] = result.raw_detail[1], result.raw_detail[0]
        elif self.mode == "bad_structure":
            result.raw_detail[0]["detail"] = []
        elif self.mode == "bad_filtered":
            result.raw_detail[0]["detail"][0]["detail"]["filtered"] = None
        elif self.mode == "bad_score":
            result.raw_detail[0]["detail"][0]["detail"]["best"]["score"] = True
        return result


class ShopOCRBatchTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((720, 1266, 3), 100, dtype=np.uint8)
        self.context = FakeOCRContext()
        self.reader = ShopReader(self.context)

    def read(self, reader=None):
        with patch("shop_vision.selection_overlay", return_value=False):
            return (reader or self.reader).read(self.image)

    def test_one_request_contains_every_original_region_and_threshold(self):
        snapshot = self.read()
        self.assertTrue(self.reader.last_batch_used)
        self.assertEqual(len(self.context.requests), 1)
        specs = [row["any_of"][0] for row in self.context.requests[0]["all_of"]]
        self.assertEqual(len(specs), 17)
        self.assertTrue(all(spec["threshold"] == .85 for spec in specs))
        self.assertEqual(len({tuple(spec["roi"]) for spec in specs}), 17)
        stage = next(spec for spec in specs if tuple(spec["roi"]) == DEFAULT_ROIS["stage"])
        self.assertEqual(stage["expected"], [STAGE_PATTERN])
        self.assertFalse(stage["only_rec"])
        self.assertEqual([card.name for card in snapshot.cards], ["烬", "蔚", "娑娜", "亚索", "提莫"])
        self.assertEqual([card.price for card in snapshot.cards], [2] * 5)

    def test_batch_and_individual_results_are_identical(self):
        for scenario in ("normal", "empty", "low_name", "low_price", "ambiguous_stage"):
            with self.subTest(scenario=scenario):
                self.image = np.full((720, 1266, 3), 100, dtype=np.uint8)
                context = FakeOCRContext()
                if scenario == "empty":
                    context.values[ShopLayout().name_boxes[0]] = ("", 0.)
                    context.values[ShopLayout().price_boxes[0]] = ("", 0.)
                    x, y, width, height = ShopLayout().card_boxes[0]
                    self.image[y:y + height, x:x + width] = 0
                elif scenario == "low_name":
                    context.values[ShopLayout().name_boxes[0]] = ("蔚", .4)
                elif scenario == "low_price":
                    context.values[ShopLayout().price_boxes[0]] = ("2", .4)
                elif scenario == "ambiguous_stage":
                    original = context.one
                    def ambiguous(spec):
                        result = original(spec)
                        if tuple(spec["roi"]) == DEFAULT_ROIS["stage"]:
                            result.raw_detail["all"].append({"text": "2-2", "score": .99,
                                                             "box": DEFAULT_ROIS["stage"]})
                        return result
                    context.one = ambiguous
                batch_reader, individual_reader = ShopReader(context), IndividualReader(context)
                batch = self.read(batch_reader)
                individual = self.read(individual_reader)
                self.assertTrue(batch_reader.last_batch_used)
                self.assertEqual(replace(batch, captured_at=0), replace(individual, captured_at=0))
                self.assertEqual(batch_reader.last_reads, individual_reader.last_reads)

    def test_empty_name_does_not_short_circuit_other_regions(self):
        self.context.values[ShopLayout().name_boxes[0]] = ("", 0.)
        self.context.values[ShopLayout().price_boxes[0]] = ("", 0.)
        self.image[600:711, 359:493] = 0
        snapshot = self.read()
        self.assertTrue(snapshot.cards[0].empty)
        self.assertEqual(snapshot.cards[4].name, "提莫")
        self.assertTrue(self.reader.last_batch_used)
        self.assertEqual(len(self.context.calls), 17)

    def test_blank_only_rec_candidate_keeps_successful_absence(self):
        original = self.context.one
        def blank_price(spec):
            result = original(spec)
            if tuple(spec["roi"]) == ShopLayout().price_boxes[0]:
                result.raw_detail["all"] = [{"text": "", "score": 0., "box": spec["roi"]}]
            return result
        self.context.one = blank_price
        self.context.values[ShopLayout().name_boxes[0]] = ("", 0.)
        self.context.values[ShopLayout().price_boxes[0]] = ("", 0.)
        self.image[600:711, 359:493] = 0
        snapshot = self.read()
        self.assertTrue(snapshot.cards[0].empty)
        self.assertTrue(self.reader.last_batch_used)
        self.assertTrue(self.reader.last_reads["price_0"].read_succeeded)

    def test_gold_region_is_removed_after_starting_balance_is_known(self):
        self.reader.read_gold = False
        snapshot = self.read()
        specs = [row["any_of"][0] for row in self.context.requests[0]["all_of"]]
        self.assertEqual(len(specs), 16)
        self.assertFalse(any(tuple(spec["roi"]) == DEFAULT_ROIS["gold"] for spec in specs))
        self.assertIsNone(snapshot.gold)
        self.assertNotIn("unreadable_gold", snapshot.errors)

    def test_low_numeric_or_english_name_keeps_box_for_candidate_matching(self):
        matcher = SimpleNamespace(names=frozenset(["烬", "蔚", "娑娜", "亚索", "提莫"]), match=Mock())
        matcher.match.return_value = {"accepted": True, "name": "蔚", "first": {"name": "蔚", "score": .7}}
        reader = ShopReader(self.context, name_matcher=matcher)
        for text in ("3", "B"):
            with self.subTest(text=text):
                self.context.values[ShopLayout().name_boxes[0]] = (text, .4)
                snapshot = self.read(reader)
                self.assertTrue(reader.last_batch_used)
                self.assertEqual(snapshot.cards[0].name, "蔚")
                self.assertEqual(reader.last_name_matches[0]["raw_text"], text)
                self.assertEqual(matcher.match.call_args.args[0].shape, (15, 14, 3))
        matcher.match.reset_mock()
        self.context.values[ShopLayout().price_boxes[0]] = ("2", .4)
        x, y, _, _ = ShopLayout().price_boxes[0]
        self.image[y, x] += 1  # 模拟价格画面真的变了，不能只改 Fake 返回值。
        self.read(reader)
        matcher.match.assert_not_called()

    def test_invalid_or_unsupported_batch_falls_back_to_individual_reads(self):
        for mode in ("missing", "short", "swapped", "bad_structure", "bad_filtered", "bad_score", "exception"):
            with self.subTest(mode=mode):
                context = BrokenBatchContext(mode)
                reader = ShopReader(context)
                snapshot = self.read(reader)
                self.assertFalse(reader.last_batch_used)
                self.assertEqual(len(context.requests), 18)
                self.assertEqual((snapshot.gold, snapshot.level, snapshot.stage), (15, 3, "2-1"))
                self.assertEqual(snapshot.cards[4].name, "提莫")
                self.assertEqual(snapshot.errors, ())

    def test_changed_frame_reads_again_and_clears_same_frame_temporary_results(self):
        self.read()
        self.context.values[DEFAULT_ROIS["gold"]] = ("12", .99)
        x, y, _, _ = DEFAULT_ROIS["gold"]
        self.image[y, x] += 1
        self.assertEqual(self.read().gold, 12)
        self.assertEqual(len(self.context.requests), 2)
        self.assertTrue(all(request["recognition"] == "And" for request in self.context.requests))
        self.assertEqual(self.reader._batch_results, {})
        self.assertIsNone(self.reader._batch_image)

    def test_individual_read_after_batch_uses_fresh_result(self):
        self.read()
        self.context.values[DEFAULT_ROIS["gold"]] = ("8", .99)
        x, y, _, _ = DEFAULT_ROIS["gold"]
        self.image[y, x] += 1
        result = self.reader.read_text(self.image, DEFAULT_ROIS["gold"])
        self.assertEqual(result.text, "8")
        self.assertEqual(self.context.requests[-1]["recognition"], "OCR")

    def test_exception_during_snapshot_clears_temporary_batch_results(self):
        with patch.object(self.reader, "_read_snapshot", side_effect=ValueError("读取中断")):
            with self.assertRaisesRegex(ValueError, "读取中断"):
                self.read()
        self.assertTrue(self.reader.last_batch_used)
        self.assertEqual(self.reader._batch_results, {})
        self.assertIsNone(self.reader._batch_image)


if __name__ == "__main__":
    unittest.main()
