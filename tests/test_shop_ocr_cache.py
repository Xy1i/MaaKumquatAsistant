"""只复用像素和参数相同的成功 OCR；失败仍重新识别。"""

from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
from shop_vision import DEFAULT_ROIS, OCR_CACHE_LIMIT, STAGE_PATTERN, ShopLayout, ShopReader
from test_name_fallback import FakeOCRContext


class ShopOCRCacheTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((720, 1266, 3), 100, dtype=np.uint8)
        self.context = FakeOCRContext()
        self.reader = ShopReader(self.context)

    def read(self, image=None, reader=None):
        with patch("shop_vision.selection_overlay", return_value=False):
            return (reader or self.reader).read(self.image if image is None else image)

    def test_identical_regions_reuse_successful_results_and_keep_fresh_snapshot_time(self):
        with patch("shop_vision.time.monotonic", side_effect=[10.0, 11.0]):
            first = self.read()
            second = self.read(self.image.copy())
        self.assertEqual(replace(first, captured_at=0), replace(second, captured_at=0))
        self.assertGreater(second.captured_at, first.captured_at)
        self.assertEqual(len(self.context.requests), 1)
        self.assertEqual(self.reader.last_ocr_stats, {"rpc_calls": 0, "cache_hits": 17})
        self.assertEqual(self.reader._batch_results, {})
        self.assertIsNone(self.reader._batch_image)

    def test_pixels_outside_all_ocr_regions_do_not_invalidate_successes(self):
        self.read()
        changed = self.image.copy()
        changed[100, 100] += 1
        self.assertEqual(self.read(changed).gold, 15)
        self.assertEqual(len(self.context.requests), 1)
        self.assertEqual(self.reader.last_ocr_stats["cache_hits"], 17)

    def test_one_changed_pixel_rechecks_only_its_name_region(self):
        self.read()
        roi = ShopLayout().name_boxes[0]
        changed = self.image.copy()
        changed[roi[1], roi[0]] += 1
        self.context.values[roi] = ("蔚", .99)
        snapshot = self.read(changed)
        self.assertEqual(snapshot.cards[0].name, "蔚")
        specs = self.context.requests[-1]["all_of"]
        self.assertEqual(len(specs), 1)
        self.assertEqual(tuple(specs[0]["any_of"][0]["roi"]), roi)
        self.assertEqual(self.reader.last_ocr_stats, {"rpc_calls": 1, "cache_hits": 16})

    def test_in_place_pixel_changes_do_not_mutate_saved_crop(self):
        self.read()
        roi = DEFAULT_ROIS["gold"]
        self.image[roi[1], roi[0]] += 1
        self.context.values[roi] = ("12", .99)
        self.assertEqual(self.read().gold, 12)
        self.assertEqual(self.reader.last_ocr_stats["rpc_calls"], 1)

    def test_low_score_is_attempted_again_even_with_identical_pixels(self):
        roi = ShopLayout().name_boxes[0]
        self.context.values[roi] = ("烬", .4)
        self.assertIn("unreadable_slot_0", self.read().errors)
        self.context.values[roi] = ("烬", .99)
        self.assertEqual(self.read().cards[0].name, "烬")
        self.assertEqual(len(self.context.requests), 2)
        self.assertEqual(len(self.context.requests[-1]["all_of"]), 1)

    def test_empty_regions_are_rechecked_instead_of_becoming_a_permanent_empty_slot(self):
        layout = ShopLayout()
        self.context.values[layout.name_boxes[0]] = ("", 0.)
        self.context.values[layout.price_boxes[0]] = ("", 0.)
        x, y, width, height = layout.card_boxes[0]
        self.image[y:y + height, x:x + width] = 0
        self.assertTrue(self.read().cards[0].empty)
        self.assertTrue(self.read().cards[0].empty)
        self.assertEqual(len(self.context.requests[-1]["all_of"]), 2)
        self.assertEqual(self.reader.last_ocr_stats["cache_hits"], 15)

    def test_ambiguous_stage_is_not_cached(self):
        original = self.context.one
        ambiguous = True
        def recognize(spec):
            result = original(spec)
            if ambiguous and tuple(spec["roi"]) == DEFAULT_ROIS["stage"]:
                result.raw_detail["all"].append({"text": "2-2", "score": .99,
                                                  "box": DEFAULT_ROIS["stage"]})
            return result
        self.context.one = recognize
        self.assertIsNone(self.read().stage)
        ambiguous = False
        self.assertEqual(self.read().stage, "2-1")
        self.assertEqual(len(self.context.requests[-1]["all_of"]), 1)

    def test_expected_threshold_and_recognition_mode_are_part_of_the_key(self):
        roi = DEFAULT_ROIS["gold"]
        self.assertTrue(self.reader.read_text(self.image, roi).valid)
        self.assertTrue(self.reader.read_text(self.image, roi, expected="[0-9]+").valid)
        self.assertTrue(self.reader.read_text(self.image, roi, only_rec=False).valid)
        self.reader.min_score = .9
        self.assertTrue(self.reader.read_text(self.image, roi).valid)
        self.assertEqual(len(self.context.requests), 4)

    def test_image_dimensions_and_roi_are_part_of_the_key(self):
        roi = DEFAULT_ROIS["gold"]
        self.reader.read_text(self.image, roi)
        bigger = np.full((1440, 2532, 3), 100, dtype=np.uint8)
        self.reader.read_text(bigger, roi)
        other_roi = DEFAULT_ROIS["refresh_cost"]
        self.reader.read_text(self.image, other_roi)
        self.assertEqual(len(self.context.requests), 3)

    def test_individual_and_batch_reads_share_only_accepted_results(self):
        roi = DEFAULT_ROIS["gold"]
        self.reader.read_text(self.image, roi)
        self.read()
        self.assertEqual(len(self.context.requests[1]["all_of"]), 16)
        count = len(self.context.requests)
        self.assertEqual(self.reader.read_text(self.image, roi).text, "15")
        self.assertEqual(len(self.context.requests), count)

    def test_external_mutation_of_raw_and_returned_details_does_not_poison_cache(self):
        original = self.context.one
        returned = []
        def recognize(spec):
            result = original(spec)
            returned.append(result)
            return result
        self.context.one = recognize
        roi = DEFAULT_ROIS["gold"]
        self.reader.read_text(self.image, roi)
        returned[0].best_result.text = "99"
        returned[0].raw_detail["all"][0]["text"] = "99"
        detail = self.reader._run_ocr(self.image, roi, only_rec=True)
        self.assertEqual(detail.best_result.text, "15")
        detail.best_result.text = "88"
        detail.raw_detail["all"][0]["text"] = "88"
        self.assertEqual(self.reader.read_text(self.image, roi).text, "15")
        self.assertEqual(len(self.context.requests), 1)

    def test_invalid_result_structure_is_not_cached(self):
        roi = DEFAULT_ROIS["gold"]
        original = self.context.one
        broken = True
        def recognize(spec):
            result = original(spec)
            if broken:
                result.raw_detail["all"] = [{}]
            return result
        self.context.one = recognize
        self.assertTrue(self.reader.read_text(self.image, roi).valid)
        broken = False
        self.assertTrue(self.reader.read_text(self.image, roi).valid)
        self.assertEqual(len(self.context.requests), 2)

    def test_high_score_but_invalid_field_text_is_not_kept_as_a_success(self):
        for key, text in (("gold", "O"), ("level", "4級"), ("refresh_cost", "-1"),
                          ("free_refreshes", "O"), ("refresh_label", "刷禁"),
                          ("experience_label", "购买経验")):
            with self.subTest(key=key):
                context = FakeOCRContext()
                roi = DEFAULT_ROIS[key]
                original = context.values[roi]
                context.values[roi] = (text, .99)
                reader = ShopReader(context)
                self.read(reader=reader)
                context.values[roi] = original
                recovered = self.read(reader=reader)
                self.assertFalse(recovered.errors)
                self.assertTrue(recovered.is_open)
                self.assertEqual(len(context.requests), 2)
                self.assertEqual(len(context.requests[-1]["all_of"]), 1)

    def test_invalid_actual_price_is_retried_with_identical_pixels(self):
        roi = ShopLayout().price_boxes[0]
        self.context.values[roi] = ("-1", .99)
        self.assertIn("unreadable_slot_0", self.read().errors)
        self.context.values[roi] = ("2", .99)
        self.assertEqual(self.read().cards[0].price, 2)
        self.assertEqual(len(self.context.requests[-1]["all_of"]), 1)

    def test_name_outside_catalogue_is_retried_even_after_candidate_acceptance(self):
        roi = ShopLayout().name_boxes[0]
        self.context.values[roi] = ("萌", .99)
        matcher = SimpleNamespace(names=frozenset(["烬", "蔚", "娑娜", "亚索", "提莫"]), match=Mock())
        matcher.match.return_value = {"accepted": True, "name": "蔚", "first": {"name": "蔚", "score": .7}}
        reader = ShopReader(self.context, name_matcher=matcher)
        self.assertEqual(self.read(reader=reader).cards[0].name, "蔚")
        self.assertEqual(matcher.match.call_count, 1)
        self.context.values[roi] = ("烬", .99)
        self.assertEqual(self.read(reader=reader).cards[0].name, "烬")
        self.assertEqual(matcher.match.call_count, 1)
        self.assertEqual(len(self.context.requests[-1]["all_of"]), 1)

    def test_cache_has_a_fixed_limit_and_evicts_least_recently_used_entries(self):
        roi = DEFAULT_ROIS["gold"]
        for index in range(OCR_CACHE_LIMIT + 1):
            self.assertTrue(self.reader.read_text(self.image, roi, expected="[0-9]+" + "(?:)" * index).valid)
        self.assertEqual(len(self.reader._ocr_cache), OCR_CACHE_LIMIT)
        self.reader.read_text(self.image, roi, expected="[0-9]+")
        self.assertEqual(len(self.context.requests), OCR_CACHE_LIMIT + 2)

    def test_reader_lifecycle_and_explicit_clear_isolate_cache(self):
        self.read()
        self.read(reader=ShopReader(self.context))
        self.reader.clear_ocr_cache()
        self.read()
        self.assertEqual(len(self.context.requests), 3)

    def test_replacing_an_unknown_context_clears_results(self):
        self.read()
        changed = FakeOCRContext()
        changed.values[DEFAULT_ROIS["gold"]] = ("7", .99)
        self.reader.context = changed
        self.assertEqual(self.read().gold, 7)
        self.assertEqual(len(changed.requests), 1)

    def test_same_task_callbacks_reuse_but_task_device_and_resource_changes_clear(self):
        def context(task_id=1, device_uuid="first-device", resource_hash="first"):
            value = FakeOCRContext()
            value.get_task_job = lambda: SimpleNamespace(job_id=task_id)
            value.tasker = SimpleNamespace(controller=SimpleNamespace(uuid=device_uuid),
                                          resource=SimpleNamespace(hash=resource_hash))
            return value
        first = context()
        self.reader.context = first
        self.read()
        same_host = context()
        self.reader.context = same_host
        self.assertEqual(self.read().gold, 15)
        self.assertFalse(hasattr(same_host, "requests"))
        for changes in ({"device_uuid": "another-device"},
                        {"task_id": 4}, {"resource_hash": "new"}):
            with self.subTest(changes=changes):
                changed = context(**changes)
                changed.values[DEFAULT_ROIS["gold"]] = ("7", .99)
                self.reader.context = changed
                self.assertEqual(self.read().gold, 7)
                self.assertEqual(len(changed.requests), 1)
                self.reader.context = first
                self.read()


if __name__ == "__main__":
    unittest.main()
