"""回合文字会随顶部图标移动；读取完整回合，不把倒计时当作回合。"""

from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
from shop_vision import DEFAULT_ROIS, ShopLayout, ShopReader


class StageOCRContext:
    def __init__(self, results, roi=None):
        self.results = results
        self.roi = tuple(roi or DEFAULT_ROIS["stage"])
        self.calls = []

    def run_recognition(self, entry, image, pipeline_override):
        params = pipeline_override[entry]
        self.calls.append(params)
        if params["recognition"] == "And":
            rows = []
            for node in params["all_of"]:
                result = self.run_recognition(entry, image, {entry: node["any_of"][0]})
                raw = result.raw_detail if result else {"all": [], "filtered": [], "best": None}
                rows.append({"algorithm": "Or", "detail": [{"algorithm": "OCR", "detail": raw}]})
            return SimpleNamespace(hit=True, raw_detail=rows)
        if tuple(params["roi"]) != self.roi or self.results is None:
            return None
        filtered = [item for item in self.results
                    if item["score"] >= params["threshold"]
                    and (not params.get("expected") or any(
                        re.search(pattern, item["text"]) for pattern in params["expected"]))]
        best = max(filtered, key=lambda item: item["score"]) if filtered else None
        return SimpleNamespace(
            hit=bool(filtered), best_result=SimpleNamespace(**best) if best else None,
            raw_detail={"all": self.results, "filtered": filtered, "best": best},
        )


def detected(text, score=.99, box=(514, 7, 24, 16)):
    return {"text": text, "score": score, "box": list(box)}


class ShopStageTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((720, 1266, 3), dtype=np.uint8)

    def read(self, results):
        context = StageOCRContext(results)
        reader = ShopReader(context)
        result = reader.read_stage(self.image, reader.layout.roi("stage", self.image))
        self.assertFalse(context.calls[-1]["only_rec"])
        self.assertEqual(context.calls[-1]["threshold"], .85)
        return result

    def test_moving_round_text_is_found_without_the_old_fixed_position(self):
        for stage, box in (("1-4", (514, 7, 24, 16)), ("2-1", (459, 7, 24, 16))):
            with self.subTest(stage=stage):
                result = self.read([detected(stage, box=box)])
                self.assertTrue(result.valid)
                self.assertEqual((result.text, result.box), (stage, box))

    def test_countdown_and_icon_noise_do_not_replace_round(self):
        result = self.read([detected("G", .99), detected("26", .9999), detected("2-1", .96)])
        self.assertTrue(result.valid)
        self.assertEqual(result.text, "2-1")

    def test_only_a_complete_positive_round_format_is_accepted(self):
        for text in ("26", "2/3", "0-1", "2-0", "1-4 20", "12-345", "x1-4", "1-4x"):
            with self.subTest(text=text):
                self.assertFalse(self.read([detected(text)]).valid)

    def test_score_threshold_stays_at_the_normal_ocr_threshold(self):
        self.assertFalse(self.read([detected("1-4", .849)]).valid)
        self.assertTrue(self.read([detected("1-4", .85)]).valid)

    def test_whitespace_and_dash_variants_are_normalized(self):
        for text in (" 2 - 1 ", "2－1", "2—1", "2–1", "\u30002 － 1\u3000"):
            with self.subTest(text=text):
                result = self.read([detected(text)])
                self.assertTrue(result.valid)
                self.assertEqual(result.text, "2-1")

    def test_two_different_rounds_are_ambiguous_even_with_different_scores(self):
        result = self.read([detected("1-4", .999), detected("2-1", .90)])
        self.assertFalse(result.valid)

    def test_duplicate_boxes_for_one_round_use_the_best_score(self):
        best_box = (459, 7, 24, 16)
        result = self.read([detected("2—1", .90), detected("2-1", .99, best_box)])
        self.assertTrue(result.valid)
        self.assertEqual((result.text, result.score, result.box), ("2-1", .99, best_box))

    def test_missing_recognition_does_not_reuse_an_earlier_round(self):
        context = StageOCRContext([detected("1-4")])
        reader = ShopReader(context)
        self.assertTrue(reader.read_stage(self.image, context.roi).valid)
        self.image[8, 515] = 1
        context.results = None
        self.assertFalse(reader.read_stage(self.image, context.roi).valid)
        self.image[8, 515] = 2
        context.results = []
        self.assertFalse(reader.read_stage(self.image, context.roi).valid)

    def test_full_snapshot_scales_the_search_region_with_image_size(self):
        image = np.zeros((1440, 2532, 3), dtype=np.uint8)
        roi = (800, 0, 900, 84)
        box = (1028, 14, 48, 32)
        context = StageOCRContext([detected("1-4", box=box)], roi=roi)
        reader = ShopReader(context, ShopLayout())
        with patch("shop_vision.selection_overlay", return_value=False):
            snapshot = reader.read(image)
        self.assertEqual(snapshot.stage, "1-4")
        self.assertEqual(reader.last_reads["stage"].box, box)
        stage_calls = [params for params in context.calls if tuple(params.get("roi", [])) == roi]
        self.assertEqual(len(stage_calls), 1)
        self.assertFalse(stage_calls[0]["only_rec"])


if __name__ == "__main__":
    unittest.main()
