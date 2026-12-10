"""候选评分的数学边界与全部 catalogue 名称的功能路径验证。"""

import csv
import itertools
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
from shop_name_matcher import CatalogueNameMatcher


class CatalogueNameMatcherTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.resource = Path(self.temporary.name)
        (self.resource / "catalogue").mkdir()
        (self.resource / "model/ocr").mkdir(parents=True)

    def make_matcher(self, names, keys=None):
        keys = sorted({char for name in names for char in name}) if keys is None else keys
        with (self.resource / "catalogue/大橘大利_英雄.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["名称"])
            writer.writerows([[name] for name in names])
        (self.resource / "model/ocr/keys.txt").write_text("\n".join(keys) + "\n", encoding="utf-8")
        return CatalogueNameMatcher(self.resource)

    @staticmethod
    def one_hot_name(matcher, name):
        # 独立构造 blank,char,blank,char,...，重复字也有中间blank。
        candidates = matcher._prepare_candidates()
        ids = [0]
        for char in name:
            ids.extend([candidates.character_ids[char], 0])
        result = np.zeros((len(ids), len(candidates.keys)), dtype=np.float32)
        result[np.arange(len(ids)), ids] = 1
        return result

    def test_all_121_catalogue_names_have_a_functional_candidate_path(self):
        with (ROOT / "assets/resource/catalogue/大橘大利_英雄.csv").open(encoding="utf-8-sig", newline="") as stream:
            names = [row["名称"] for row in csv.DictReader(stream)]
        matcher = self.make_matcher(names)
        self.assertEqual(len(matcher.names), 121)
        self.assertTrue({"彗", "易"}.issubset(matcher.names))
        for name in names:
            with self.subTest(name=name):
                result = matcher.rank_probabilities(self.one_hot_name(matcher, name))
                self.assertTrue(result["accepted"])
                self.assertEqual(result["name"], name)
                self.assertAlmostEqual(result["first"]["score"], 1.)
        self.assertIsNone(matcher._session)

    def test_current_real_dictionary_supports_all_names_including_hwei_and_yi(self):
        resource = ROOT / "assets/resource"
        if not (resource / "model/ocr/keys.txt").is_file():
            self.skipTest("Requires the local Maa OCR dictionary")
        matcher = CatalogueNameMatcher(resource)
        matcher._prepare_candidates()
        self.assertEqual(len(matcher.names), 121)
        self.assertTrue({"彗", "易"}.issubset(matcher.names))
        self.assertIsNone(matcher._session)

    def test_ctc_matches_exhaustive_paths_including_repeated_characters(self):
        names = ["A", "B", "AA", "AB", "BA", "BB", "ABA"]
        matcher = self.make_matcher(names, keys=["A", "B"])
        probabilities = np.array([[.3, .4, .3, 0], [.4, .2, .4, 0],
                                  [.1, .6, .3, 0], [.5, .1, .4, 0]])
        totals = {name: 0. for name in names}
        for path in itertools.product(range(3), repeat=4):
            previous = None
            text = ""
            for token in path:
                if token != previous and token:
                    text += matcher._prepare_candidates().keys[token]
                previous = token
            if text in totals:
                totals[text] += float(np.prod([probabilities[t, token] for t, token in enumerate(path)]))
        actual = matcher._ctc_probabilities(probabilities)
        np.testing.assert_allclose(actual, [totals[name] for name in names], atol=1e-12)

    def test_blank_tie_and_small_margin_do_not_choose_a_name(self):
        matcher = self.make_matcher(["甲", "乙"], keys=["甲", "乙"])
        for distribution in ([1., 0, 0, 0], [0, .5, .5, 0], [0, .55, .45, 0], [0, .6, .4, 0]):
            with self.subTest(distribution=distribution):
                result = matcher.rank_probabilities(np.array([distribution]))
                self.assertFalse(result["accepted"])
                self.assertEqual(result["name"], "")
        result = matcher.rank_probabilities(np.array([[0, .61, .39, 0]]))
        self.assertTrue(result["accepted"])
        self.assertEqual(result["name"], "甲")

    def test_scores_keep_probability_mass_outside_the_catalogue(self):
        matcher = self.make_matcher(["甲", "乙"], keys=["甲", "乙", "外"])
        result = matcher.rank_probabilities(np.array([[0, .3, .2, .5, 0]]))
        self.assertAlmostEqual(result["first"]["score"], .3)
        self.assertAlmostEqual(result["second"]["score"], .2)
        self.assertFalse(result["accepted"])

    def test_missing_dictionary_char_is_reported_instead_of_dropping_hero(self):
        with self.assertRaisesRegex(ValueError, "易"):
            self.make_matcher(["彗", "易"], keys=["彗"])._prepare_candidates()

    def test_missing_model_is_only_reported_when_fallback_is_used(self):
        matcher = self.make_matcher(["甲", "乙"])
        self.assertIsNone(matcher._session)
        with self.assertRaisesRegex(RuntimeError, "缺少弈子名称识别模型"):
            matcher.match(np.zeros((10, 20, 3), dtype=np.uint8))

    def test_match_result_is_json_friendly_and_model_session_is_reused(self):
        import json
        matcher = self.make_matcher(["彗", "易"])
        probabilities = self.one_hot_name(matcher, "彗")
        session = Mock()
        input_info = Mock()
        input_info.name = "x"
        session.get_inputs.return_value = [input_info]
        session.run.return_value = [probabilities[None]]
        (self.resource / "model/ocr/rec.onnx").write_bytes(b"mock model")
        runtime = Mock()
        runtime.InferenceSession.return_value = session
        self.assertIsNone(matcher._session)
        with patch.dict(sys.modules, {"onnxruntime": runtime}):
            for _ in range(2):
                result = matcher.match(np.zeros((10, 20, 3), dtype=np.uint8))
                self.assertTrue(result["accepted"])
                self.assertEqual(result["name"], "彗")
                json.dumps(result, allow_nan=False)
        self.assertEqual(runtime.InferenceSession.call_count, 1)
        self.assertEqual(session.run.call_count, 2)

    def test_missing_runtime_dependency_has_a_clear_error(self):
        matcher = self.make_matcher(["甲", "乙"])
        (self.resource / "model/ocr/rec.onnx").write_bytes(b"mock model")
        with patch.dict(sys.modules, {"onnxruntime": None}):
            with self.assertRaisesRegex(RuntimeError, "onnxruntime"):
                matcher.match(np.zeros((10, 20, 3), dtype=np.uint8))
        self.assertIsNone(matcher._session)

    def test_unexpected_model_output_is_rejected_before_candidate_scoring(self):
        matcher = self.make_matcher(["甲", "乙"])
        session = Mock()
        matcher._session = session
        matcher._input_name = "x"
        outputs = [[], [{}], [np.zeros((2, 4, 4), dtype=np.float32)],
                   [np.zeros((1, 4, 4), dtype=np.uint8)]]
        for output in outputs:
            with self.subTest(output=type(output[0]).__name__ if output else "empty"):
                session.run.return_value = output
                with self.assertRaisesRegex(ValueError, "模型"):
                    matcher.match(np.zeros((10, 20, 3), dtype=np.uint8))

    def test_inference_failure_has_a_clear_error(self):
        matcher = self.make_matcher(["甲", "乙"])
        session = Mock()
        session.run.side_effect = Exception("native run error")
        matcher._session = session
        matcher._input_name = "x"
        with self.assertRaisesRegex(RuntimeError, "候选模型运行失败"):
            matcher.match(np.zeros((10, 20, 3), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
