"""原生 Maa OCR 的历史图片回放；控制器拒绝所有输入，不连接模拟器。"""

from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
import unittest

import cv2
import numpy as np
from maa.controller import CustomController
from maa.custom_action import CustomAction
from maa.resource import Resource
from maa.tasker import Tasker

ROOT = Path(__file__).resolve().parents[1]
TAPE = ROOT / "debug/daju-dali-practice-110734"
OUTPUT = ROOT / "debug/budget-shop-vision-replay"
sys.path.insert(0, str(ROOT / "agent"))

from shop_vision import ShopReader
from shop_name_matcher import CatalogueNameMatcher
from shop_state import ShopLedger, ShopSettings


def historical_image(filename):
    path = TAPE / filename
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read historical image: {path}")
    return image


class ImageReplayController(CustomController):
    """输入回调只记为失败，绝不转发给 ADB、Windows 或真实设备。"""

    def __init__(self, image):
        self.image = image
        self.inputs = []
        super().__init__()

    def connect(self):
        return True

    def request_uuid(self):
        return "shop-vision-local-image-only"

    def get_features(self):
        return 0

    def screencap(self):
        return self.image.copy()

    def reject(self, *args):
        self.inputs.append(args)
        return False

    click = swipe = touch_down = touch_move = touch_up = reject
    click_key = input_text = key_down = key_up = start_app = stop_app = reject


class ReadAction(CustomAction):
    callback = None
    result = None

    def run(self, context, argv):
        self.result = self.callback(context)
        return True


@unittest.skipUnless(TAPE.is_dir() and (ROOT / "assets/resource/model/ocr/rec.onnx").is_file(),
                     "Requires local historical images and the Maa OCR model")
class ShopVisionReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        OUTPUT.mkdir(parents=True, exist_ok=True)
        Tasker.set_log_dir(OUTPUT / "maafw")
        cls.controller = ImageReplayController(historical_image("11-12-08-299534.jpg"))
        if not cls.controller.post_connection().wait().succeeded:
            raise RuntimeError("Offline CustomController connection failed")
        cls.resource = Resource()
        if not cls.resource.post_bundle(ROOT / "assets/resource").wait().succeeded:
            raise RuntimeError("Source OCR resource failed to load")
        cls.action = ReadAction()
        if not cls.resource.register_custom_action("shop_vision_test_read", cls.action):
            raise RuntimeError("Cannot register offline OCR callback")
        cls.resource.override_pipeline({
            "ShopVisionTestRead": {
                "recognition": "DirectHit", "action": "Custom",
                "custom_action": "shop_vision_test_read", "next": [],
                "pre_delay": 0, "post_delay": 0,
            },
            "ShopReadText": {"recognition": "OCR", "threshold": 0.85},
        })
        cls.tasker = Tasker()
        if not cls.tasker.bind(cls.resource, cls.controller):
            raise RuntimeError("Cannot bind offline OCR tasker")
        cls.cache = {}
        cls.report = {}

    @classmethod
    def tearDownClass(cls):
        (OUTPUT / "vision.json").write_text(
            json.dumps(cls.report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )

    def run_callback(self, callback):
        self.action.callback = callback
        self.assertTrue(self.tasker.post_task("ShopVisionTestRead").wait().succeeded)
        self.assertEqual(self.controller.inputs, [])
        return self.action.result

    def read_case(self, filename):
        if filename not in self.cache:
            self.controller.image = historical_image(filename)

            def read(context):
                reader = ShopReader(context)
                image = reader.capture()
                before_ocr = time.monotonic()
                snapshot = reader.read(image)
                return snapshot, reader.last_reads, before_ocr, time.monotonic()

            result = self.run_callback(read)
            self.cache[filename] = result
            snapshot, reads, started, finished = result
            self.report[filename] = {
                "snapshot": asdict(snapshot), "reads": {key: asdict(value) for key, value in reads.items()},
                "ocr_seconds": round(finished - started, 3), "inputs": [],
            }
        return self.cache[filename]

    def test_complete_shop_has_paired_names_prices_and_round(self):
        snapshot, reads, _, _ = self.read_case("11-12-08-299534.jpg")
        self.assertTrue(snapshot.is_open)
        self.assertEqual((snapshot.gold, snapshot.level, snapshot.stage, snapshot.refresh_cost), (8, 3, "2-1", 2))
        self.assertEqual([card.name for card in snapshot.cards], ["贝蕾亚", "艾尼维亚", "俄洛伊", "亚索", "提莫"])
        self.assertEqual([card.price for card in snapshot.cards], [1, 1, 1, 2, 2])
        self.assertFalse(snapshot.errors)
        self.assertTrue(all(value.score >= 0.85 for value in reads.values() if value.valid))

    def test_round_detection_follows_different_header_positions(self):
        for filename, stage in (("11-12-08-299534.jpg", "2-1"),
                                ("11-16-18-262389.jpg", "2-5"),
                                ("11-26-39-051006.jpg", "4-1")):
            with self.subTest(stage=stage):
                if not (TAPE / filename).is_file():
                    self.skipTest(f"Requires historical frame {filename}")
                snapshot, reads, _, _ = self.read_case(filename)
                self.assertEqual(snapshot.stage, stage)
                self.assertTrue(reads["stage"].valid)
                self.assertGreaterEqual(reads["stage"].score, .85)
                self.assertNotIn("unreadable_stage", snapshot.errors)

    def test_early_round_outside_the_old_small_roi_is_read(self):
        path = ROOT / "install/debug/搜牌运行/20261203T055537793727Z_200000001/0001_观察.png"
        if not path.is_file():
            self.skipTest("Requires the captured 1-4 failed live frame")
        self.controller.image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)

        def read(context):
            reader = ShopReader(context)
            snapshot = reader.read(reader.capture())
            return snapshot, reader.last_reads

        snapshot, reads = self.run_callback(read)
        self.assertTrue(snapshot.is_open)
        self.assertEqual((snapshot.gold, snapshot.level, snapshot.stage), (10, 3, "1-4"))
        self.assertTrue(reads["stage"].valid)
        self.assertGreaterEqual(reads["stage"].score, .85)
        self.assertNotIn("unreadable_stage", snapshot.errors)
        self.report["early_round_moving_header"] = {
            "snapshot": asdict(snapshot), "stage": asdict(reads["stage"]), "inputs": [],
        }

    def test_free_refresh_and_two_star_price_are_read_from_screen(self):
        snapshot, _, _, _ = self.read_case("11-12-25-570897.jpg")
        self.assertEqual((snapshot.gold, snapshot.level, snapshot.stage), (6, 3, "2-1"))
        self.assertEqual((snapshot.refresh_cost, snapshot.free_refreshes), (0, 1))
        self.assertEqual((snapshot.cards[4].name, snapshot.cards[4].price), ("巴德", 6))
        self.assertIn(snapshot.cards[2].name, ("", "蔚"))  # 低于阈值时保留未知，不猜字。
        self.assertEqual(snapshot.cards[2].price, 2)
        self.assertFalse(snapshot.cards[2].empty)
        if not snapshot.cards[2].name:
            self.assertIn("unreadable_slot_2", snapshot.errors)

    def test_purchased_slot_is_visually_empty_and_other_slots_are_kept(self):
        snapshot, _, _, _ = self.read_case("11-16-18-262389.jpg")
        self.assertTrue(snapshot.is_open)
        self.assertEqual((snapshot.gold, snapshot.level, snapshot.stage), (10, 4, "2-5"))
        self.assertEqual([card.name for card in snapshot.cards], ["兰博", "", "妮蔻", "厄斐琉斯", "佐伊"])
        self.assertEqual([card.price for card in snapshot.cards], [1, None, 2, 2, 3])
        self.assertEqual([card.empty for card in snapshot.cards], [False, True, False, False, False])
        self.assertFalse(snapshot.errors)

    def test_capture_time_precedes_ocr_and_is_not_replaced_by_completion_time(self):
        snapshot, _, started, finished = self.read_case("11-12-08-299534.jpg")
        self.assertLessEqual(snapshot.captured_at, started)
        self.assertLess(snapshot.captured_at, finished)

    def test_selection_overlay_cannot_be_an_open_shop(self):
        snapshot, _, _, _ = self.read_case("11-11-13-531126.jpg")
        self.assertFalse(snapshot.is_open)
        self.assertIn("selection_overlay", snapshot.errors)
        self.assertFalse(any(card.empty for card in snapshot.cards))

    def test_unlock_banner_covering_gold_does_not_block_refresh_verification(self):
        directory = ROOT / "install/debug/搜牌运行/20261203T071301352272Z_200000001"
        paths = [directory / "0005_观察.png", directory / "0008_观察.png"]
        if not all(path.is_file() for path in paths):
            self.skipTest("Requires the captured hero-unlock banner frames")
        images = [cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR) for path in paths]

        def read(context):
            reader = ShopReader(context, name_matcher=CatalogueNameMatcher(ROOT / "assets/resource"))
            ledger = ShopLedger(ShopSettings("大橘大利", "巴德", 10, 1))
            before = reader.read(images[0])
            ledger.initialize_gold(before.gold)
            reader.read_gold = False
            decision = ledger.decide(before)
            after = reader.read(images[1])
            result = ledger.verify_and_commit(before, after, decision)
            return before, after, decision, result, ledger.available_gold, ledger.spent, reader.last_ocr_stats

        before, after, decision, result, available, spent, stats = self.run_callback(read)
        self.assertEqual(before.gold, 24)
        self.assertTrue(after.is_open)
        self.assertIsNone(after.gold)
        self.assertNotIn("unreadable_gold", after.errors)
        self.assertEqual((decision.kind, decision.price), ("refresh", 2))
        self.assertTrue(result.confirmed, result.reason)
        self.assertEqual((spent, available), (2, 22))
        self.assertEqual(after.cards[4].name, "巴德")
        self.report["unlock_banner_gold_optional"] = {
            "before": asdict(before), "after": asdict(after), "verification": asdict(result),
            "available_gold": available, "spent": spent, "ocr_stats": stats,
        }

    def test_finished_screen_does_not_turn_unknown_slots_into_empty_slots(self):
        snapshot, _, _, _ = self.read_case("11-33-09-449597.jpg")
        self.assertFalse(snapshot.is_open)
        self.assertFalse(any(card.empty for card in snapshot.cards))

    def test_glowing_mordekaiser_frame_can_recover_without_lowering_confidence(self):
        directory = ROOT / "install/debug/搜牌运行/20261203T082120346265Z_200000081"
        paths = [directory / "0024_观察.png", directory / "0022_观察.png"]
        if not all(path.is_file() for path in paths):
            self.skipTest("Requires the captured Mordekaiser glow and clear frames")
        images = [cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR) for path in paths]

        def read(context):
            reader = ShopReader(context, name_matcher=CatalogueNameMatcher(ROOT / "assets/resource"),
                                target_name="基兰")
            obscured = reader.read(images[0])
            original_match = dict(reader.last_name_matches.get(4, {}))
            reader.read_gold = False
            clear = reader.read(images[1])
            return obscured, clear, original_match

        obscured, clear, match = self.run_callback(read)
        self.assertEqual(obscured.stage, "5-6")
        self.assertIn("unreadable_slot_4", obscured.errors)
        self.assertFalse(match["accepted"])
        self.assertLess(match["raw_score"], .85)
        self.assertEqual(clear.cards[4].name, "莫德凯撒")
        self.assertFalse(clear.errors)
        self.report["mordekaiser_glow_recovery"] = {
            "obscured": asdict(obscured), "clear": asdict(clear), "match": match,
        }

    def test_name_detection_is_compared_with_previous_scaled_recognition(self):
        truth = {
            "11-12-08-299534.jpg": ["贝蕾亚", "艾尼维亚", "俄洛伊", "亚索", "提莫"],
            "11-12-25-570897.jpg": ["俄洛伊", "崔斯特", "蔚", "提莫", "巴德"],
            "11-16-18-262389.jpg": ["兰博", None, "妮蔻", "厄斐琉斯", "佐伊"],
        }
        detected_correct = scaled_correct = total = 0
        baseline = {}
        for filename, expected in truth.items():
            snapshot, _, _, _ = self.read_case(filename)
            image = historical_image(filename)

            def old_names(context):
                reader = ShopReader(context)
                return [reader.read_text(image, reader.layout.scale_rect(box, image), scale=2)
                        for box in reader.layout.name_boxes]

            reads = self.run_callback(old_names)
            baseline[filename] = [asdict(value) for value in reads]
            for card, old, name in zip(snapshot.cards, reads, expected):
                if name is not None:
                    total += 1
                    detected_correct += card.name == name
                    scaled_correct += old.valid and old.text == name
        self.report["hero_name_comparison"] = {
            "nonempty_hero_slots": total, "detected_correct": detected_correct,
            "previous_scaled_correct": scaled_correct, "threshold": 0.85, "previous_reads": baseline,
        }
        self.assertGreaterEqual(detected_correct, scaled_correct)
        self.assertEqual(total, 14)
        self.assertGreaterEqual(detected_correct, 13)

    def test_catalogue_fallback_recovers_wei_and_keeps_actual_bard_price(self):
        self.controller.image = historical_image("11-12-25-570897.jpg")
        matcher = CatalogueNameMatcher(ROOT / "assets/resource")
        def read(context):
            reader = ShopReader(context, name_matcher=matcher)
            snapshot = reader.read(reader.capture())
            return snapshot, reader.last_name_matches
        snapshot, matches = self.run_callback(read)
        self.assertEqual((snapshot.cards[2].name, snapshot.cards[2].price), ("蔚", 2))
        self.assertEqual((snapshot.cards[4].name, snapshot.cards[4].price), ("巴德", 6))
        self.assertNotIn("unreadable_slot_2", snapshot.errors)
        self.assertTrue(matches[2]["accepted"])
        self.assertLess(matches[2]["raw_score"], .85)
        self.assertGreater(matches[2]["margin"], .2)
        self.assertLess(snapshot.cards[2].confidence, .85)
        self.report["wei_catalogue_fallback"] = {"snapshot":asdict(snapshot),"matches":matches}

    def test_normal_names_do_not_load_the_candidate_model(self):
        self.controller.image = historical_image("11-12-08-299534.jpg")
        matcher = CatalogueNameMatcher(ROOT / "assets/resource")
        def read(context):
            reader = ShopReader(context, name_matcher=matcher)
            snapshot = reader.read(reader.capture())
            return snapshot, reader.last_name_matches
        snapshot, matches = self.run_callback(read)
        self.assertFalse(snapshot.errors)
        self.assertFalse(matches)
        self.assertIsNone(matcher._session)

    def test_catalogue_fallback_recovers_recent_jhin(self):
        path = ROOT / "install/debug/搜牌运行/20261203T055608387778Z_200000020/0001_观察.png"
        if not path.is_file():
            self.skipTest("Requires the captured failed live frame")
        self.controller.image = cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
        matcher = CatalogueNameMatcher(ROOT / "assets/resource")
        def read(context):
            reader = ShopReader(context, name_matcher=matcher)
            snapshot = reader.read(reader.capture())
            return snapshot, reader.last_name_matches
        snapshot, matches = self.run_callback(read)
        self.assertEqual([card.name for card in snapshot.cards], ["烬","烬","娑娜","兰博","艾希"])
        self.assertFalse(snapshot.errors)
        self.assertEqual(set(matches), {1})
        self.assertTrue(matches[1]["accepted"])
        self.assertAlmostEqual(matches[1]["raw_score"], .741276, places=4)
        self.report["recent_jhin_catalogue_fallback"] = {"snapshot":asdict(snapshot),"matches":matches}

    def test_selective_prices_keep_actual_bard_price_and_confirm_empty_slots(self):
        cases = [
            ("11-12-08-299534.jpg", [], None),
            ("11-12-25-570897.jpg", [4], 6),
            ("11-16-18-262389.jpg", [1], None),
        ]
        report = {}
        for filename, price_slots, target_price in cases:
            with self.subTest(frame=filename):
                image = historical_image(filename)
                def read(context):
                    reader = ShopReader(context, target_name="巴德",
                                        name_matcher=CatalogueNameMatcher(ROOT / "assets/resource"))
                    snapshot = reader.read(image)
                    ledger = ShopLedger(ShopSettings("大橘大利", "巴德", 6, 1))
                    return snapshot, reader.last_price_slots, ledger.decide(snapshot)
                snapshot, actual_slots, decision = self.run_callback(read)
                self.assertTrue(snapshot.is_open)
                self.assertFalse(snapshot.errors)
                self.assertEqual(actual_slots, price_slots)
                if target_price is None:
                    self.assertEqual(decision.kind, "refresh")
                else:
                    self.assertEqual((decision.kind, decision.slot, decision.price), ("buy", 4, target_price))
                    self.assertEqual(snapshot.cards[2].name, "蔚")
                if filename == "11-16-18-262389.jpg":
                    self.assertTrue(snapshot.cards[1].empty)
                    self.assertTrue(snapshot.cards[1].price_checked)
                self.assertTrue(all(card.price is None for card in snapshot.cards if not card.price_checked))
                report[filename] = {"snapshot": asdict(snapshot), "price_slots": actual_slots,
                                    "decision": asdict(decision)}
        self.report["selective_price_replay"] = report

    def test_selective_single_character_non_target_keeps_one_ocr_request(self):
        image = historical_image("11-12-25-570897.jpg")
        def read(context):
            reader = ShopReader(context, target_name="克格莫",
                                name_matcher=CatalogueNameMatcher(ROOT / "assets/resource"))
            snapshot = reader.read(image)
            return snapshot, reader.last_price_slots, reader.last_ocr_stats, reader.last_name_matches
        snapshot, price_slots, stats, matches = self.run_callback(read)
        self.assertFalse(snapshot.errors)
        self.assertEqual(snapshot.cards[2].name, "蔚")
        self.assertTrue(matches[2]["accepted"])
        self.assertFalse(snapshot.cards[2].price_checked)
        self.assertIsNone(snapshot.cards[2].price)
        self.assertEqual(price_slots, [])
        self.assertEqual(stats["rpc_calls"], 1)
        self.report["selective_single_character_one_request"] = {
            "snapshot": asdict(snapshot), "ocr_stats": stats, "name_matches": matches,
        }


if __name__ == "__main__":
    unittest.main()
