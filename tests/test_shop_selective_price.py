"""搜指定弈子时只读必要价格；未知卡槽仍保留补读与停止条件。"""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
from shop_state import ShopLedger, ShopSettings
from shop_vision import DEFAULT_ROIS, ShopLayout, ShopReader
from test_name_fallback import FakeOCRContext


class SelectivePriceTests(unittest.TestCase):
    def setUp(self):
        self.context = FakeOCRContext()
        self.layout = ShopLayout()
        self.image = np.full((720, 1266, 3), 100, dtype=np.uint8)

    def read(self, reader, image=None):
        with patch("shop_vision.selection_overlay", return_value=False):
            return reader.read(self.image if image is None else image)

    def ledger(self, target="巴德", budget=20):
        return ShopLedger(ShopSettings("大橘大利", target, budget, 1))

    def price_calls(self):
        return [tuple(spec["roi"]) for spec in self.context.calls
                if tuple(spec["roi"]) in self.layout.price_boxes]

    def test_known_page_without_target_does_not_read_any_card_price(self):
        reader = ShopReader(self.context, target_name="巴德")
        snapshot = self.read(reader)
        self.assertEqual(len(self.context.requests), 1)
        self.assertEqual(len(self.context.requests[0]["all_of"]), 12)
        self.assertEqual(self.price_calls(), [])
        self.assertEqual(reader.last_price_slots, [])
        self.assertTrue(all(card.name_known and not card.price_checked and card.price is None
                            for card in snapshot.cards))
        self.assertFalse(snapshot.errors)
        self.assertEqual(self.ledger().decide(snapshot).kind, "refresh")

    def test_only_target_actual_price_is_read_in_the_second_batch(self):
        self.context.values[self.layout.price_boxes[0]] = ("6", .99)
        reader = ShopReader(self.context, target_name="烬")
        snapshot = self.read(reader)
        self.assertEqual(self.price_calls(), [self.layout.price_boxes[0]])
        self.assertEqual(len(self.context.requests), 2)
        self.assertEqual(len(self.context.requests[1]["all_of"]), 1)
        self.assertTrue(snapshot.cards[0].available)
        self.assertEqual(snapshot.cards[0].price, 6)
        decision = self.ledger("烬", 6).decide(snapshot)
        self.assertEqual((decision.kind, decision.slot, decision.price), ("buy", 0, 6))

    def test_multiple_targets_read_all_their_prices_and_choose_the_cheapest(self):
        self.context.values[self.layout.name_boxes[2]] = ("烬", .99)
        self.context.values[self.layout.price_boxes[0]] = ("6", .99)
        self.context.values[self.layout.price_boxes[2]] = ("2", .99)
        reader = ShopReader(self.context, target_name="烬")
        snapshot = self.read(reader)
        self.assertEqual(reader.last_price_slots, [0, 2])
        self.assertEqual(len(self.context.requests[1]["all_of"]), 2)
        decision = self.ledger("烬", 6).decide(snapshot)
        self.assertEqual((decision.kind, decision.slot, decision.price), ("buy", 2, 2))

    def test_target_price_failure_stops_without_refreshing_the_target_away(self):
        self.context.values[self.layout.price_boxes[0]] = ("", 0.)
        snapshot = self.read(ShopReader(self.context, target_name="烬"))
        self.assertTrue(snapshot.cards[0].price_checked)
        self.assertIsNone(snapshot.cards[0].price)
        self.assertIn("unreadable_slot_0", snapshot.errors)
        self.assertEqual(self.ledger("烬").decide(snapshot).kind, "blocked")

    def test_unreadable_non_target_prices_do_not_block_an_identified_page(self):
        self.context.values.update({roi: ("", 0.) for roi in self.layout.price_boxes})
        snapshot = self.read(ShopReader(self.context, target_name="巴德"))
        self.assertFalse(snapshot.errors)
        self.assertEqual(self.price_calls(), [])
        self.assertEqual(self.ledger().decide(snapshot).kind, "refresh")

    def test_unknown_nonempty_name_blocks_refresh_without_reading_its_price(self):
        self.context.values[self.layout.name_boxes[0]] = ("", 0.)
        snapshot = self.read(ShopReader(self.context, target_name="巴德"))
        self.assertEqual(self.price_calls(), [])
        self.assertFalse(snapshot.cards[0].price_checked)
        self.assertFalse(snapshot.cards[0].empty)
        self.assertIn("unreadable_slot_0", snapshot.errors)
        self.assertEqual(self.ledger().decide(snapshot).kind, "blocked")

    def test_visually_empty_slot_is_checked_for_a_price_before_accepting_empty(self):
        self.context.values[self.layout.name_boxes[0]] = ("", 0.)
        self.context.values[self.layout.price_boxes[0]] = ("", 0.)
        x, y, width, height = self.layout.card_boxes[0]
        self.image[y:y + height, x:x + width] = 0
        snapshot = self.read(ShopReader(self.context, target_name="巴德"))
        self.assertEqual(self.price_calls(), [self.layout.price_boxes[0]])
        self.assertTrue(snapshot.cards[0].empty)
        self.assertTrue(snapshot.cards[0].price_checked)
        self.assertFalse(snapshot.errors)
        self.assertEqual(self.ledger().decide(snapshot).kind, "refresh")

    def test_dark_card_with_a_price_cannot_be_mistaken_for_an_empty_slot(self):
        self.context.values[self.layout.name_boxes[0]] = ("", 0.)
        x, y, width, height = self.layout.card_boxes[0]
        self.image[y:y + height, x:x + width] = 0
        snapshot = self.read(ShopReader(self.context, target_name="巴德"))
        self.assertFalse(snapshot.cards[0].empty)
        self.assertEqual(snapshot.cards[0].price, 2)
        self.assertEqual(self.ledger().decide(snapshot).kind, "blocked")

    def test_low_score_name_can_recover_a_target_without_skipping_its_actual_price(self):
        self.context.values[self.layout.name_boxes[1]] = ("蔚", .4)
        matcher = SimpleNamespace(
            names=frozenset(["烬", "蔚", "娑娜", "亚索", "提莫"]),
            match=Mock(return_value={"accepted": True, "name": "蔚", "first": {"name": "蔚", "score": .415},
                                     "second": {"name": "慎", "score": .001}, "margin": .414}),
        )
        reader = ShopReader(self.context, target_name="蔚", name_matcher=matcher)
        snapshot = self.read(reader)
        matcher.match.assert_called_once()
        self.assertEqual((snapshot.cards[1].name, snapshot.cards[1].price), ("蔚", 2))
        self.assertEqual(reader.last_price_slots, [1])
        self.assertEqual(self.ledger("蔚").decide(snapshot).kind, "buy")

    def test_recovered_non_target_single_character_does_not_add_a_price_request(self):
        self.context.values[self.layout.name_boxes[1]] = ("蔚", .4)
        self.context.values[self.layout.price_boxes[1]] = ("", 0.)
        matcher = SimpleNamespace(
            names=frozenset(["烬", "蔚", "娑娜", "亚索", "提莫"]),
            match=Mock(return_value={"accepted": True, "name": "蔚", "first": {"name": "蔚", "score": .415},
                                     "second": {"name": "慎", "score": .001}, "margin": .414}),
        )
        reader = ShopReader(self.context, target_name="巴德", name_matcher=matcher)
        snapshot = self.read(reader)
        matcher.match.assert_called_once()
        self.assertEqual(snapshot.cards[1].name, "蔚")
        self.assertFalse(snapshot.cards[1].price_checked)
        self.assertEqual(reader.last_price_slots, [])
        self.assertEqual(len(self.context.requests), 1)
        self.assertEqual(self.ledger().decide(snapshot).kind, "refresh")

    def test_rejected_non_target_candidate_is_not_refreshed_or_retried_with_a_price(self):
        self.context.values[self.layout.name_boxes[1]] = ("蔚", .4)
        matcher = SimpleNamespace(names=frozenset(["烬", "蔚", "娑娜", "亚索", "提莫"]),
                                  match=Mock(return_value={"accepted": False, "name": ""}))
        reader = ShopReader(self.context, target_name="巴德", name_matcher=matcher)
        snapshot = self.read(reader)
        matcher.match.assert_called_once()
        self.assertFalse(snapshot.cards[1].name_known)
        self.assertEqual(reader.last_price_slots, [])
        self.assertEqual(len(self.context.requests), 1)
        self.assertIn("unreadable_slot_1", snapshot.errors)
        self.assertEqual(self.ledger().decide(snapshot).kind, "blocked")

    def test_nonshop_or_missing_title_box_does_not_infer_a_candidate(self):
        for nonshop in (False, True):
            with self.subTest(nonshop=nonshop):
                self.context = FakeOCRContext()
                self.context.values[self.layout.name_boxes[1]] = ("蔚", .4)
                if nonshop:
                    self.context.values[DEFAULT_ROIS['refresh_label']] = ("遮罩", .99)
                else:
                    self.context.boxes[self.layout.name_boxes[1]] = None
                matcher = SimpleNamespace(names=frozenset(["烬", "蔚", "娑娜", "亚索", "提莫"]),
                                          match=Mock())
                snapshot = self.read(ShopReader(self.context, target_name="巴德", name_matcher=matcher))
                matcher.match.assert_not_called()
                self.assertIn("unreadable_slot_1", snapshot.errors)

    def test_cached_price_of_a_previous_target_is_not_reused_for_a_non_target(self):
        reader = ShopReader(self.context, target_name="烬")
        self.read(reader)
        self.context.values[self.layout.name_boxes[0]] = ("亚索", .99)
        self.context.values[self.layout.name_boxes[1]] = ("烬", .99)
        changed = self.image.copy()
        for index in (0, 1):
            x, y, _, _ = self.layout.name_boxes[index]
            changed[y, x] = 1
        snapshot = self.read(reader, changed)
        self.assertEqual(reader.last_price_slots, [1])
        self.assertIsNone(snapshot.cards[0].price)
        self.assertFalse(snapshot.cards[0].price_checked)
        self.assertTrue(snapshot.cards[1].available)

    def test_malformed_second_batch_falls_back_without_losing_the_name_results(self):
        class BrokenPriceBatch(FakeOCRContext):
            def run_recognition(self, entry, image, pipeline_override):
                result = super().run_recognition(entry, image, pipeline_override)
                if len(self.requests) == 2:
                    result.raw_detail = []
                return result
        self.context = BrokenPriceBatch()
        reader = ShopReader(self.context, target_name="烬")
        snapshot = self.read(reader)
        self.assertEqual([card.name for card in snapshot.cards], ["烬", "蔚", "娑娜", "亚索", "提莫"])
        self.assertEqual(snapshot.cards[0].price, 2)
        self.assertEqual(len(self.context.requests), 3)
        self.assertEqual(self.ledger("烬").decide(snapshot).kind, "buy")


if __name__ == "__main__":
    unittest.main()
