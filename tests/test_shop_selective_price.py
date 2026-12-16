"""只跳过已确认非目标的售价；保留候选、空槽及确认记账的证据。"""

from dataclasses import replace
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from test_name_fallback import FakeOCRContext
from shop_state import ShopLedger, ShopSettings
from shop_vision import ShopLayout, ShopReader
from test_shop_state import snapshot, bought
import test_budget_shop_flow as budget_flow


class SelectivePriceTests(unittest.TestCase):
    def setUp(self):
        self.context = FakeOCRContext()
        self.layout = ShopLayout()
        self.image = np.full((720, 1266, 3), 100, dtype=np.uint8)
        self.matcher = SimpleNamespace(
            names=frozenset(["巴德", "烬", "蔚", "娑娜", "亚索", "提莫"]),
            match=Mock(return_value={"accepted": False, "name": ""}),
        )

    def read(self, target="巴德", *, reader=None):
        reader = reader or ShopReader(self.context, name_matcher=self.matcher, target_name=target)
        with patch("shop_vision.selection_overlay", return_value=False):
            result = reader.read(self.image)
        return reader, result

    def price_calls(self):
        return [tuple(spec["roi"]) for spec in self.context.calls
                if tuple(spec["roi"]) in self.layout.price_boxes]

    def test_known_non_targets_skip_prices_and_allow_refresh(self):
        reader, result = self.read()
        self.assertEqual(self.price_calls(), [])
        self.assertEqual(len(self.context.requests), 1)
        self.assertEqual(len(self.context.requests[0]["all_of"]), 12)
        self.assertEqual(reader.last_price_slots, [])
        self.assertTrue(all(not card.price_checked and card.price is None and not card.empty
                            for card in result.cards))
        self.assertFalse(result.errors)
        ledger = ShopLedger(ShopSettings("大橘大利", "巴德", 20, 1))
        self.assertEqual(ledger.decide(result).kind, "refresh")

    def test_multiple_targets_read_actual_prices_and_buy_the_cheapest(self):
        self.context.values[self.layout.name_boxes[2]] = ("烬", .99)
        self.context.values[self.layout.price_boxes[0]] = ("6", .99)
        _, result = self.read("烬")
        self.assertEqual(self.price_calls(), [self.layout.price_boxes[0], self.layout.price_boxes[2]])
        self.assertEqual(len(self.context.requests), 2)
        ledger = ShopLedger(ShopSettings("大橘大利", "烬", 6, 1))
        choice = ledger.decide(result)
        self.assertEqual((choice.kind, choice.slot, choice.price), ("buy", 2, 2))

    def test_unreadable_target_price_blocks_purchase_and_refresh(self):
        self.context.values[self.layout.price_boxes[0]] = ("2", .4)
        _, result = self.read("烬")
        self.assertIn("unreadable_slot_0", result.errors)
        self.assertTrue(result.cards[0].price_checked)
        ledger = ShopLedger(ShopSettings("大橘大利", "烬", 20, 1))
        self.assertEqual(ledger.decide(result).kind, "blocked")

    def test_uncertain_non_target_still_reads_price_before_candidate(self):
        self.context.values[self.layout.name_boxes[1]] = ("B", .4)
        self.matcher.match.return_value = {
            "accepted": True, "name": "蔚", "first": {"name": "蔚", "score": .7},
        }
        _, result = self.read()
        self.assertEqual(self.price_calls(), [self.layout.price_boxes[1]])
        self.matcher.match.assert_called_once()
        self.assertEqual(result.cards[1].name, "蔚")
        self.assertTrue(result.cards[1].price_checked)

    def test_uncertain_name_with_bad_price_does_not_run_candidate_or_refresh(self):
        self.context.values[self.layout.name_boxes[1]] = ("B", .4)
        self.context.values[self.layout.price_boxes[1]] = ("2", .4)
        _, result = self.read()
        self.matcher.match.assert_not_called()
        self.assertIn("unreadable_slot_1", result.errors)
        ledger = ShopLedger(ShopSettings("大橘大利", "巴德", 20, 1))
        self.assertEqual(ledger.decide(result).kind, "blocked")

    def test_uncertain_target_uses_its_checked_actual_price(self):
        self.context.values[self.layout.name_boxes[1]] = ("B", .4)
        self.context.values[self.layout.price_boxes[1]] = ("6", .99)
        self.matcher.match.return_value = {
            "accepted": True, "name": "蔚", "first": {"name": "蔚", "score": .7},
        }
        _, result = self.read("蔚")
        self.assertEqual(self.price_calls(), [self.layout.price_boxes[1]])
        self.matcher.match.assert_called_once()
        ledger = ShopLedger(ShopSettings("大橘大利", "蔚", 6, 1))
        choice = ledger.decide(result)
        self.assertEqual((choice.kind, choice.slot, choice.price), ("buy", 1, 6))

    def test_rejected_unknown_name_is_not_refreshed_away(self):
        self.context.values[self.layout.name_boxes[1]] = ("未知名字", .99)
        _, result = self.read()
        self.matcher.match.assert_called_once()
        self.assertEqual(self.price_calls(), [self.layout.price_boxes[1]])
        self.assertIn("unreadable_slot_1", result.errors)
        ledger = ShopLedger(ShopSettings("大橘大利", "巴德", 20, 1))
        self.assertEqual(ledger.decide(result).kind, "blocked")

    def test_dark_empty_slot_requires_successful_name_and_price_reads(self):
        self.context.values[self.layout.name_boxes[0]] = ("", 0.)
        self.context.values[self.layout.price_boxes[0]] = ("", 0.)
        x, y, width, height = self.layout.card_boxes[0]
        self.image[y:y + height, x:x + width] = 0
        _, result = self.read()
        self.assertEqual(self.price_calls(), [self.layout.price_boxes[0]])
        self.assertTrue(result.cards[0].empty)
        self.assertTrue(result.cards[0].price_checked)
        self.assertFalse(result.errors)
        self.matcher.match.assert_not_called()

    def test_missing_name_response_is_not_successful_empty_slot(self):
        original = self.context.one
        def missing_name(spec):
            return None if tuple(spec["roi"]) == self.layout.name_boxes[0] else original(spec)
        self.context.one = missing_name
        self.context.values[self.layout.price_boxes[0]] = ("", 0.)
        x, y, width, height = self.layout.card_boxes[0]
        self.image[y:y + height, x:x + width] = 0
        _, result = self.read()
        self.assertFalse(result.cards[0].empty)
        self.assertIn("unreadable_slot_0", result.errors)

    def test_dark_slot_with_a_conflicting_known_name_does_not_skip_price(self):
        self.context.values[self.layout.price_boxes[0]] = ("", 0.)
        x, y, width, height = self.layout.card_boxes[0]
        self.image[y:y + height, x:x + width] = 0
        _, result = self.read()
        self.assertEqual(self.price_calls(), [self.layout.price_boxes[0]])
        self.assertTrue(result.cards[0].price_checked)
        self.assertFalse(result.cards[0].empty)
        self.assertIn("unreadable_slot_0", result.errors)

    def test_readonly_default_and_missing_catalogue_read_all_prices(self):
        for options in ({"name_matcher": self.matcher}, {"target_name": "巴德"}):
            with self.subTest(options=options):
                self.context = FakeOCRContext()
                _, result = self.read(reader=ShopReader(self.context, **options))
                self.assertEqual(self.price_calls(), list(self.layout.price_boxes))
                self.assertTrue(all(card.price_checked for card in result.cards))

    def test_bad_second_batch_falls_back_without_losing_first_batch(self):
        original = self.context.run_recognition
        def broken_prices(entry, image, pipeline_override):
            result = original(entry, image, pipeline_override)
            if len(self.context.requests) == 2:
                result.raw_detail = []
            return result
        self.context.run_recognition = broken_prices
        _, result = self.read("烬")
        self.assertEqual(len(self.context.requests), 3)
        self.assertEqual([card.name for card in result.cards], ["烬", "蔚", "娑娜", "亚索", "提莫"])
        self.assertEqual(result.cards[0].price, 2)
        self.assertFalse(result.errors)


class SelectivePriceLedgerTests(unittest.TestCase):
    def selective(self, current):
        return replace(current, cards=tuple(
            card if card.empty or card.name == "巴德" else replace(card, price=None, price_checked=False)
            for card in current.cards))

    def test_target_without_checked_price_never_authorizes_purchase(self):
        before = snapshot()
        before = replace(before, cards=(replace(before.cards[0], price=None, price_checked=False), *before.cards[1:]))
        ledger = ShopLedger(ShopSettings("大橘大利", "巴德", 20, 1))
        self.assertEqual(ledger.decide(before).kind, "blocked")

    def test_unchecked_price_cannot_claim_a_number_or_confirm_empty(self):
        for changes in ({"price_checked": False}, {"price_checked": False, "price": None, "empty": True, "name": ""}):
            with self.subTest(changes=changes):
                before = snapshot(target=False)
                before = replace(before, cards=(replace(before.cards[0], **changes), *before.cards[1:]))
                ledger = ShopLedger(ShopSettings("大橘大利", "巴德", 20, 1))
                self.assertEqual(ledger.decide(before).kind, "blocked")

    def test_same_names_with_changed_checked_set_do_not_confirm_refresh(self):
        for fee in (0, 2):
            with self.subTest(fee=fee):
                before = snapshot(target=False, fee=fee)
                after = self.selective(replace(before, gold=None, captured_at=2))
                self.assertTrue(before.same_shop(after))
                ledger = ShopLedger(ShopSettings("大橘大利", "巴德", 20, 1))
                decision = ledger.decide(before)
                self.assertFalse(ledger.verify_and_commit(before, after, decision).confirmed)
                if fee == 0:
                    self.assertTrue(ledger.verify_and_commit(before, replace(after, free_refreshes=0), decision).confirmed)

    def test_price_coverage_change_does_not_block_real_purchase(self):
        before = snapshot()
        after = self.selective(bought(before))
        ledger = ShopLedger(ShopSettings("大橘大利", "巴德", 20, 1))
        self.assertTrue(ledger.verify_and_commit(before, after, ledger.decide(before)).confirmed)
        self.assertEqual((ledger.spent, ledger.bought), (2, 1))

    def test_both_checked_price_change_still_blocks_purchase(self):
        before = snapshot()
        after = bought(before)
        after = replace(after, cards=(after.cards[0], replace(after.cards[1], price=7), *after.cards[2:]))
        ledger = ShopLedger(ShopSettings("大橘大利", "巴德", 20, 1))
        self.assertFalse(ledger.verify_and_commit(before, after, ledger.decide(before)).confirmed)

    def test_refresh_to_target_and_reserved_budget_keep_actual_costs(self):
        before = self.selective(snapshot(target=False, gold=4))
        after = self.selective(snapshot(gold=None, captured=2))
        ledger = ShopLedger(ShopSettings("大橘大利", "巴德", 4, 1))
        choice = ledger.decide(before)
        self.assertTrue(ledger.reserve_unconfirmed(before, choice))
        buy_choice = ledger.decide(after)
        self.assertEqual((buy_choice.kind, buy_choice.price), ("buy", 2))
        self.assertTrue(ledger.verify_and_commit(after, self.selective(bought(after)), buy_choice).confirmed)
        self.assertEqual((ledger.spent, ledger.reserved_spent, ledger.remaining_budget), (2, 2, 0))


class SelectivePriceReader(budget_flow.SimulatedReader):
    def read(self, image=None):
        current = super().read(image)
        if self.target_name is None:
            return current
        return replace(current, cards=tuple(
            card if card.empty or card.name == self.target_name
            else replace(card, price=None, price_checked=False)
            for card in current.cards))


class SelectivePriceFlowTests(unittest.TestCase):
    run_flow = budget_flow.BudgetShopFlowTests.run_flow

    def test_refresh_then_buy_target_with_partial_prices(self):
        target_page = [("巴德", 3), *budget_flow.OTHER_PAGE[1:]]
        controller = budget_flow.SimulatedShop(budget_flow.OTHER_PAGE, gold=5, pages=[target_page])
        success, events, _ = self.run_flow(controller, budget=5, reader_class=SelectivePriceReader)
        self.assertTrue(success)
        self.assertEqual((len(controller.inputs), events[-1]["spent"], events[-1]["bought"]), (2, 5, 1))

    def test_preflight_and_verify_allow_same_card_price_coverage_to_change(self):
        class ChangingCoverage(SelectivePriceReader):
            def read(self, image=None):
                if budget_flow.ACTIVE.capture_count in (2, 3):
                    return budget_flow.SimulatedReader.read(self, image)
                return super().read(image)
        controller = budget_flow.SimulatedShop([("巴德", 2), *budget_flow.OTHER_PAGE[1:]])
        success, events, _ = self.run_flow(controller, budget=2, reader_class=ChangingCoverage)
        self.assertTrue(success)
        self.assertEqual((len(controller.inputs), events[-1]["spent"]), (1, 2))


if __name__ == "__main__":
    unittest.main()
