"""预算与操作核验不依赖 Maa，不连接游戏。"""

from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
from shop_state import ShopDecision, ShopLedger, ShopOffer, ShopSettings, ShopSnapshot


def snapshot(*, target=True, price=2, gold=10, fee=2, stage="2-3", level=4, captured=1.0):
    cards = tuple(ShopOffer(slot, "巴德" if slot == 0 and target else "兰博", price if slot == 0 and target else 1,
                            (slot * 100, 600, 90, 100)) for slot in range(5))
    return ShopSnapshot(gold, level, stage, fee, 1 if fee == 0 else 0, cards, True, captured_at=captured)


def bought(before):
    return replace(before, gold=None, captured_at=before.captured_at + 1,
                   cards=(replace(before.cards[0], name="", price=None, empty=True), *before.cards[1:]))


class ShopLedgerTests(unittest.TestCase):
    def ledger(self, budget=10, quantity=2):
        return ShopLedger(ShopSettings("大橘大利", "巴德", budget, quantity))

    def test_buy_current_target_and_read_actual_six_gold_price(self):
        ledger = self.ledger()
        before = snapshot(price=6)
        decision = ledger.decide(before)
        self.assertEqual((decision.kind, decision.slot, decision.price), ("buy", 0, 6))
        self.assertTrue(ledger.verify_and_commit(before, bought(before), decision).confirmed)
        self.assertEqual((ledger.spent, ledger.bought), (6, 1))

    def test_unaffordable_target_is_not_refreshed_away(self):
        self.assertEqual(self.ledger(budget=1).decide(snapshot()).kind, "stop")

    def test_budget_and_starting_gold_both_cap_actions(self):
        for budget, gold in ((1, 10), (10, 1)):
            with self.subTest(budget=budget, gold=gold):
                self.assertEqual(self.ledger(budget).decide(snapshot(target=False, gold=gold)).kind, "stop")

    def test_refresh_and_purchase_share_budget_and_income_does_not_expand_it(self):
        ledger = self.ledger(budget=5)
        before = snapshot(target=False, gold=5)
        decision = ledger.decide(before)
        after = snapshot(gold=None, captured=2)
        self.assertTrue(ledger.verify_and_commit(before, after, decision).confirmed)
        decision = ledger.decide(after)
        self.assertTrue(ledger.verify_and_commit(after, bought(after), decision).confirmed)
        self.assertEqual((ledger.spent, ledger.bought, ledger.available_gold), (4, 1, 1))
        self.assertEqual(ledger.decide(snapshot(target=False, gold=99, captured=4)).kind, "stop")

    def test_free_refresh_and_zero_price_purchase_can_use_zero_budget(self):
        ledger = self.ledger(budget=0)
        before = snapshot(target=False, gold=0, fee=0)
        decision = ledger.decide(before)
        self.assertEqual(decision.price, 0)
        after = snapshot(price=0, gold=None, fee=0, captured=2)
        self.assertTrue(ledger.verify_and_commit(before, after, decision).confirmed)
        self.assertTrue(ledger.verify_and_commit(after, bought(after), ledger.decide(after)).confirmed)
        self.assertEqual((ledger.spent, ledger.bought), (0, 1))

    def test_starting_gold_is_required_and_initialized_once(self):
        ledger = self.ledger()
        self.assertEqual(ledger.decide(snapshot(gold=None)).kind, "blocked")
        self.assertEqual(ledger.decide(snapshot(gold=3)).kind, "buy")
        self.assertEqual(ledger.initial_gold, 3)
        ledger.decide(snapshot(gold=99))
        self.assertEqual(ledger.initial_gold, 3)

    def test_missing_names_prices_or_critical_fields_block_actions(self):
        for field, value in (("is_open", False), ("stage", None), ("level", None), ("errors", ("selection_overlay",))):
            with self.subTest(field=field):
                self.assertEqual(self.ledger().decide(replace(snapshot(), **{field: value})).kind, "blocked")
        for changes in ({"name": ""}, {"price": None}):
            before = snapshot(target=False)
            before = replace(before, cards=(replace(before.cards[0], **changes), *before.cards[1:]))
            self.assertEqual(self.ledger().decide(before).kind, "blocked")

    def test_unconfirmed_purchase_never_counts_and_is_retryable(self):
        ledger = self.ledger()
        before = snapshot()
        decision = ledger.decide(before)
        result = ledger.verify_and_commit(before, replace(before, gold=None, captured_at=2), decision)
        self.assertFalse(result.confirmed)
        self.assertTrue(result.retryable)
        self.assertEqual((ledger.spent, ledger.bought), (0, 0))
        self.assertTrue(ledger.verify_and_commit(before, bought(before), decision).confirmed)

    def test_old_or_cross_round_images_never_confirm_a_purchase(self):
        for changes in ({"captured_at": 1}, {"stage": "2-5"}, {"level": 5}):
            ledger = self.ledger()
            before = snapshot()
            self.assertFalse(ledger.verify_and_commit(before, replace(bought(before), **changes), ledger.decide(before)).confirmed)
            self.assertEqual((ledger.spent, ledger.bought), (0, 0))

    def test_other_slot_changing_makes_purchase_ambiguous(self):
        ledger = self.ledger()
        before = snapshot()
        after = bought(before)
        after = replace(after, cards=(after.cards[0], replace(after.cards[1], name="蔚"), *after.cards[2:]))
        self.assertFalse(ledger.verify_and_commit(before, after, ledger.decide(before)).confirmed)

    def test_same_evidence_cannot_be_charged_twice(self):
        ledger = self.ledger()
        before = snapshot()
        decision = ledger.decide(before)
        self.assertTrue(ledger.verify_and_commit(before, bought(before), decision).confirmed)
        self.assertFalse(ledger.verify_and_commit(before, bought(before), decision).confirmed)
        self.assertEqual(ledger.spent, 2)

    def test_forged_price_slot_and_refresh_cannot_bypass_decision(self):
        for decision in (ShopDecision("buy", "forged", 0, 0), ShopDecision("buy", "forged", 1, 1), ShopDecision("refresh", "forged", price=2)):
            ledger = self.ledger()
            before = snapshot()
            self.assertFalse(ledger.verify_and_commit(before, bought(before), decision).confirmed)

    def test_quantity_stops_after_successful_additional_purchases(self):
        ledger = self.ledger(quantity=1)
        before = snapshot()
        self.assertTrue(ledger.verify_and_commit(before, bought(before), ledger.decide(before)).confirmed)
        self.assertEqual(ledger.decide(snapshot(captured=4)).kind, "stop")

    def test_unchanged_refresh_requires_real_free_counter_evidence(self):
        for fee in (0, 2):
            ledger = self.ledger()
            before = snapshot(target=False, fee=fee)
            decision = ledger.decide(before)
            after = replace(before, gold=None, captured_at=2)
            self.assertFalse(ledger.verify_and_commit(before, after, decision).confirmed)
            if fee == 0:
                self.assertTrue(ledger.verify_and_commit(before, replace(after, free_refreshes=0), decision).confirmed)

    def test_malformed_settings_and_observations_do_not_authorize_payment(self):
        for params in ({"budget": True}, {"quantity": 0}, {"mode": "未知"}, {"target_name": ""}):
            with self.assertRaises(ValueError):
                ShopSettings.from_mapping({"target_name": "巴德", **params})
        for after in (replace(snapshot(), cards=(snapshot().cards[0],) * 5), replace(snapshot(), gold=True), replace(snapshot(), captured_at=float("nan"))):
            self.assertEqual(self.ledger().decide(after).kind, "blocked")


if __name__ == "__main__":
    unittest.main()
