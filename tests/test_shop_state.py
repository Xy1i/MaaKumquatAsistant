"""预算与购买计数的关键边界，不连接模拟器。"""

from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))

from shop_state import ShopDecision, ShopLedger, ShopOffer, ShopSettings, ShopSnapshot


def snapshot(*, gold=20, target="巴德", price=2, fee=2, stage="2-1"):
    cards = tuple(ShopOffer(index, target if index == 0 else f"其他英雄{index}", price if index == 0 else 1, (index * 140, 600, 130, 100)) for index in range(5))
    return ShopSnapshot(gold, 4, stage, fee, 0, cards, True)


def bought(source, slot=0, *, gold=None):
    cards = tuple(replace(card, name="", price=None, empty=True) if card.slot == slot else card for card in source.cards)
    price = next(card.price for card in source.cards if card.slot == slot)
    return replace(source, gold=source.gold - price if gold is None else gold, cards=cards)


class ShopLedgerTests(unittest.TestCase):
    def ledger(self, budget=20, quantity=1):
        return ShopLedger(ShopSettings("大橘大利", "巴德", budget, quantity))

    def test_buys_visible_target_before_refresh(self):
        decision = self.ledger().decide(snapshot())
        self.assertEqual((decision.kind, decision.slot, decision.price), ("buy", 0, 2))

    def test_uses_actual_six_gold_price(self):
        ledger = self.ledger(budget=6)
        before = snapshot(price=6)
        decision = ledger.decide(before)
        self.assertEqual(decision.price, 6)
        self.assertTrue(ledger.verify_and_commit(before, bought(before), decision).confirmed)
        self.assertEqual((ledger.spent, ledger.bought), (6, 1))

    def test_zero_budget_can_buy_explicit_zero_price(self):
        ledger = self.ledger(budget=0)
        before = snapshot(gold=0, price=0)
        decision = ledger.decide(before)
        self.assertEqual(decision.kind, "buy")
        self.assertTrue(ledger.verify_and_commit(before, bought(before), decision).confirmed)
        self.assertEqual((ledger.spent, ledger.bought), (0, 1))

    def test_unaffordable_target_stops_instead_of_refreshing(self):
        decision = self.ledger(budget=5).decide(snapshot(price=6))
        self.assertEqual(decision.kind, "stop")

    def test_paid_refresh_uses_displayed_fee(self):
        ledger = self.ledger(budget=7)
        before = snapshot(target="俄洛伊", fee=3)
        decision = ledger.decide(before)
        after = replace(snapshot(target="提莫"), gold=17)
        self.assertEqual((decision.kind, decision.price), ("refresh", 3))
        self.assertTrue(ledger.verify_and_commit(before, after, decision).confirmed)
        self.assertEqual((ledger.spent, ledger.bought), (3, 0))

    def test_free_refresh_does_not_consume_gold_budget(self):
        ledger = self.ledger(budget=0)
        before = snapshot(target="俄洛伊", fee=0)
        after = replace(snapshot(target="提莫"), refresh_cost=0)
        decision = ledger.decide(before)
        self.assertTrue(ledger.verify_and_commit(before, after, decision).confirmed)
        self.assertEqual((ledger.spent, ledger.actions), (0, 1))

    def test_gold_charge_without_empty_slot_does_not_count_purchase(self):
        before = snapshot()
        for gold in (20, 18):
            with self.subTest(gold=gold):
                ledger = self.ledger()
                verification = ledger.verify_and_commit(before, replace(before, gold=gold), ledger.decide(before))
                self.assertFalse(verification.confirmed)
                self.assertEqual((ledger.spent, ledger.bought), (0, 0))

    def test_purchase_with_simultaneous_income_uses_card_evidence(self):
        ledger = self.ledger()
        before = snapshot()
        self.assertTrue(ledger.verify_and_commit(before, bought(before, gold=20), ledger.decide(before)).confirmed)
        self.assertEqual((ledger.bought, ledger.spent, ledger.available_gold), (1, 2, 18))

    def test_unchanged_gold_is_retryable_without_committing_payment(self):
        ledger = self.ledger()
        before = snapshot()
        result = ledger.verify_and_commit(before, replace(before), ledger.decide(before))
        self.assertFalse(result.confirmed)
        self.assertTrue(result.retryable)
        self.assertEqual((ledger.spent, ledger.bought, ledger.actions), (0, 0, 0))

    def test_paid_purchase_with_old_or_unreadable_card_can_be_reobserved(self):
        before = snapshot()
        old_card = replace(before, gold=18)
        unknown_cards = (replace(before.cards[0], name="", price=None), *before.cards[1:])
        unknown_card = replace(old_card, cards=unknown_cards, errors=("unreadable_slot_0",))
        for after in (old_card, unknown_card):
            with self.subTest(after=after):
                ledger = self.ledger()
                result = ledger.verify_and_commit(before, after, ledger.decide(before))
                self.assertFalse(result.confirmed)
                self.assertTrue(result.retryable)
                self.assertEqual((ledger.spent, ledger.bought, ledger.actions), (0, 0, 0))

    def test_retryable_observation_does_not_prevent_a_later_single_commit(self):
        ledger = self.ledger(quantity=2)
        before = snapshot()
        decision = ledger.decide(before)
        self.assertTrue(ledger.verify_and_commit(before, replace(before), decision).retryable)
        after = bought(before)
        self.assertTrue(ledger.verify_and_commit(before, after, decision).confirmed)
        duplicate = ledger.verify_and_commit(before, after, decision)
        self.assertFalse(duplicate.confirmed)
        self.assertFalse(duplicate.retryable)
        self.assertEqual((ledger.spent, ledger.bought, ledger.actions), (2, 1, 1))

    def test_unchanged_paid_and_free_refreshes_are_retryable(self):
        for fee in (0, 2):
            with self.subTest(fee=fee):
                ledger = self.ledger()
                before = snapshot(target="提莫", fee=fee)
                after = replace(before, gold=before.gold-fee)
                result = ledger.verify_and_commit(before, after, ledger.decide(before))
                self.assertFalse(result.confirmed)
                self.assertTrue(result.retryable)
                self.assertEqual((ledger.spent, ledger.bought, ledger.actions), (0, 0, 0))

    def test_known_wrong_round_level_or_replacement_card_is_not_retryable(self):
        before = snapshot()
        replaced_cards = (replace(before.cards[0], name="提莫", price=1), *before.cards[1:])
        for after in (replace(bought(before), stage="2-2"),
                      replace(bought(before), level=5), replace(bought(before), cards=replaced_cards)):
            with self.subTest(after=after):
                ledger = self.ledger()
                result = ledger.verify_and_commit(before, after, ledger.decide(before))
                self.assertFalse(result.confirmed)
                self.assertFalse(result.retryable)
                self.assertEqual((ledger.spent, ledger.bought, ledger.actions), (0, 0, 0))

    def test_round_change_does_not_confirm_stale_click(self):
        ledger = self.ledger()
        before = snapshot()
        after = replace(bought(before), stage="2-2")
        self.assertFalse(ledger.verify_and_commit(before, after, ledger.decide(before)).confirmed)
        self.assertEqual(ledger.bought, 0)

    def test_new_income_never_expands_remaining_budget(self):
        ledger = self.ledger(budget=2, quantity=3)
        before = snapshot()
        self.assertTrue(ledger.verify_and_commit(before, bought(before), ledger.decide(before)).confirmed)
        self.assertEqual(ledger.decide(snapshot(gold=50, target="俄洛伊")).kind, "stop")
        self.assertEqual(ledger.remaining_budget, 0)

    def test_starting_gold_is_initialized_once_including_zero(self):
        ledger = self.ledger()
        self.assertIsNone(ledger.initial_gold)
        self.assertIsNone(ledger.available_gold)
        self.assertTrue(ledger.initialize_gold(0))
        self.assertFalse(ledger.initialize_gold(9999))
        self.assertFalse(ledger.initialize_gold(None))
        self.assertEqual((ledger.initial_gold, ledger.available_gold), (0, 0))

    def test_missing_or_invalid_starting_gold_never_authorizes_an_action(self):
        for gold in (None, True, 20.0, -1, 10000):
            with self.subTest(gold=gold):
                ledger = self.ledger()
                with self.assertRaisesRegex(ValueError, "启动时.*金币"):
                    ledger.initialize_gold(gold)
                before = snapshot(gold=gold)
                self.assertEqual(ledger.decide(before).kind, "blocked")
                self.assertFalse(ledger.verify_and_commit(
                    before, bought(snapshot()), ShopDecision("buy", "伪造操作", 0, 2),
                ).confirmed)
                self.assertIsNone(ledger.initial_gold)
                self.assertEqual((ledger.spent, ledger.bought, ledger.actions), (0, 0, 0))

    def test_masked_gold_after_start_allows_confirmed_purchase_and_next_decision(self):
        ledger = self.ledger(quantity=3)
        before = snapshot()
        decision = ledger.decide(before)
        after = replace(bought(before), gold=None, errors=("unreadable_gold",))
        self.assertTrue(ledger.verify_and_commit(before, after, decision).confirmed)
        self.assertEqual((ledger.initial_gold, ledger.available_gold, ledger.spent), (20, 18, 2))
        self.assertEqual(ledger.decide(after).kind, "refresh")

    def test_refresh_can_be_planned_and_confirmed_while_gold_is_masked(self):
        ledger = self.ledger()
        ledger.initialize_gold(5)
        before = replace(snapshot(gold=None, target="俄洛伊"), errors=("unreadable_gold",))
        after = replace(snapshot(gold=None, target="提莫"), errors=("unreadable_gold",))
        decision = ledger.decide(before)
        self.assertEqual((decision.kind, decision.price), ("refresh", 2))
        self.assertTrue(ledger.verify_and_commit(before, after, decision).confirmed)
        self.assertEqual((ledger.available_gold, ledger.spent, ledger.bought), (3, 2, 0))

    def test_starting_balance_caps_spending_when_budget_is_larger(self):
        ledger = self.ledger(budget=20, quantity=3)
        before = snapshot(gold=3)
        decision = ledger.decide(before)
        self.assertTrue(ledger.verify_and_commit(before, bought(before, gold=100), decision).confirmed)
        self.assertEqual((ledger.initial_gold, ledger.available_gold, ledger.remaining_budget), (3, 1, 18))
        for later in (snapshot(gold=100), snapshot(gold=None), snapshot(gold=None, target="提莫")):
            with self.subTest(later=later):
                decision = ledger.decide(later)
                self.assertEqual(decision.kind, "stop")
                self.assertIn("金币不足", decision.reason)
        self.assertEqual(ledger.initial_gold, 3)

    def test_unconfirmed_action_does_not_reduce_starting_balance(self):
        ledger = self.ledger(quantity=2)
        before = snapshot(gold=6, price=6)
        decision = ledger.decide(before)
        self.assertTrue(ledger.verify_and_commit(before, replace(before, gold=None), decision).retryable)
        self.assertEqual((ledger.available_gold, ledger.spent), (6, 0))
        self.assertTrue(ledger.verify_and_commit(before, replace(bought(before), gold=None), decision).confirmed)
        self.assertEqual((ledger.available_gold, ledger.spent), (0, 6))

    def test_gold_value_changes_cannot_bypass_duplicate_evidence_guard(self):
        ledger = self.ledger(quantity=3)
        before = snapshot()
        after = replace(bought(before), gold=None)
        decision = ledger.decide(before)
        self.assertTrue(ledger.verify_and_commit(before, after, decision).confirmed)
        repeated = ledger.verify_and_commit(replace(before, gold=None), replace(after, gold=9999), decision)
        self.assertFalse(repeated.confirmed)
        self.assertIn("已经计入", repeated.reason)
        self.assertEqual((ledger.spent, ledger.bought, ledger.actions), (2, 1, 1))

    def test_optional_gold_still_rejects_bad_types_and_other_critical_errors(self):
        ledger = self.ledger()
        ledger.initialize_gold(20)
        for gold in (True, 20.0, -1, 10000):
            with self.subTest(gold=gold):
                self.assertEqual(ledger.decide(snapshot(gold=gold)).kind, "blocked")
                self.assertFalse(ledger.verify_and_commit(
                    snapshot(gold=None), replace(bought(snapshot()), gold=gold),
                    ShopDecision("buy", "目标", 0, 2),
                ).confirmed)
        for error in ("unreadable_level", "unreadable_stage", "selection_overlay"):
            with self.subTest(error=error):
                before = replace(snapshot(gold=None), errors=("unreadable_gold", error))
                self.assertEqual(ledger.decide(before).kind, "blocked")
        self.assertEqual((ledger.spent, ledger.bought), (0, 0))

    def test_masked_gold_does_not_make_unchanged_refresh_count_as_success(self):
        ledger = self.ledger()
        ledger.initialize_gold(10)
        before = replace(snapshot(gold=None, target="提莫"), errors=("unreadable_gold",))
        decision = ledger.decide(before)
        result = ledger.verify_and_commit(before, replace(before), decision)
        self.assertFalse(result.confirmed)
        self.assertTrue(result.retryable)
        self.assertEqual((ledger.available_gold, ledger.spent, ledger.actions), (10, 0, 0))

    def test_quantity_means_successful_additional_purchases(self):
        ledger = self.ledger(quantity=2)
        before = snapshot()
        cards = tuple(replace(card, name="巴德", price=2) if card.slot == 1 else card for card in before.cards)
        before = replace(before, cards=cards)
        after_first = bought(before)
        self.assertTrue(ledger.verify_and_commit(before, after_first, ledger.decide(before)).confirmed)
        self.assertEqual(ledger.bought, 1)
        after_second = bought(after_first, 1)
        self.assertTrue(ledger.verify_and_commit(after_first, after_second, ledger.decide(after_first)).confirmed)
        self.assertEqual((ledger.bought, ledger.spent), (2, 4))
        self.assertEqual(ledger.decide(after_second).kind, "stop")

    def test_does_not_fuzzily_match_similar_name(self):
        self.assertEqual(self.ledger().decide(snapshot(target="巴得")).kind, "refresh")

    def test_rejects_invalid_numeric_or_mode_settings(self):
        for parameter in ({"budget": -1}, {"budget": "1.5"}, {"budget": "1 0"}, {"quantity": 0}, {"quantity": True}, {"mode": "其他模式"}):
            with self.subTest(parameter=parameter), self.assertRaises(ValueError):
                ShopSettings.from_mapping({"target_name": "巴德", **parameter})

    def test_uncertain_other_slot_allows_known_buy_but_blocks_refresh(self):
        ledger = self.ledger(quantity=2)
        before = snapshot()
        cards = tuple(replace(card, name="", price=None) if card.slot == 3 else card for card in before.cards)
        before = replace(before, cards=cards, errors=("unreadable_slot_3",))
        decision = ledger.decide(before)
        self.assertEqual(decision.kind, "buy")
        after = bought(before)
        self.assertTrue(ledger.verify_and_commit(before, after, decision).confirmed)
        self.assertEqual(ledger.decide(after).kind, "blocked")

    def test_same_purchase_evidence_cannot_be_counted_twice(self):
        ledger = self.ledger(quantity=3)
        before = snapshot()
        after = bought(before)
        decision = ledger.decide(before)
        self.assertTrue(ledger.verify_and_commit(before, after, decision).confirmed)
        self.assertFalse(ledger.verify_and_commit(replace(before), replace(after), decision).confirmed)
        self.assertEqual((ledger.bought, ledger.spent), (1, 2))

    def test_forged_refresh_cannot_skip_a_visible_target(self):
        ledger = self.ledger()
        before = snapshot()
        after = replace(snapshot(target="提莫"), gold=18)
        forged = ShopDecision("refresh", "伪造为刷新", price=2)
        self.assertFalse(ledger.verify_and_commit(before, after, forged).confirmed)
        self.assertEqual((ledger.spent, ledger.bought, ledger.actions), (0, 0, 0))

    def test_forged_price_or_slot_cannot_be_committed(self):
        before = snapshot()
        for decision in (
            ShopDecision("buy", "伪造低价", 0, 0),
            ShopDecision("buy", "伪造卡槽", 1, 2),
            ShopDecision("buy", "布尔值不是卡槽", False, 2),
            ShopDecision("buy", "布尔值不是价格", 0, True),
            ShopDecision("refresh", "刷新没有购买卡槽", 0, 2),
        ):
            with self.subTest(decision=decision):
                ledger = self.ledger()
                after = bought(before, gold=before.gold - decision.price)
                self.assertFalse(ledger.verify_and_commit(before, after, decision).confirmed)
                self.assertEqual((ledger.spent, ledger.bought), (0, 0))

    def test_verification_rechecks_limits_instead_of_trusting_old_decision(self):
        for limit in ("budget", "quantity", "actions"):
            with self.subTest(limit=limit):
                ledger = self.ledger(budget=2, quantity=1)
                before = snapshot()
                decision = ledger.decide(before)
                if limit == "budget":
                    ledger.spent = 2
                elif limit == "quantity":
                    ledger.bought = 1
                else:
                    ledger.actions = ledger.settings.max_actions
                previous = ledger.spent, ledger.bought, ledger.actions
                self.assertFalse(ledger.verify_and_commit(before, bought(before), decision).confirmed)
                self.assertEqual((ledger.spent, ledger.bought, ledger.actions), previous)

    def test_malformed_observations_never_authorize_payment(self):
        before = snapshot(price=0)
        for change in (
            {"gold": True}, {"gold": 20.0}, {"level": None},
            {"stage": ""}, {"stage": "2-1?"}, {"captured_at": float("nan")},
            {"cards": (before.cards[0], before.cards[0], *before.cards[2:])},
        ):
            with self.subTest(change=change):
                invalid = replace(before, **change)
                ledger = self.ledger()
                self.assertEqual(ledger.decide(invalid).kind, "blocked")
                self.assertFalse(ledger.verify_and_commit(invalid, bought(before), ShopDecision("buy", "伪造操作", 0, 0)).confirmed)
                self.assertEqual((ledger.spent, ledger.bought), (0, 0))

    def test_backward_or_same_timestamp_does_not_confirm_an_action(self):
        ledger = self.ledger()
        before = replace(snapshot(), captured_at=20.0)
        decision = ledger.decide(before)
        for captured_at in (19.0, 20.0):
            with self.subTest(captured_at=captured_at):
                self.assertFalse(ledger.verify_and_commit(before, replace(bought(before), captured_at=captured_at), decision).confirmed)
        self.assertTrue(ledger.verify_and_commit(before, replace(bought(before), captured_at=21.0), decision).confirmed)

    def test_refresh_needs_changed_shop_or_confirmed_free_charge(self):
        ledger = self.ledger()
        before = snapshot(target="提莫")
        self.assertFalse(ledger.verify_and_commit(before, replace(before, gold=18), ledger.decide(before)).confirmed)
        before = replace(before, refresh_cost=0, free_refreshes=1)
        after = replace(before, free_refreshes=0)
        self.assertTrue(ledger.verify_and_commit(before, after, ledger.decide(before)).confirmed)
        self.assertEqual((ledger.spent, ledger.actions), (0, 1))

    def test_another_known_slot_changing_makes_purchase_ambiguous(self):
        ledger = self.ledger()
        before = snapshot()
        after = bought(before)
        cards = tuple(replace(card, name="提莫") if card.slot == 1 else card for card in after.cards)
        self.assertFalse(ledger.verify_and_commit(before, replace(after, cards=cards), ledger.decide(before)).confirmed)
        self.assertEqual(ledger.bought, 0)

    def test_paid_fee_conflicting_with_free_counter_blocks_refresh_only(self):
        before = replace(snapshot(target="提莫"), free_refreshes=1)
        self.assertEqual(self.ledger().decide(before).kind, "blocked")
        before = replace(snapshot(), free_refreshes=1)
        self.assertEqual(self.ledger().decide(before).kind, "buy")

    def test_identified_non_targets_can_skip_their_price_and_still_refresh(self):
        before = snapshot(target="提莫")
        before = replace(before, cards=tuple(replace(card, price=None, price_checked=False) for card in before.cards))
        self.assertTrue(all(card.name_known and not card.available for card in before.cards))
        self.assertEqual(self.ledger().decide(before).kind, "refresh")

    def test_target_without_a_price_must_not_be_refreshed_away(self):
        before = snapshot()
        before = replace(before, cards=tuple(replace(card, price=None, price_checked=False) for card in before.cards))
        self.assertEqual(self.ledger().decide(before).kind, "blocked")

    def test_unknown_price_is_not_the_same_as_deliberately_skipped_price(self):
        before = snapshot(target="提莫")
        before = replace(before, cards=tuple(replace(card, price=None) for card in before.cards))
        self.assertEqual(self.ledger().decide(before).kind, "blocked")
        skipped = replace(before, cards=tuple(replace(card, price_checked=False) for card in before.cards))
        self.assertEqual(self.ledger().decide(skipped).kind, "refresh")

    def test_selective_price_flag_cannot_hide_an_invalid_price(self):
        before = snapshot()
        for values in ({"price_checked": "false"}, {"price_checked": False}):
            with self.subTest(values=values):
                invalid = replace(before, cards=(replace(before.cards[0], **values), *before.cards[1:]))
                self.assertEqual(self.ledger().decide(invalid).kind, "blocked")
        empty_without_price_check = replace(before.cards[0], name="", price=None, empty=True, price_checked=False)
        invalid = replace(before, cards=(empty_without_price_check, *before.cards[1:]))
        self.assertEqual(self.ledger().decide(invalid).kind, "blocked")

    def test_purchase_still_checks_other_identified_slots_without_prices(self):
        before = snapshot()
        before = replace(before, cards=(before.cards[0], *(replace(card, price=None, price_checked=False)
                                                         for card in before.cards[1:])))
        ledger = self.ledger()
        decision = ledger.decide(before)
        after = bought(before)
        changed = replace(after, cards=(after.cards[0], replace(after.cards[1], name="提莫"), *after.cards[2:]))
        result = ledger.verify_and_commit(before, changed, decision)
        self.assertFalse(result.confirmed)
        self.assertFalse(result.retryable)
        self.assertEqual(ledger.spent, 0)
        self.assertTrue(ledger.verify_and_commit(before, after, decision).confirmed)
        self.assertEqual((ledger.spent, ledger.bought), (2, 1))

    def test_replacing_the_purchased_slot_with_an_unpriced_known_card_is_not_retryable(self):
        ledger = self.ledger()
        before = snapshot()
        decision = ledger.decide(before)
        after = replace(before, cards=(replace(before.cards[0], name="提莫", price=None, price_checked=False),
                                       *before.cards[1:]))
        result = ledger.verify_and_commit(before, after, decision)
        self.assertFalse(result.confirmed)
        self.assertFalse(result.retryable)

    def test_refresh_can_be_verified_from_changed_names_without_unneeded_prices(self):
        ledger = self.ledger()
        before = snapshot(target="提莫")
        before = replace(before, cards=tuple(replace(card, price=None, price_checked=False) for card in before.cards))
        decision = ledger.decide(before)
        after = replace(before, gold=None, cards=(replace(before.cards[0], name="亚索"), *before.cards[1:]))
        self.assertTrue(ledger.verify_and_commit(before, after, decision).confirmed)
        self.assertEqual((ledger.spent, ledger.actions), (2, 1))

    def test_same_shop_ignores_only_deliberately_unread_prices(self):
        before = snapshot(target="提莫")
        skipped = replace(before, cards=(replace(before.cards[0], price=None, price_checked=False),
                                         *before.cards[1:]))
        self.assertTrue(before.same_shop(skipped))
        self.assertTrue(skipped.same_shop(before))
        missing = replace(before, cards=(replace(before.cards[0], price=None), *before.cards[1:]))
        self.assertFalse(before.same_shop(missing))

    def test_changed_price_read_state_cannot_confirm_an_unchanged_refresh(self):
        ledger = self.ledger()
        before = snapshot(target="提莫")
        decision = ledger.decide(before)
        after = replace(before, gold=None, cards=(replace(before.cards[0], price=None, price_checked=False),
                                                  *before.cards[1:]))
        result = ledger.verify_and_commit(before, after, decision)
        self.assertFalse(result.confirmed)
        self.assertTrue(result.retryable)
        self.assertEqual((ledger.spent, ledger.actions), (0, 0))

    def test_prices_read_on_both_sides_still_confirm_a_real_shop_change(self):
        ledger = self.ledger()
        before = snapshot(target="提莫")
        decision = ledger.decide(before)
        after = replace(before, gold=None, cards=(replace(before.cards[0], price=6), *before.cards[1:]))
        self.assertFalse(before.same_shop(after))
        self.assertTrue(ledger.verify_and_commit(before, after, decision).confirmed)
        self.assertEqual((ledger.spent, ledger.actions), (2, 1))

    def test_same_shop_uses_slot_numbers_and_rejects_changed_names_or_empty_status(self):
        before = snapshot(target="提莫")
        self.assertTrue(before.same_shop(replace(before, cards=tuple(reversed(before.cards)))))
        for changed in (replace(before.cards[0], name="亚索"),
                        replace(before.cards[0], name="", price=None, empty=True)):
            after = replace(before, cards=(changed, *before.cards[1:]))
            self.assertFalse(before.same_shop(after))

    def test_cross_round_refresh_reserves_budget_and_cash_without_confirming_spend(self):
        ledger = self.ledger(budget=9, quantity=3)
        before = snapshot(gold=7, target="提莫", fee=3)
        decision = ledger.decide(before)
        self.assertTrue(ledger.reserve_unconfirmed(before, decision))
        self.assertEqual((ledger.spent, ledger.bought, ledger.reserved_spent, ledger.actions), (0, 0, 3, 1))
        self.assertEqual((ledger.remaining_budget, ledger.available_gold), (6, 4))
        self.assertEqual(ledger.uncertain_buys, 0)

    def test_same_uncertain_action_is_reserved_only_once_even_if_gold_disappears(self):
        ledger = self.ledger(quantity=3)
        before = snapshot()
        decision = ledger.decide(before)
        self.assertTrue(ledger.reserve_unconfirmed(before, decision))
        self.assertFalse(ledger.reserve_unconfirmed(replace(before, gold=None), decision))
        self.assertEqual((ledger.reserved_spent, ledger.uncertain_buys, ledger.actions), (2, 1, 1))
        self.assertEqual((ledger.spent, ledger.bought), (0, 0))

    def test_reserved_action_cannot_later_be_confirmed_from_the_same_input_frame(self):
        ledger = self.ledger(quantity=3)
        before = snapshot()
        decision = ledger.decide(before)
        ledger.reserve_unconfirmed(before, decision)
        result = ledger.verify_and_commit(before, bought(before), decision)
        self.assertFalse(result.confirmed)
        self.assertFalse(result.retryable)
        self.assertEqual((ledger.spent, ledger.bought, ledger.reserved_spent, ledger.actions), (0, 0, 2, 1))

    def test_confirmed_action_cannot_later_be_reserved_or_confirmed_again(self):
        ledger = self.ledger(quantity=3)
        before = snapshot()
        decision = ledger.decide(before)
        after = bought(before)
        self.assertTrue(ledger.verify_and_commit(before, after, decision).confirmed)
        self.assertFalse(ledger.reserve_unconfirmed(before, decision))
        self.assertFalse(ledger.verify_and_commit(before, replace(after, gold=99), decision).confirmed)
        self.assertEqual((ledger.spent, ledger.bought, ledger.reserved_spent, ledger.actions), (2, 1, 0, 1))

    def test_reservations_do_not_authorize_more_than_the_remaining_budget(self):
        ledger = self.ledger(budget=3, quantity=3)
        before = snapshot(target="提莫", fee=2)
        first = ledger.decide(before)
        self.assertTrue(ledger.reserve_unconfirmed(before, first))
        next_round = replace(before, stage="2-2", gold=None, captured_at=1)
        self.assertEqual(ledger.decide(next_round).kind, "stop")
        with self.assertRaises(ValueError):
            ledger.reserve_unconfirmed(next_round, first)
        self.assertEqual((ledger.reserved_spent, ledger.actions), (2, 1))

    def test_reservations_do_not_authorize_more_than_the_starting_cash(self):
        ledger = self.ledger(budget=50, quantity=3)
        before = snapshot(gold=3, target="提莫", fee=2)
        first = ledger.decide(before)
        ledger.reserve_unconfirmed(before, first)
        next_round = replace(before, stage="2-2", gold=99, captured_at=1)
        self.assertEqual((ledger.initial_gold, ledger.available_gold), (3, 1))
        self.assertEqual(ledger.decide(next_round).kind, "stop")
        with self.assertRaises(ValueError):
            ledger.reserve_unconfirmed(next_round, first)
        self.assertEqual((ledger.reserved_spent, ledger.actions), (2, 1))

    def test_uncertain_buys_limit_future_purchases_without_claiming_they_succeeded(self):
        ledger = self.ledger(quantity=1)
        before = snapshot()
        decision = ledger.decide(before)
        ledger.reserve_unconfirmed(before, decision)
        result = ledger.decide(replace(before, stage="2-2", gold=None, captured_at=1))
        self.assertEqual(result.kind, "stop")
        self.assertIn("待核对", result.reason)
        self.assertEqual((ledger.bought, ledger.uncertain_buys), (0, 1))

    def test_confirmed_and_uncertain_purchases_share_one_quantity_limit(self):
        ledger = self.ledger(quantity=2)
        before = snapshot()
        first = ledger.decide(before)
        ledger.reserve_unconfirmed(before, first)
        next_round = replace(before, stage="2-2", gold=None, captured_at=1)
        second = ledger.decide(next_round)
        self.assertEqual(second.kind, "buy")
        after = replace(bought(before), stage="2-2", gold=None, captured_at=2)
        self.assertTrue(ledger.verify_and_commit(next_round, after, second).confirmed)
        result = ledger.decide(replace(before, stage="2-3", gold=None, captured_at=3))
        self.assertEqual(result.kind, "stop")
        self.assertIn("待核对", result.reason)
        self.assertEqual((ledger.bought, ledger.uncertain_buys, ledger.spent, ledger.reserved_spent), (1, 1, 2, 2))

    def test_zero_fee_uncertain_refresh_counts_one_action_but_reserves_no_money(self):
        settings = ShopSettings("大橘大利", "巴德", 0, 1, max_actions=1)
        ledger = ShopLedger(settings)
        before = snapshot(gold=0, target="提莫", fee=0)
        decision = ledger.decide(before)
        self.assertTrue(ledger.reserve_unconfirmed(before, decision))
        self.assertEqual((ledger.spent, ledger.reserved_spent, ledger.actions, ledger.available_gold), (0, 0, 1, 0))
        self.assertEqual(ledger.decide(replace(before, stage="2-2", gold=None)).kind, "stop")

    def test_zero_price_uncertain_purchase_still_counts_toward_quantity(self):
        ledger = self.ledger(budget=0, quantity=1)
        before = snapshot(gold=0, price=0)
        decision = ledger.decide(before)
        self.assertTrue(ledger.reserve_unconfirmed(before, decision))
        self.assertEqual((ledger.reserved_spent, ledger.uncertain_buys, ledger.actions), (0, 1, 1))
        self.assertIn("待核对", ledger.decide(before).reason)

    def test_reserve_rejects_forged_types_price_slot_and_action(self):
        before = snapshot()
        for decision in (
            None, ShopDecision([], "错误动作"), ShopDecision("buy", "布尔价格", 0, True),
            ShopDecision("buy", "布尔槽位", False, 2), ShopDecision("buy", "改写价格", 0, 0),
            ShopDecision("buy", "其他槽位", 1, 2), ShopDecision("refresh", "已有目标不准刷新", price=2),
            ShopDecision("refresh", "刷新不指定槽位", 0, 2),
        ):
            with self.subTest(decision=decision):
                ledger = self.ledger(quantity=3)
                with self.assertRaises(ValueError):
                    ledger.reserve_unconfirmed(before, decision)
                self.assertEqual((ledger.reserved_spent, ledger.uncertain_buys, ledger.actions), (0, 0, 0))

    def test_reserve_rejects_missing_initial_gold_and_broken_observations(self):
        for before in (snapshot(gold=None), replace(snapshot(), errors=("unreadable_stage",)),
                       replace(snapshot(), stage=""), replace(snapshot(), cards=())):
            with self.subTest(before=before):
                ledger = self.ledger()
                with self.assertRaises(ValueError):
                    ledger.reserve_unconfirmed(before, ShopDecision("buy", "伪造", 0, 2))
                self.assertEqual((ledger.reserved_spent, ledger.actions), (0, 0))

    def test_reserve_rechecks_quantity_budget_and_action_limits(self):
        for limit in ("budget", "quantity", "actions"):
            with self.subTest(limit=limit):
                ledger = self.ledger(budget=2, quantity=1)
                before = snapshot()
                decision = ledger.decide(before)
                if limit == "budget":
                    ledger.reserved_spent = 2
                elif limit == "quantity":
                    ledger.uncertain_buys = 1
                else:
                    ledger.actions = ledger.settings.max_actions
                previous = ledger.reserved_spent, ledger.uncertain_buys, ledger.actions
                with self.assertRaises(ValueError):
                    ledger.reserve_unconfirmed(before, decision)
                self.assertEqual((ledger.reserved_spent, ledger.uncertain_buys, ledger.actions), previous)

    def test_cross_round_images_are_not_accepted_as_confirmed_purchase(self):
        ledger = self.ledger()
        before = snapshot()
        decision = ledger.decide(before)
        after = replace(bought(before), stage="2-2", level=5)
        self.assertFalse(ledger.verify_and_commit(before, after, decision).confirmed)
        self.assertEqual((ledger.spent, ledger.bought, ledger.reserved_spent, ledger.uncertain_buys), (0, 0, 0, 0))


if __name__ == "__main__":
    unittest.main()
