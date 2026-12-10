"""回合恢复用模拟控制器跑真实 Pipeline；不会连接游戏。"""

from dataclasses import replace
import unittest

import test_budget_shop_flow as budget_flow
from test_budget_shop_flow import SimulatedReader, SimulatedShop, OTHER_PAGE
from test_shop_state import bought, snapshot
from shop_state import ShopDecision, ShopLedger, ShopSettings


TARGET_PAGE = [("巴德", 2), *OTHER_PAGE[1:]]


class ScriptedReader(SimulatedReader):
    """每次读取可注入一次界面变化或一次短暂 OCR 失败。"""

    def capture(self):
        image = super().capture()
        controller = SCRIPTED_SHOP
        changes = controller.changes.get(controller.capture_count, {})
        for key, value in changes.get("controller", {}).items():
            setattr(controller, key, value)
        return image

    def read(self, image=None):
        result = super().read(image)
        changes = SCRIPTED_SHOP.changes.get(SCRIPTED_SHOP.capture_count, {})
        return replace(result, **changes.get("snapshot", {}))


SCRIPTED_SHOP = None


class ShopRecoveryFlowTests(unittest.TestCase):
    run_flow = budget_flow.BudgetShopFlowTests.run_flow

    def scripted(self, controller, changes=None, **params):
        global SCRIPTED_SHOP
        SCRIPTED_SHOP = controller
        controller.changes = changes or {}
        return self.run_flow(controller, reader_class=ScriptedReader, **params)

    def test_preflight_round_change_discards_old_click_and_reads_again(self):
        controller = SimulatedShop(TARGET_PAGE, changed_round_at=2)
        success, events, _ = self.scripted(controller, budget=2)
        self.assertTrue(success)
        self.assertEqual(len(controller.inputs), 1)
        self.assertTrue(any(event["event"] == "回合恢复" for event in events))
        self.assertEqual((events[-1]["spent"], events[-1]["reserved_spent"]), (2, 0))

    def test_initial_gold_is_kept_when_first_name_fails_then_gold_is_hidden(self):
        controller = SimulatedShop(TARGET_PAGE, unknown_at=1, gold_hidden_at=2)
        success, events, _ = self.scripted(controller, {2: {"controller": {"gold": 99}}}, budget=20)
        self.assertTrue(success)
        self.assertEqual(controller.gold_reads, [10])
        self.assertEqual(events[-1]["initial_gold"], 10)
        self.assertEqual((len(controller.inputs), events[-1]["spent"]), (1, 2))

    def test_missing_starting_gold_can_recover_without_an_early_click(self):
        controller = SimulatedShop(TARGET_PAGE, gold_hidden_at=1)
        success, events, _ = self.scripted(controller, budget=2)
        self.assertTrue(success)
        self.assertEqual(controller.gold_reads, [None, 10])
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual(events[-1]["initial_gold"], 10)

    def test_temporarily_closed_shop_waits_before_any_input(self):
        controller = SimulatedShop(TARGET_PAGE)
        success, events, _ = self.scripted(controller, {
            1: {"snapshot": {"is_open": False, "errors": ()}},
        }, budget=2)
        self.assertTrue(success)
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual(events[1]["snapshot"]["is_open"], False)
        self.assertTrue(any(event["event"] == "等待重新观察" for event in events))

    def test_unknown_name_during_preflight_is_retried_before_click(self):
        controller = SimulatedShop(TARGET_PAGE, unknown_at=2)
        success, events, _ = self.scripted(controller, budget=2)
        self.assertTrue(success)
        self.assertEqual(len(controller.inputs), 1)
        self.assertTrue(any(event.get("phase") == "preflight" for event in events))

    def test_post_click_short_read_failure_retries_verification_not_input(self):
        controller = SimulatedShop(TARGET_PAGE)
        success, events, _ = self.scripted(controller, {
            3: {"snapshot": {"errors": ("unreadable_slot_0",)}},
        }, budget=2)
        self.assertTrue(success)
        self.assertEqual((len(controller.inputs), events[-1]["bought"]), (1, 1))
        self.assertEqual(events[-1]["reserved_spent"], 0)

    def test_missing_round_after_click_recovers_in_same_round_without_reserve(self):
        controller = SimulatedShop(TARGET_PAGE)
        success, events, _ = self.scripted(controller, {
            3: {"snapshot": {"stage": None, "errors": ("unreadable_stage",)}},
        }, budget=2)
        self.assertTrue(success)
        self.assertEqual((len(controller.inputs), events[-1]["bought"]), (1, 1))
        self.assertEqual(events[-1]["uncertain_buys"], 0)

    def test_refresh_across_round_reserves_fee_then_can_purchase_new_target(self):
        controller = SimulatedShop(OTHER_PAGE, pages=[TARGET_PAGE], changed_round_at=3)
        success, events, _ = self.scripted(controller, budget=4)
        self.assertTrue(success)
        self.assertEqual(len(controller.inputs), 2)
        self.assertEqual((events[-1]["spent"], events[-1]["reserved_spent"]), (2, 2))
        self.assertEqual((events[-1]["bought"], events[-1]["actions"]), (1, 2))

    def test_reserved_refresh_cost_prevents_spending_the_same_budget_again(self):
        controller = SimulatedShop(OTHER_PAGE, pages=[TARGET_PAGE], changed_round_at=3)
        success, events, _ = self.scripted(controller, budget=2)
        self.assertTrue(success)
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual((events[-1]["spent"], events[-1]["reserved_spent"]), (0, 2))
        self.assertEqual(events[-1]["bought"], 0)

    def test_uncertain_purchase_counts_toward_quantity_but_not_confirmed_buys(self):
        controller = SimulatedShop([("巴德", 2), ("巴德", 2), *OTHER_PAGE[2:]], changed_round_at=3)
        success, events, _ = self.scripted(controller, budget=4, quantity=2)
        self.assertTrue(success)
        self.assertEqual(len(controller.inputs), 2)
        self.assertEqual((events[-1]["bought"], events[-1]["uncertain_buys"]), (1, 1))
        self.assertEqual((events[-1]["spent"], events[-1]["reserved_spent"]), (2, 2))

    def test_reserved_action_counts_toward_action_limit(self):
        controller = SimulatedShop([("巴德", 2), ("巴德", 2), *OTHER_PAGE[2:]], changed_round_at=3)
        success, events, _ = self.scripted(controller, budget=20, quantity=2, max_actions=1)
        self.assertTrue(success)
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual(events[-1]["actions"], 1)

    def test_cancel_while_waiting_for_round_keeps_old_click_unconfirmed(self):
        controller = SimulatedShop(TARGET_PAGE, changed_round_at=3, pause_at=3)
        _, events, _ = self.scripted(controller, stop_at=3)
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (0, 0))
        self.assertIn("取消", events[-1]["reason"])

    def test_original_timeout_still_applies_while_waiting_for_round(self):
        controller = SimulatedShop(TARGET_PAGE, changed_round_at=3, pause_at=4, pause_seconds=1.1)
        success, events, _ = self.scripted(controller, max_seconds=1)
        self.assertFalse(success)
        self.assertEqual(len(controller.inputs), 1)
        self.assertIn("时限", events[-1]["reason"])

    def test_changing_round_candidates_do_not_reset_the_retry_limit(self):
        controller = SimulatedShop(TARGET_PAGE)
        changes = {i: {"controller": {"stage": f"2-{i + 2}"}} for i in range(2, 8)}
        success, events, _ = self.scripted(controller, changes)
        self.assertFalse(success)
        self.assertEqual(controller.inputs, [])
        self.assertEqual(controller.capture_count, 5)
        self.assertIn("连续变化", events[-1]["reason"])

    def test_backward_round_cannot_be_accepted_as_a_new_round(self):
        controller = SimulatedShop(TARGET_PAGE)
        success, events, _ = self.scripted(controller, {2: {"controller": {"stage": "1-7"}}})
        self.assertFalse(success)
        self.assertEqual(controller.inputs, [])
        self.assertEqual(controller.capture_count, 5)
        self.assertIn("连续变化", events[-1]["reason"])

    def test_single_wrong_round_frame_does_not_reserve_a_purchase(self):
        controller = SimulatedShop(TARGET_PAGE)
        success, events, _ = self.scripted(controller, {
            2: {"snapshot": {"stage": "2-4"}},
        }, budget=2)
        self.assertTrue(success)
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual((events[-1]["bought"], events[-1]["uncertain_buys"]), (1, 0))

    def test_level_change_uses_the_same_stability_and_quantity_rules(self):
        for change_at in (2, 3):
            with self.subTest(change_at=change_at):
                controller = SimulatedShop(TARGET_PAGE)
                success, events, _ = self.scripted(controller, {
                    change_at: {"controller": {"level": 5}},
                }, budget=2)
                self.assertTrue(success)
                self.assertEqual(len(controller.inputs), 1)
                self.assertEqual(events[-1]["uncertain_buys"], int(change_at == 3))
                self.assertEqual(events[-1]["bought"], int(change_at == 2))

    def test_unreadable_frame_breaks_consecutive_new_round_observations(self):
        controller = SimulatedShop(TARGET_PAGE, changed_round_at=3)
        success, events, _ = self.scripted(controller, {
            4: {"snapshot": {"stage": None, "errors": ("unreadable_stage",)}},
        }, budget=2)
        self.assertTrue(success)
        self.assertEqual(len(controller.inputs), 1)
        recovery = next(i for i, event in enumerate(events) if event["event"] == "回合恢复")
        observations = [event for event in events[:recovery] if event["event"] == "观察"]
        self.assertEqual(len(observations), 6)
        self.assertEqual([event["snapshot"]["stage"] for event in observations[2:]],
                         ["2-5", None, "2-5", "2-5"])
        self.assertEqual((events[-1]["bought"], events[-1]["uncertain_buys"]), (0, 1))

    def test_repeated_same_timestamp_cannot_confirm_a_new_round(self):
        controller = SimulatedShop(TARGET_PAGE, changed_round_at=3)
        changes = {i: {"snapshot": {"captured_at": 1.0}} for i in range(3, 8)}
        success, events, _ = self.scripted(controller, changes)
        self.assertFalse(success)
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual((events[-1]["spent"], events[-1]["reserved_spent"]), (0, 0))
        self.assertIn("连续变化", events[-1]["reason"])

    def test_valid_shop_change_before_click_gets_a_new_decision(self):
        controller = SimulatedShop(TARGET_PAGE)
        success, events, _ = self.scripted(controller, {
            2: {"controller": {"offers": [("巴德", 3), *OTHER_PAGE[1:]]}},
        }, budget=3)
        self.assertTrue(success)
        self.assertEqual((len(controller.inputs), events[-1]["spent"]), (1, 3))

    def test_repeated_preflight_changes_do_not_reset_the_retry_limit(self):
        controller = SimulatedShop(TARGET_PAGE)
        changes = {i: {"controller": {"offers": [("巴德", i + 1), *OTHER_PAGE[1:]]}}
                   for i in (2, 4, 6, 8)}
        success, events, _ = self.scripted(controller, changes, budget=20)
        self.assertFalse(success)
        self.assertEqual(controller.inputs, [])
        self.assertEqual(controller.capture_count, 8)
        self.assertIn("重新观察 3 次", events[-1]["reason"])

    def test_persistent_name_failure_stops_after_three_retries(self):
        controller = SimulatedShop(TARGET_PAGE)
        changes = {i: {"snapshot": {"errors": ("unreadable_slot_0",)}} for i in range(1, 8)}
        success, events, _ = self.scripted(controller, changes)
        self.assertFalse(success)
        self.assertEqual(controller.inputs, [])
        self.assertEqual(controller.capture_count, 4)
        self.assertIn("重新观察 3 次", events[-1]["reason"])


class ShopReservationTests(unittest.TestCase):
    def ledger(self, *, budget=10, quantity=2, max_actions=200):
        return ShopLedger(ShopSettings("大橘大利", "巴德", budget, quantity, max_actions=max_actions))

    def test_reserve_is_idempotent_and_never_becomes_a_confirmed_result(self):
        ledger = self.ledger()
        before = snapshot()
        decision = ledger.decide(before)
        self.assertTrue(ledger.reserve_unconfirmed(before, decision))
        self.assertFalse(ledger.reserve_unconfirmed(before, decision))
        self.assertFalse(ledger.verify_and_commit(before, bought(before), decision).confirmed)
        self.assertEqual((ledger.spent, ledger.bought, ledger.actions), (0, 0, 1))
        self.assertEqual((ledger.reserved_spent, ledger.uncertain_buys), (2, 1))

    def test_confirmed_action_cannot_be_reserved_again(self):
        ledger = self.ledger()
        before = snapshot()
        decision = ledger.decide(before)
        self.assertTrue(ledger.verify_and_commit(before, bought(before), decision).confirmed)
        self.assertFalse(ledger.reserve_unconfirmed(before, decision))
        self.assertEqual((ledger.spent, ledger.bought, ledger.actions), (2, 1, 1))
        self.assertEqual((ledger.reserved_spent, ledger.uncertain_buys), (0, 0))

    def test_reservation_reduces_both_budget_and_starting_gold(self):
        ledger = self.ledger(budget=20)
        before = snapshot(gold=2)
        ledger.reserve_unconfirmed(before, ledger.decide(before))
        self.assertEqual((ledger.available_gold, ledger.remaining_budget), (0, 18))
        self.assertEqual(ledger.decide(snapshot(gold=99, captured=2)).kind, "stop")
        self.assertEqual(ledger.initial_gold, 2)

    def test_uncertain_quantity_stops_before_another_buy(self):
        ledger = self.ledger(quantity=1)
        before = snapshot()
        ledger.reserve_unconfirmed(before, ledger.decide(before))
        decision = ledger.decide(snapshot(captured=2))
        self.assertEqual(decision.kind, "stop")
        self.assertIn("待核对", decision.reason)

    def test_uncertain_refresh_counts_toward_the_action_limit(self):
        ledger = self.ledger(max_actions=1)
        before = snapshot(target=False)
        ledger.reserve_unconfirmed(before, ledger.decide(before))
        self.assertEqual(ledger.decide(snapshot(captured=2)).kind, "stop")
        self.assertEqual((ledger.actions, ledger.uncertain_buys), (1, 0))

    def test_forged_reservation_cannot_authorize_extra_spending(self):
        for decision in (ShopDecision("buy", "", 0, 9), ShopDecision("buy", "", True, 2),
                         ShopDecision("refresh", "", 0, 2), ShopDecision("stop", "", price=0)):
            with self.subTest(decision=decision):
                ledger = self.ledger()
                with self.assertRaises(ValueError):
                    ledger.reserve_unconfirmed(snapshot(), decision)
                self.assertEqual((ledger.spent, ledger.reserved_spent, ledger.actions), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
