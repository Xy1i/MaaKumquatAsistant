"""本地模拟控制器运行真实 Pipeline；不会连接模拟器或游戏。"""

import contextlib
import io
import json
import os
from dataclasses import replace
from pathlib import Path
import shutil
import sys
import time
import unittest
from unittest.mock import patch

import numpy as np
from maa.controller import CustomController
from maa.library import Library

Library.version()  # 先固定本进程为 Framework 宿主，再导入 Agent 注册装饰器。
from maa.agent.agent_server import AgentServer
from maa.resource import Resource
from maa.tasker import Tasker

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
with patch.object(AgentServer, "custom_action", side_effect=lambda name: lambda cls: cls), \
     patch.object(AgentServer, "custom_recognition", side_effect=lambda name: lambda cls: cls), \
     patch.object(AgentServer, "add_tasker_sink"):
    import shop_action
from shop_state import ShopOffer, ShopSnapshot
from shop_vision import ShopLayout


OTHER_PAGE = [("亚索", 2), ("提莫", 2), ("兰博", 1), ("俄洛伊", 1), ("妮蔻", 2)]
ACTIVE = None


class SimulatedShop(CustomController):
    def __init__(self, offers, *, gold=10, fee=2, pages=(), full_bench=False,
                 changed_round_at=None, unknown_at=None, gold_hidden_at=None,
                 delay_reads=0, stale_at=None, pause_at=None, pause_seconds=0.08, overlay_at=None):
        self.offers, self.gold, self.fee = list(offers), gold, fee
        self.pages, self.full_bench = list(pages), full_bench
        self.changed_round_at, self.unknown_at = changed_round_at, unknown_at
        self.gold_hidden_at, self.stale_at = gold_hidden_at, stale_at
        self.pause_at, self.overlay_at = pause_at, overlay_at
        self.pause_seconds = pause_seconds
        self.stage, self.level = "2-3", 4
        self.inputs, self.gold_reads = [], []
        self.capture_count = 0
        self.delay_reads, self.pending = delay_reads, None
        super().__init__()

    def connect(self): return True
    def request_uuid(self): return "minimal-budget-shop-controller"
    def get_features(self): return 0
    def screencap(self): return np.zeros((720, 1266, 3), dtype=np.uint8)

    def click(self, x, y):
        self.inputs.append((x, y))
        if self.pending is not None:
            raise AssertionError("同一动作被重复点击")
        self.pending = (x, y)
        if self.delay_reads == 0:
            self.apply_click()
        return True

    def apply_click(self):
        x, y = self.pending
        self.pending = None
        if (x, y) == ShopLayout().refresh_point:
            if not self.pages:
                return
            self.gold -= self.fee
            self.offers = list(self.pages.pop(0))
        elif not self.full_bench:
            slot = next(i for i, box in enumerate(ShopLayout().card_boxes)
                        if (x, y) == (box[0] + box[2] // 2, box[1] + box[3] // 2))
            self.gold -= self.offers[slot][1]
            self.offers[slot] = None


class SimulatedReader:
    def __init__(self, context, layout=None, *, name_matcher=None, target_name=None):
        self.context, self.layout = context, layout or ShopLayout()
        self.read_gold = True
        self.target_name = target_name
        self.last_image = None
        self.last_reads = {}

    def capture(self):
        ACTIVE.capture_count += 1
        if ACTIVE.changed_round_at == ACTIVE.capture_count:
            ACTIVE.stage = "2-5"
        self.last_image = self.context.tasker.controller.post_screencap().wait().get()
        if ACTIVE.pause_at == ACTIVE.capture_count:
            time.sleep(ACTIVE.pause_seconds)
        return self.last_image

    def read(self, image=None):
        if image is None:
            image = self.capture()
        controller = ACTIVE
        if controller.pending is not None and controller.delay_reads is not None:
            if controller.delay_reads <= 0:
                controller.apply_click()
            else:
                controller.delay_reads -= 1
        cards = tuple(ShopOffer(i, offer[0] if offer else "", offer[1] if offer else None,
                                self.layout.card_boxes[i], empty=offer is None)
                      for i, offer in enumerate(controller.offers))
        if controller.unknown_at == controller.capture_count:
            cards = (ShopOffer(0, "未知名字", 2, cards[0].box), *cards[1:])
        gold = None
        if self.read_gold:
            gold = None if controller.gold_hidden_at == controller.capture_count else controller.gold
            controller.gold_reads.append(gold)
        is_open = controller.overlay_at != controller.capture_count
        errors = () if is_open else ("selection_overlay",)
        captured = time.monotonic() - (10 if controller.stale_at == controller.capture_count else 0)
        return ShopSnapshot(gold, controller.level, controller.stage, controller.fee,
                            1 if controller.fee == 0 else 0, tuple(cards), is_open,
                            errors, captured)


class BudgetShopFlowTests(unittest.TestCase):
    def run_flow(self, controller, *, target="巴德", budget=20, quantity=1, stop_at=None, max_seconds=120,
                 readonly=False, selected_target=None, reader_class=SimulatedReader, max_actions=200):
        global ACTIVE
        ACTIVE = controller
        shop_action.SESSIONS.clear()
        shop_action.FAILURES.clear()
        directory = ROOT / "debug/core-flow-tests" / self._testMethodName / str(time.time_ns())
        resource_dir = directory / "resource/pipeline"
        resource_dir.mkdir(parents=True)
        shutil.copy2(ROOT / "assets/resource/pipeline/budget_shop.json", resource_dir)
        Tasker.set_log_dir(directory / "maafw")
        resource = Resource()
        self.assertTrue(resource.post_bundle(resource_dir.parent).wait().succeeded)
        self.assertTrue(resource.register_custom_action("budget_shop", shop_action.BudgetShopAction()))
        self.assertTrue(resource.register_custom_recognition("budget_shop_branch", shop_action.BudgetShopBranch()))
        self.assertTrue(controller.post_connection().wait().succeeded)
        tasker = Tasker()
        tasker.add_sink(shop_action.ShopTaskCleanup())
        self.assertTrue(tasker.bind(resource, controller))
        params = {"BudgetShop": {"custom_action_param": {
            "operation": "begin", "mode": "大橘大利", "target_name": target,
            "budget": budget, "quantity": quantity, "max_seconds": max_seconds, "max_actions": max_actions,
        }}}
        if selected_target is not None:
            params["BudgetShop"]["attach"] = {"target_name": selected_target}
        with patch.object(shop_action, "ShopReader", reader_class), \
             patch.dict(os.environ, {"PI_USER_DATA_DIR": str(directory)}), \
             contextlib.redirect_stdout(io.StringIO()):
            job = tasker.post_task("ShopOCRTest" if readonly else "BudgetShop", params)
            deadline = time.monotonic() + 15
            stopped = False
            while not job.done:
                if time.monotonic() >= deadline:
                    tasker.post_stop().wait()
                    self.fail("模拟任务未按时停止")
                if stop_at is not None and controller.capture_count >= stop_at and not stopped:
                    tasker.post_stop().wait()
                    stopped = True
                time.sleep(0.005)
        logs = list((directory / "debug/搜牌运行").glob("*/events.jsonl"))
        events = [json.loads(line) for line in logs[0].read_text(encoding="utf-8").splitlines()] if logs else []
        self.assertFalse(shop_action.SESSIONS)
        return job.succeeded, events, directory

    def test_current_target_then_refresh_then_target_share_one_budget(self):
        page = [("巴德", 2), *OTHER_PAGE[1:]]
        controller = SimulatedShop(page, pages=[page], gold=20)
        success, events, directory = self.run_flow(controller, budget=6, quantity=2)
        self.assertTrue(success)
        self.assertEqual(len(controller.inputs), 3)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (6, 2))
        self.assertEqual(controller.gold_reads, [20])
        self.assertGreaterEqual(len(list((directory / "debug/搜牌运行").glob("*/*.png"))), 7)

    def test_dropdown_target_runs_the_existing_purchase_flow(self) -> None:
        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]])
        success, events, _ = self.run_flow(controller, target="", selected_target="巴德", budget=2)
        self.assertTrue(success)
        self.assertEqual((len(controller.inputs), events[-1]["spent"], events[-1]["bought"]), (1, 2, 1))

    def test_current_dropdown_target_wins_over_an_old_parameter(self) -> None:
        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]])
        success, events, _ = self.run_flow(controller, target="提莫", selected_target="巴德", budget=2)
        self.assertTrue(success)
        self.assertEqual(events[0]["settings"]["target_name"], "巴德")
        self.assertEqual(len(controller.inputs), 1)

    def test_unselected_placeholder_clears_an_old_target_before_capture(self) -> None:
        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]])
        success, _, _ = self.run_flow(controller, selected_target="")
        self.assertFalse(success)
        self.assertEqual((controller.inputs, controller.capture_count), ([], 0))

    def test_free_refresh_and_actual_six_gold_purchase(self):
        controller = SimulatedShop(OTHER_PAGE, fee=0, gold=6,
                                   pages=[[("巴德", 6), *OTHER_PAGE[1:]]])
        success, events, _ = self.run_flow(controller, budget=6)
        self.assertTrue(success)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (6, 1))

    def test_target_outside_budget_stops_without_refresh(self):
        controller = SimulatedShop([("巴德", 6), *OTHER_PAGE[1:]])
        success, _, _ = self.run_flow(controller, budget=2)
        self.assertTrue(success)
        self.assertEqual(controller.inputs, [])

    def test_missing_initial_gold_prevents_any_click(self):
        class MissingGoldReader(SimulatedReader):
            def read(self, image=None):
                return replace(super().read(image), gold=None)

        controller = SimulatedShop(OTHER_PAGE)
        success, _, _ = self.run_flow(controller, reader_class=MissingGoldReader)
        self.assertFalse(success)
        self.assertEqual(controller.inputs, [])

    def test_initial_gold_caps_budget_and_later_gold_is_not_read(self):
        controller = SimulatedShop([("巴德", 2), ("巴德", 2), *OTHER_PAGE[2:]], gold=2)
        success, events, _ = self.run_flow(controller, budget=20, quantity=2)
        self.assertTrue(success)
        self.assertEqual((len(controller.inputs), events[-1]["bought"]), (1, 1))
        self.assertEqual(controller.gold_reads, [2])

    def test_overlay_at_start_never_refresh(self):
        controller = SimulatedShop(OTHER_PAGE, overlay_at=1)
        success, _, _ = self.run_flow(controller)
        self.assertFalse(success)
        self.assertEqual(controller.inputs, [])

    def test_preflight_overlay_or_stale_image_never_clicks(self):
        for settings in ({"overlay_at": 2}, {"stale_at": 2}):
            controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]], **settings)
            success, _, _ = self.run_flow(controller)
            self.assertFalse(success)
            self.assertEqual(controller.inputs, [])

    def test_round_change_after_click_reserves_without_confirming_or_repeating(self):
        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]], changed_round_at=3)
        success, events, _ = self.run_flow(controller)
        self.assertTrue(success)
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (0, 0))
        self.assertEqual((events[-1]["reserved_spent"], events[-1]["uncertain_buys"]), (2, 1))

    def test_full_bench_or_unchanged_refresh_uses_only_one_click(self):
        for controller in (SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]], full_bench=True),
                           SimulatedShop(OTHER_PAGE)):
            success, events, _ = self.run_flow(controller)
            self.assertFalse(success)
            self.assertEqual(len(controller.inputs), 1)
            self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (0, 0))

    def test_delayed_purchase_is_reverified_without_another_click(self):
        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]], delay_reads=2)
        success, events, _ = self.run_flow(controller)
        self.assertTrue(success)
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual(events[-1]["bought"], 1)

    def test_cancel_before_click_removes_session(self):
        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]], pause_at=2)
        _, events, _ = self.run_flow(controller, stop_at=2)
        # Maa 5.16.1 的 post_stop 可将正在结束的任务报告为 Succeeded；检查实际无操作。
        self.assertEqual(controller.inputs, [])
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (0, 0))
        self.assertIn("取消", events[-1]["reason"])

    def test_timeout_during_preflight_prevents_click(self):
        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]], pause_at=2, pause_seconds=1.1)
        success, events, _ = self.run_flow(controller, max_seconds=1)
        self.assertFalse(success)
        self.assertEqual(controller.inputs, [])
        self.assertIn("时限", events[-1]["reason"])

    def test_invalid_target_rejected_before_capture(self):
        controller = SimulatedShop(OTHER_PAGE)
        success, _, _ = self.run_flow(controller, target="不存在的英雄")
        self.assertFalse(success)
        self.assertEqual((controller.inputs, controller.capture_count), ([], 0))

    def test_readonly_task_records_five_slots_without_input(self):
        controller = SimulatedShop([("巴德", 6), *OTHER_PAGE[1:]])
        success, _, directory = self.run_flow(controller, readonly=True)
        self.assertTrue(success)
        self.assertEqual(controller.inputs, [])
        report = json.loads(next((directory / "debug/商店识别测试").glob("*/result.json")).read_text(encoding="utf-8"))
        self.assertEqual(len(report["cards"]), 5)
        self.assertEqual(report["cards"][0]["price"], 6)


if __name__ == "__main__":
    unittest.main()
