"""在本地模拟控制器上跑真实 Pipeline；不创建 ADB 或连接游戏。"""

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import time
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))

from maa.controller import CustomController
from maa.library import Library
Library.version()  # 先固定为运行本地模拟控制器所需的 Framework 主进程模式。
from maa.agent.agent_server import AgentServer
from maa.resource import Resource
from maa.tasker import Tasker
# 此处直接向本地 Resource 注册回调，不切换到独立 AgentServer 的原生库。
with patch.object(AgentServer, "custom_action", side_effect=lambda name: lambda cls: cls), \
     patch.object(AgentServer, "custom_recognition", side_effect=lambda name: lambda cls: cls):
    import shop_action
from shop_state import ShopOffer, ShopSnapshot
from shop_vision import OCRText, ShopLayout


class SimulatedShop(CustomController):
    def __init__(self, offers, *, gold=10, fee=2, pages=(), full_bench=False, change_before_click=False,
                 reveal_after_buy=False, stage_by_capture=None, commit_delays=(), gold_by_capture=None,
                 income_by_capture=None, stage_updates=None, level_updates=None,
                 offers_by_capture=None, errors_by_capture=None):
        self.gold, self.fee = gold, fee
        self.offers = list(offers)
        self.pages = list(pages)
        self.full_bench = full_bench
        self.change_before_click = change_before_click
        self.reveal_after_buy = reveal_after_buy
        self.stage = "2-3"
        self.level = 4
        self.inputs = []
        self.frames = 0
        self.reader_captures = 0
        self.stage_by_capture = dict(stage_by_capture or {})
        self.stage_updates = dict(stage_updates or {})
        self.level_updates = dict(level_updates or {})
        self.offers_by_capture = dict(offers_by_capture or {})
        self.errors_by_capture = dict(errors_by_capture or {})
        self.stage_reads = []
        self.commit_delays = list(commit_delays)
        self.pending_click = None
        self.remaining_commit_reads = 0
        self.gold_by_capture = dict(gold_by_capture or {})
        self.income_by_capture = dict(income_by_capture or {})
        self.gold_reads = []
        self.stop_requested = False
        self.read_calls = []
        self.text_reads = []
        self.image = np.zeros((720, 1266, 3), dtype=np.uint8)
        super().__init__()

    def connect(self): return True
    def request_uuid(self): return "budget-shop-simulated-controller"
    def get_features(self): return 0
    def screencap(self):
        self.frames += 1
        return self.image.copy()

    def click(self, x, y):
        self.inputs.append((x, y))
        if self.pending_click is not None:
            return False
        delay = self.commit_delays.pop(0) if self.commit_delays else 0
        if delay is None or delay > 0:
            self.pending_click = (x, y)
            self.remaining_commit_reads = delay
            return True
        return self.commit_click(x, y)

    def settle_for_read(self):
        if self.pending_click is None or self.remaining_commit_reads is None:
            return
        if self.remaining_commit_reads > 0:
            self.remaining_commit_reads -= 1
            return
        x, y = self.pending_click
        self.pending_click = None
        if not self.commit_click(x, y):
            raise AssertionError("模拟延迟动作无法完成")

    def commit_click(self, x, y):
        if (x, y) == ShopLayout().refresh_point:
            if not self.pages:
                return False
            self.gold -= self.fee
            self.offers = list(self.pages.pop(0))
        elif not self.full_bench:
            slot = next((i for i, box in enumerate(ShopLayout().card_boxes)
                         if (x, y) == (box[0] + box[2] // 2, box[1] + box[3] // 2)), None)
            if slot is None or self.offers[slot] is None:
                return False
            self.gold -= self.offers[slot][1]
            self.offers[slot] = None
            if self.reveal_after_buy:
                self.offers[1] = ("妮蔻", 2)
        return True


class SimulatedReader:
    def __init__(self, context, layout=None, min_score=0.85, *, name_matcher=None, target_name=None):
        self.context = context
        self.layout = layout or ShopLayout()
        self.last_image = None
        self.last_reads = {}
        self.target_name = target_name
        self.read_gold = True

    def capture(self):
        ACTIVE_CONTROLLER.reader_captures += 1
        capture = ACTIVE_CONTROLLER.reader_captures
        if capture in ACTIVE_CONTROLLER.stage_updates:
            ACTIVE_CONTROLLER.stage = ACTIVE_CONTROLLER.stage_updates[capture]
        if capture in ACTIVE_CONTROLLER.level_updates:
            ACTIVE_CONTROLLER.level = ACTIVE_CONTROLLER.level_updates[capture]
        if capture in ACTIVE_CONTROLLER.offers_by_capture:
            ACTIVE_CONTROLLER.offers = list(ACTIVE_CONTROLLER.offers_by_capture[capture])
        if ACTIVE_CONTROLLER.change_before_click and ACTIVE_CONTROLLER.reader_captures >= 2:
            ACTIVE_CONTROLLER.stage = "2-5"
        self.last_image = self.context.tasker.controller.post_screencap().wait().get()
        return self.last_image

    def read_text(self, *args, **kwargs):
        ACTIVE_CONTROLLER.text_reads.append(ACTIVE_CONTROLLER.reader_captures)
        return OCRText()

    def read(self, image):
        controller = ACTIVE_CONTROLLER
        controller.read_calls.append((controller.reader_captures, len(controller.inputs)))
        controller.settle_for_read()
        controller.gold += controller.income_by_capture.pop(controller.reader_captures, 0)
        stage = controller.stage_by_capture.get(controller.reader_captures, controller.stage)
        controller.stage_reads.append((controller.reader_captures, stage, len(controller.inputs)))
        errors = list(controller.errors_by_capture.get(controller.reader_captures, ()))
        cards = []
        for slot, offer in enumerate(controller.offers):
            name, cost = offer if offer is not None else ("", None)
            checked = self.target_name is None or name == self.target_name or offer is None
            if f"unreadable_slot_{slot}" in errors:
                name, cost, checked = "", None, False
                cards.append(ShopOffer(slot, name, None, self.layout.card_boxes[slot],
                                       False, confidence=0.0, price_checked=False))
            else:
                cards.append(ShopOffer(slot, name, cost if checked else None, self.layout.card_boxes[slot],
                                       offer is None, price_checked=checked))
            self.last_reads[f"hero_{slot}"] = OCRText(name, 1.0, valid=bool(name))
        gold = None
        if self.read_gold:
            gold = controller.gold_by_capture.get(controller.reader_captures, controller.gold)
            controller.gold_reads.append((controller.reader_captures, gold))
        if stage is None:
            errors.append("unreadable_stage")
        if self.read_gold and gold is None:
            errors.append("unreadable_gold")
        return ShopSnapshot(gold, controller.level, stage, controller.fee,
                            1 if controller.fee == 0 else 0, tuple(cards), True,
                            captured_at=time.monotonic(), errors=tuple(errors))


ACTIVE_CONTROLLER = None
OTHER_PAGE = [("亚索", 2), ("提莫", 2), ("兰博", 1), ("俄洛伊", 1), ("妮蔻", 2)]


@dataclass
class SimulatedGateResult:
    ready: bool
    reason: str
    changes: list[float]


class AlwaysReadyFrameGate:
    """旧流程用例继续专注 OCR/账本；门控调度由下面的专门用例验证。"""

    def __init__(self, image, layout, kind, *, slot=None):
        self.kind, self.slot = kind, slot
        self.probes = []

    def probe(self, image, elapsed_ms):
        self.probes.append((elapsed_ms, len(ACTIVE_CONTROLLER.read_calls), len(ACTIVE_CONTROLLER.inputs)))
        return SimulatedGateResult(True, "测试画面已更新", [])


class ControlledFrameGate(AlwaysReadyFrameGate):
    def __init__(self, *args, readiness=(False, False, True), **kwargs):
        super().__init__(*args, **kwargs)
        self.readiness = list(readiness)

    def probe(self, image, elapsed_ms):
        super().probe(image, elapsed_ms)
        ready = self.readiness.pop(0) if self.readiness else True
        return SimulatedGateResult(ready, "测试画面已更新" if ready else "测试仍为旧画面", [])


class BudgetShopFlowTests(unittest.TestCase):
    def test_task_stopped_notification_flushes_queued_frames_and_removes_session(self):
        from shop_state import ShopSettings
        with TemporaryDirectory() as directory:
            session = shop_action.ShopSession(
                ShopSettings("大橘大利", "巴德", 10, 1), None, None,
                Path(directory) / "events.jsonl", frozenset({"巴德"}),
            )
            task_id = 12345
            shop_action.SESSIONS[task_id] = session
            path = session.frame(np.zeros((24, 40, 3), dtype=np.uint8), "取消前")
            shop_action.ShopTaskCleanup().on_raw_notification(None, "Tasker.Task.Failed", {"task_id": task_id})
            self.assertTrue(Path(path).is_file())
            self.assertNotIn(task_id, shop_action.SESSIONS)

    def run_flow(self, controller, *, target="巴德", budget=20, quantity=1, selected_name=None,
                 gate_factory=AlwaysReadyFrameGate, stop_after_captures=None):
        global ACTIVE_CONTROLLER
        ACTIVE_CONTROLLER = controller
        directory = ROOT / "debug" / "budget-shop-flow-tests" / self._testMethodName / str(time.time_ns())
        directory.mkdir(parents=True, exist_ok=True)
        Tasker.set_log_dir(directory / "maafw")
        resource = Resource()
        self.assertTrue(resource.post_bundle(ROOT / "assets/resource").wait().succeeded)
        self.assertTrue(resource.register_custom_action("budget_shop", shop_action.BudgetShopAction()))
        self.assertTrue(resource.register_custom_recognition("budget_shop_branch", shop_action.BudgetShopBranch()))
        self.assertTrue(controller.post_connection().wait().succeeded)
        tasker = Tasker()
        self.assertTrue(tasker.bind(resource, controller))
        params = {"BudgetShop": {"custom_action_param": {
            "operation": "begin", "mode": "大橘大利", "target_name": target,
            "budget": budget, "quantity": quantity,
        }}}
        if selected_name is not None:
            params["BudgetShop"]["attach"] = {"target_name": selected_name}
        with patch.object(shop_action, "ShopReader", SimulatedReader), \
             patch.object(shop_action, "ShopFrameGate", gate_factory, create=True), \
             patch.object(shop_action, "selection_overlay", return_value=False), \
             patch.dict(os.environ, {"PI_USER_DATA_DIR": str(directory)}):
            job = tasker.post_task("BudgetShop", params)
            deadline = time.monotonic() + 20
            stopped = False
            while not job.done:
                if time.monotonic() > deadline:
                    tasker.post_stop().wait()
                    self.fail("模拟任务未按时停止")
                if stop_after_captures is not None and controller.reader_captures >= stop_after_captures and not stopped:
                    tasker.post_stop().wait()
                    stopped = True
                    controller.stop_requested = True
                time.sleep(0.02)
            succeeded = job.succeeded
        # 原生任务取消不一定走 finish/failed 节点，仍需等后台截图写完。
        shop_action.close_sessions()
        events = []
        logs = sorted((directory / "debug/搜牌运行").glob("*/events.jsonl"))
        if logs:
            events = [json.loads(line) for line in logs[-1].read_text(encoding="utf-8").splitlines()]
            screenshots = [Path(e["screenshot"]) for e in events if "screenshot" in e]
            self.assertTrue(screenshots)
            self.assertTrue(all(path.is_file() for path in screenshots))
        shop_action.SESSIONS.clear()
        return succeeded, events

    def test_frame_gate_waits_for_update_before_any_verification_ocr(self):
        gates = []

        def gate_factory(*args, **kwargs):
            gate = ControlledFrameGate(*args, **kwargs)
            gates.append(gate)
            return gate

        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]])
        succeeded, events = self.run_flow(controller, gate_factory=gate_factory)
        self.assertTrue(succeeded)
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual(len(gates), 1)
        self.assertEqual(gates[0].kind, "buy")
        self.assertEqual(gates[0].slot, 0)
        self.assertEqual(controller.reader_captures, 5)
        self.assertEqual(controller.read_calls, [(1, 0), (2, 0), (5, 1)])
        self.assertEqual(controller.text_reads, [1, 2, 5])
        self.assertEqual([reads for _, reads, _ in gates[0].probes], [2, 2, 2])
        self.assertEqual([inputs for _, _, inputs in gates[0].probes], [1, 1, 1])
        waits = [event for event in events if event["event"] == "等待商店画面"]
        self.assertEqual(len(waits), 2)
        self.assertTrue(all(Path(event["screenshot"]).is_file() for event in waits))
        self.assertEqual(sum(event["event"] == "核验" for event in events), 1)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (2, 1))

    def test_frame_wait_does_not_consume_stage_or_animation_retries(self):
        gates = []

        def gate_factory(*args, **kwargs):
            gate = ControlledFrameGate(*args, **kwargs)
            gates.append(gate)
            return gate

        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]], commit_delays=[3])
        succeeded, events = self.run_flow(controller, gate_factory=gate_factory)
        self.assertTrue(succeeded)
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual(sum(event["event"] == "等待商店画面" for event in events), 2)
        self.assertEqual([event["retry"] for event in events if event["event"] == "等待商店更新"], [1, 2, 3])
        self.assertFalse(any(event["event"] == "回合识别重试" for event in events))
        self.assertEqual(sum(event["event"] == "核验" for event in events), 4)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (2, 1))

    def test_frame_gate_is_reset_for_refresh_and_following_purchase(self):
        gates = []

        def gate_factory(*args, **kwargs):
            gate = ControlledFrameGate(*args, readiness=(False, True), **kwargs)
            gates.append(gate)
            return gate

        controller = SimulatedShop(OTHER_PAGE, pages=[[("巴德", 2), *OTHER_PAGE[1:]]])
        succeeded, events = self.run_flow(controller, budget=4, gate_factory=gate_factory)
        self.assertTrue(succeeded)
        self.assertEqual([gate.kind for gate in gates], ["refresh", "buy"])
        self.assertEqual([len(gate.probes) for gate in gates], [2, 2])
        self.assertEqual(len(controller.inputs), 2)
        self.assertEqual(sum(event["event"] == "等待商店画面" for event in events), 2)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (4, 1))

    def test_real_frame_gate_timeout_still_runs_bounded_full_verification(self):
        from shop_frame_gate import ShopFrameGate

        controller = SimulatedShop(OTHER_PAGE, pages=[[("巴德", 2), *OTHER_PAGE[1:]]], commit_delays=[None])
        succeeded, events = self.run_flow(controller, budget=4, gate_factory=ShopFrameGate)
        self.assertFalse(succeeded)
        self.assertEqual(len(controller.inputs), 1)
        waits = [event for event in events if event["event"] == "等待商店画面"]
        self.assertTrue(waits)
        self.assertEqual(len(controller.read_calls), 6)
        self.assertEqual(sum(event["event"] == "核验" for event in events), 4)
        self.assertEqual([event["retry"] for event in events if event["event"] == "等待商店更新"], [1, 2, 3])
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (0, 0))
        self.assertIn("未确认", events[-1]["summary"])

    def test_single_newer_round_read_after_frame_wait_does_not_reserve_a_purchase(self):
        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]], stage_by_capture={5: "2-5"})
        succeeded, events = self.run_flow(controller, gate_factory=ControlledFrameGate)
        self.assertTrue(succeeded)
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual(controller.read_calls, [(1, 0), (2, 0), (5, 1), (6, 1)])
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (2, 1))
        self.assertEqual((events[-1]["reserved_spent"], events[-1]["uncertain_buys"]), (0, 0))

    def test_stop_during_frame_wait_does_not_start_verification_or_click_again(self):
        class NotReadyFrameGate(AlwaysReadyFrameGate):
            def probe(self, image, elapsed_ms):
                return SimulatedGateResult(False, "测试等待期间取消", [])

        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]])
        succeeded, events = self.run_flow(controller, gate_factory=NotReadyFrameGate, stop_after_captures=3)
        self.assertTrue(controller.stop_requested)
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual(controller.read_calls, [(1, 0), (2, 0)])
        self.assertFalse(any(event["event"] == "核验" for event in events))
        self.assertTrue(any(event["event"] == "等待商店画面" for event in events))

    def test_frame_gate_wait_uses_an_explicit_short_pipeline_node(self):
        pipeline = json.loads((ROOT / "assets/resource/pipeline/budget_shop.json").read_text(encoding="utf-8"))
        node = pipeline["WaitForBudgetShopFrame"]
        self.assertEqual(node["action"], "DoNothing")
        self.assertEqual(node["post_delay"], 75)
        self.assertEqual(node["next"], ["VerifyBudgetShopPending"])

    def test_buy_current_page_then_refresh_and_buy_with_one_shared_budget(self):
        page = [("巴德", 2), *OTHER_PAGE[1:]]
        controller = SimulatedShop(page, pages=[page], gold=10)
        succeeded, events = self.run_flow(controller, budget=6, quantity=2)
        self.assertTrue(succeeded)
        self.assertEqual(len(controller.inputs), 3)
        self.assertEqual(controller.gold, 4)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (6, 2))

    def test_background_screenshot_failure_prevents_a_successful_finish(self):
        from shop_frame_writer import ShopFrameWriter
        original_close = ShopFrameWriter.close

        def fail_after_writing(writer):
            original_close(writer)
            raise OSError("test screenshot disk error")

        controller = SimulatedShop([("巴德", 6), *OTHER_PAGE[1:]])
        with patch.object(ShopFrameWriter, "close", autospec=True, side_effect=fail_after_writing):
            succeeded, events = self.run_flow(controller, budget=1)
        self.assertFalse(succeeded)
        self.assertEqual(controller.inputs, [])
        self.assertIn("test screenshot disk error", events[-1]["reason"])
        self.assertEqual(shop_action.SESSIONS, {})

    def test_free_refresh_and_two_star_actual_price(self):
        controller = SimulatedShop(OTHER_PAGE, fee=0, gold=6,
                                   pages=[[("巴德", 6), *OTHER_PAGE[1:]]])
        succeeded, events = self.run_flow(controller, budget=6)
        self.assertTrue(succeeded)
        self.assertEqual(len(controller.inputs), 2)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (6, 1))

    def test_initial_gold_must_be_read_before_any_click(self):
        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]], gold_by_capture={1: None})
        succeeded, events = self.run_flow(controller)
        self.assertFalse(succeeded)
        self.assertEqual(controller.inputs, [])
        self.assertEqual(controller.reader_captures, 1)
        self.assertEqual(controller.gold_reads, [(1, None)])
        self.assertIn("金币", events[-1]["reason"])
        self.assertIsNone(events[-1]["initial_gold"])
        self.assertIsNone(events[-1]["available_gold"])

    def test_unlock_mask_after_start_does_not_interrupt_buy_refresh_buy(self):
        page = [("巴德", 2), *OTHER_PAGE[1:]]
        controller = SimulatedShop(page, pages=[page], gold=10,
                                   gold_by_capture=dict.fromkeys(range(2, 8)))
        succeeded, events = self.run_flow(controller, budget=6, quantity=2)
        self.assertTrue(succeeded)
        self.assertEqual(len(controller.inputs), 3)
        self.assertEqual(controller.gold_reads, [(1, 10)])
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (6, 2))
        self.assertEqual((events[-1]["initial_gold"], events[-1]["available_gold"]), (10, 4))
        observations = [event["snapshot"] for event in events if event["event"] == "观察"]
        self.assertEqual(observations[0]["gold"], 10)
        self.assertTrue(all(snapshot["gold"] is None for snapshot in observations[1:]))
        self.assertTrue(all("unreadable_gold" not in snapshot["errors"] for snapshot in observations[1:]))

    def test_round_retry_preserves_gold_read_before_unlock_mask(self):
        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]],
                                   stage_by_capture={1: None}, gold_by_capture={2: None, 3: None, 4: None})
        succeeded, events = self.run_flow(controller)
        self.assertTrue(succeeded)
        self.assertEqual(controller.gold_reads, [(1, 10)])
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (2, 1))
        self.assertEqual((events[-1]["initial_gold"], events[-1]["available_gold"]), (10, 8))

    def test_initial_gold_caps_purchases_even_when_budget_is_higher(self):
        controller = SimulatedShop([("巴德", 2), ("巴德", 2), *OTHER_PAGE[2:]], gold=3)
        succeeded, events = self.run_flow(controller, budget=20, quantity=2)
        self.assertTrue(succeeded)
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual(controller.gold_reads, [(1, 3)])
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (2, 1))
        self.assertEqual((events[-1]["initial_gold"], events[-1]["available_gold"]), (3, 1))
        self.assertIn("金币不足", events[-1]["reason"])

    def test_initial_gold_caps_refresh_then_purchase_with_one_balance(self):
        controller = SimulatedShop(OTHER_PAGE, gold=3, pages=[[("巴德", 2), *OTHER_PAGE[1:]]])
        succeeded, events = self.run_flow(controller, budget=20)
        self.assertTrue(succeeded)
        self.assertEqual(controller.inputs, [ShopLayout().refresh_point])
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (2, 0))
        self.assertEqual((events[-1]["initial_gold"], events[-1]["available_gold"]), (3, 1))

    def test_income_during_task_does_not_expand_initial_gold_allowance(self):
        controller = SimulatedShop([("巴德", 2), ("巴德", 2), *OTHER_PAGE[2:]], gold=2,
                                   income_by_capture={2: 10})
        succeeded, events = self.run_flow(controller, budget=20, quantity=2)
        self.assertTrue(succeeded)
        self.assertEqual(controller.gold, 10)
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual(controller.gold_reads, [(1, 2)])
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (2, 1))
        self.assertEqual((events[-1]["initial_gold"], events[-1]["available_gold"]), (2, 0))

    def test_zero_initial_gold_can_buy_explicit_zero_price(self):
        controller = SimulatedShop([("巴德", 0), *OTHER_PAGE[1:]], gold=0)
        succeeded, events = self.run_flow(controller, budget=0)
        self.assertTrue(succeeded)
        self.assertEqual(controller.gold_reads, [(1, 0)])
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (0, 1))
        self.assertEqual((events[-1]["initial_gold"], events[-1]["available_gold"]), (0, 0))

    def test_verified_shop_is_reused_with_a_fresh_preflight_for_every_action(self):
        page = [("巴德", 2), *OTHER_PAGE[1:]]
        controller = SimulatedShop(page, pages=[page], gold=10)
        succeeded, events = self.run_flow(controller, budget=6, quantity=2)
        self.assertTrue(succeeded)
        self.assertEqual(len(controller.inputs), 3)
        # 首次读取一次，每次操作仍各有点击前复核和点击后核验；没有多余整帧读取。
        self.assertEqual(controller.reader_captures, 1 + 2 * len(controller.inputs))
        self.assertEqual([inputs for _, _, inputs in controller.stage_reads], [0, 0, 1, 1, 2, 2, 3])
        self.assertEqual(len([event for event in events if event["event"] == "观察"]), 4)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (6, 2))

    def test_reused_verified_shop_replans_next_purchase_after_natural_round_refresh(self):
        controller = SimulatedShop([("巴德", 2), ("巴德", 2), *OTHER_PAGE[2:]],
                                   stage_updates={4: "2-4"},
                                   offers_by_capture={4: [("巴德", 2), *OTHER_PAGE[1:]]})
        succeeded, events = self.run_flow(controller, quantity=2)
        self.assertTrue(succeeded)
        self.assertEqual(controller.stage_reads[3:5], [(4, "2-4", 1), (5, "2-4", 1)])
        self.assertEqual(len(controller.inputs), 2)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (4, 2))
        self.assertEqual(events[-1]["reserved_spent"], 0)
        self.assertEqual(controller.gold_reads, [(1, 10)])

    def test_budget_too_small_does_not_refresh_away_visible_target(self):
        controller = SimulatedShop([("巴德", 6), *OTHER_PAGE[1:]])
        succeeded, events = self.run_flow(controller, budget=5)
        self.assertTrue(succeeded)
        self.assertEqual(controller.inputs, [])
        self.assertIn("预算不足", events[-1]["reason"])

    def test_full_bench_stops_after_one_unconfirmed_purchase(self):
        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]], full_bench=True)
        succeeded, events = self.run_flow(controller)
        self.assertFalse(succeeded)
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (0, 0))
        self.assertTrue(list((ROOT / "debug/budget-shop-flow-tests" / self._testMethodName).rglob("*_无法识别.png")))

    def test_auto_round_change_during_preflight_reobserves_before_click(self):
        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]], change_before_click=True)
        succeeded, events = self.run_flow(controller)
        self.assertTrue(succeeded)
        self.assertEqual(controller.stage_reads[:3], [(1, "2-3", 0), (2, "2-5", 0), (3, "2-5", 0)])
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (2, 1))
        self.assertEqual(events[-1]["reserved_spent"], 0)

    def test_natural_refresh_before_click_is_free_and_buys_the_new_page_target(self):
        controller = SimulatedShop(OTHER_PAGE, stage_updates={2: "2-4"}, level_updates={2: 5},
                                   offers_by_capture={2: [("巴德", 2), *OTHER_PAGE[1:]]})
        succeeded, events = self.run_flow(controller, budget=2)
        self.assertTrue(succeeded)
        self.assertEqual(controller.stage_reads[:3], [(1, "2-3", 0), (2, "2-4", 0), (3, "2-4", 0)])
        self.assertEqual(len(controller.inputs), 1)
        self.assertNotEqual(controller.inputs[0], ShopLayout().refresh_point)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (2, 1))
        self.assertEqual((events[-1]["reserved_spent"], events[-1]["uncertain_buys"]), (0, 0))
        self.assertEqual(controller.gold_reads, [(1, 10)])

    def test_transient_unknown_slot_before_click_is_reobserved_without_stale_input(self):
        controller = SimulatedShop(OTHER_PAGE, pages=[[("巴德", 2), *OTHER_PAGE[1:]]],
                                   errors_by_capture={2: ("unreadable_slot_4",)})
        succeeded, events = self.run_flow(controller, budget=4)
        self.assertTrue(succeeded)
        self.assertEqual(controller.read_calls[:3], [(1, 0), (2, 0), (3, 0)])
        self.assertEqual(len(controller.inputs), 2)
        self.assertEqual(controller.inputs[0], ShopLayout().refresh_point)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (4, 1))
        self.assertEqual(events[-1]["reserved_spent"], 0)

    def test_persistent_unknown_preflight_has_a_bounded_independent_retry_count(self):
        controller = SimulatedShop(OTHER_PAGE, pages=[[("巴德", 2), *OTHER_PAGE[1:]]],
                                   errors_by_capture={capture: ("unreadable_slot_4",) for capture in (2, 4, 6, 8)})
        succeeded, events = self.run_flow(controller, budget=4)
        self.assertFalse(succeeded)
        self.assertEqual(controller.inputs, [])
        self.assertEqual(controller.reader_captures, 8)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"], events[-1]["reserved_spent"]), (0, 0, 0))

    def test_pending_refresh_crossing_round_reserves_once_and_continues_on_the_new_page(self):
        new_page = [("巴德", 2), *OTHER_PAGE[1:]]
        controller = SimulatedShop(OTHER_PAGE, pages=[OTHER_PAGE],
                                   stage_updates={3: "2-4"}, offers_by_capture={3: new_page})
        succeeded, events = self.run_flow(controller, budget=4)
        self.assertTrue(succeeded)
        self.assertEqual(controller.stage_reads[2:4], [(3, "2-4", 1), (4, "2-4", 1)])
        self.assertEqual(len(controller.inputs), 2)
        self.assertEqual(controller.inputs[0], ShopLayout().refresh_point)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (2, 1))
        self.assertEqual((events[-1]["reserved_spent"], events[-1]["uncertain_buys"]), (2, 0))
        self.assertEqual(max(event["reserved_spent"] for event in events), 2)
        self.assertEqual(events[-1]["available_gold"], 6)
        self.assertIn("待核对", events[-1]["summary"])

    def test_round_confirmation_requires_two_matching_round_and_level_reads(self):
        controller = SimulatedShop(OTHER_PAGE, pages=[OTHER_PAGE],
                                   stage_updates={3: "2-4"}, level_updates={3: 5, 4: 6},
                                   offers_by_capture={3: [("巴德", 2), *OTHER_PAGE[1:]]})
        succeeded, events = self.run_flow(controller, budget=4)
        self.assertTrue(succeeded)
        self.assertEqual([inputs for capture, _, inputs in controller.stage_reads if capture in (3, 4, 5)], [1, 1, 1])
        self.assertEqual(len(controller.inputs), 2)
        self.assertGreaterEqual(controller.reader_captures, 8)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"], events[-1]["reserved_spent"]), (2, 1, 2))

    def test_missing_round_interrupts_the_two_consecutive_new_round_observations(self):
        new_page = [("巴德", 2), *OTHER_PAGE[1:]]
        controller = SimulatedShop(OTHER_PAGE, pages=[new_page], stage_updates={3: "2-4"},
                                   stage_by_capture={4: None}, offers_by_capture={3: new_page})
        succeeded, events = self.run_flow(controller, budget=4)
        self.assertTrue(succeeded)
        reserved_at = next(index for index, event in enumerate(events)
                           if event["event"] == "跨回合动作待核对")
        observed = [event["snapshot"]["stage"] for event in events[:reserved_at]
                    if event["event"] == "观察"]
        self.assertEqual(observed, ["2-3", "2-4", None, "2-4", "2-4"])
        self.assertEqual(len(controller.inputs), 2)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"], events[-1]["reserved_spent"]), (2, 1, 2))

    def test_new_round_does_not_reset_budget_or_initial_gold_after_reservation(self):
        controller = SimulatedShop(OTHER_PAGE, pages=[OTHER_PAGE],
                                   stage_updates={3: "2-4"}, income_by_capture={3: 20},
                                   offers_by_capture={3: [("巴德", 2), *OTHER_PAGE[1:]]})
        succeeded, events = self.run_flow(controller, budget=2)
        self.assertTrue(succeeded)
        self.assertEqual(controller.inputs, [ShopLayout().refresh_point])
        self.assertEqual(controller.gold_reads, [(1, 10)])
        self.assertEqual((events[-1]["spent"], events[-1]["bought"], events[-1]["reserved_spent"]), (0, 0, 2))
        self.assertEqual((events[-1]["initial_gold"], events[-1]["available_gold"]), (10, 8))
        self.assertIn("预算", events[-1]["reason"])

    def test_pending_purchase_crossing_round_never_claims_or_buys_more_than_requested(self):
        page = [("巴德", 2), ("巴德", 2), *OTHER_PAGE[2:]]
        controller = SimulatedShop(page, stage_updates={3: "2-4"}, offers_by_capture={3: page})
        succeeded, events = self.run_flow(controller, budget=10, quantity=2)
        self.assertTrue(succeeded)
        self.assertEqual(len(controller.inputs), 2)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (2, 1))
        self.assertEqual((events[-1]["reserved_spent"], events[-1]["uncertain_buys"]), (2, 1))
        self.assertEqual(events[-1]["bought"] + events[-1]["uncertain_buys"], 2)
        self.assertEqual(events[-1]["available_gold"], 6)
        self.assertIn("待核对", events[-1]["summary"])

    def test_glowing_card_name_failure_during_refresh_recovers_without_a_second_refresh(self):
        controller = SimulatedShop(OTHER_PAGE, pages=[[("巴德", 2), *OTHER_PAGE[1:]]],
                                   errors_by_capture={3: ("unreadable_slot_4",)})
        succeeded, events = self.run_flow(controller, budget=4)
        self.assertTrue(succeeded)
        self.assertEqual(controller.read_calls[2:4], [(3, 1), (4, 1)])
        self.assertEqual(len(controller.inputs), 2)
        self.assertEqual(controller.inputs[0], ShopLayout().refresh_point)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"], events[-1]["reserved_spent"]), (4, 1, 0))
        self.assertFalse(any(event["event"] == "停止异常" for event in events))

    def test_persistently_unreadable_new_shop_stops_after_four_reads_without_more_inputs(self):
        controller = SimulatedShop(OTHER_PAGE, pages=[[("巴德", 2), *OTHER_PAGE[1:]]],
                                   errors_by_capture={capture: ("unreadable_slot_4",) for capture in range(3, 7)})
        succeeded, events = self.run_flow(controller, budget=4)
        self.assertFalse(succeeded)
        self.assertEqual(controller.inputs, [ShopLayout().refresh_point])
        self.assertEqual(controller.reader_captures, 6)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"], events[-1]["reserved_spent"]), (0, 0, 0))

    def test_missing_round_recovers_before_first_purchase(self):
        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]], stage_by_capture={1: None})
        succeeded, events = self.run_flow(controller)
        self.assertTrue(succeeded)
        self.assertEqual(controller.stage_reads[:2], [(1, None, 0), (2, "2-3", 0)])
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (2, 1))

    def test_missing_round_stops_after_initial_read_and_three_retries(self):
        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]],
                                   stage_by_capture=dict.fromkeys(range(1, 5)))
        succeeded, events = self.run_flow(controller)
        self.assertFalse(succeeded)
        self.assertEqual(controller.reader_captures, 4)
        self.assertEqual(controller.inputs, [])
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (0, 0))
        self.assertIn("回合", events[-1]["reason"])

    def test_missing_round_during_preflight_reobserves_without_clicking_stale_result(self):
        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]], stage_by_capture={2: None})
        succeeded, events = self.run_flow(controller)
        self.assertTrue(succeeded)
        self.assertEqual(controller.stage_reads[:3], [(1, "2-3", 0), (2, None, 0), (3, "2-3", 0)])
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (2, 1))

    def test_persistent_missing_round_during_preflight_has_separate_bounded_retries(self):
        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]],
                                   stage_by_capture=dict.fromkeys((2, 4, 6, 8)))
        succeeded, events = self.run_flow(controller)
        self.assertFalse(succeeded)
        self.assertEqual(controller.reader_captures, 8)
        self.assertEqual(controller.inputs, [])
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (0, 0))

    def test_missing_round_after_purchase_retries_verification_without_second_click(self):
        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]], stage_by_capture={3: None})
        succeeded, events = self.run_flow(controller)
        self.assertTrue(succeeded)
        self.assertEqual(controller.stage_reads[-2:], [(3, None, 1), (4, "2-3", 1)])
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (2, 1))
        self.assertEqual(len([event for event in events if event["event"] == "核验"]), 1)

    def test_missing_round_after_purchase_stops_without_reusing_previous_round(self):
        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]],
                                   stage_by_capture=dict.fromkeys(range(3, 7)))
        succeeded, events = self.run_flow(controller)
        self.assertFalse(succeeded)
        self.assertEqual(controller.reader_captures, 6)
        self.assertEqual(controller.stage_reads[-4:], [(index, None, 1) for index in range(3, 7)])
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (0, 0))
        self.assertIn("未确认", events[-1]["summary"])

    def test_missing_round_after_refresh_retries_same_action_verification(self):
        controller = SimulatedShop(OTHER_PAGE, pages=[[("巴德", 2), *OTHER_PAGE[1:]]],
                                   stage_by_capture={3: None})
        succeeded, events = self.run_flow(controller, budget=4)
        self.assertTrue(succeeded)
        self.assertEqual(controller.stage_reads[2:4], [(3, None, 1), (4, "2-3", 1)])
        self.assertEqual(len(controller.inputs), 2)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (4, 1))
        self.assertEqual(len([event for event in events if event["event"] == "核验"]), 2)

    def test_recovered_new_round_after_purchase_reserves_without_claiming_a_purchase(self):
        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]],
                                   stage_by_capture={3: None}, stage_updates={4: "2-4"},
                                   offers_by_capture={4: [("巴德", 2), *OTHER_PAGE[1:]]})
        succeeded, events = self.run_flow(controller)
        self.assertTrue(succeeded)
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (0, 0))
        self.assertEqual((events[-1]["reserved_spent"], events[-1]["uncertain_buys"]), (2, 1))
        self.assertIn("待核对", events[-1]["summary"])

    def test_successful_round_read_resets_retry_limit_for_next_purchase(self):
        controller = SimulatedShop([("巴德", 2), ("巴德", 2), *OTHER_PAGE[2:]],
                                   stage_by_capture=dict.fromkeys((1, 2, 3, 7, 8, 9, 10)))
        succeeded, events = self.run_flow(controller, quantity=2)
        self.assertTrue(succeeded)
        self.assertEqual(controller.reader_captures, 13)
        self.assertEqual(len(controller.inputs), 2)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (4, 2))

    def test_round_retry_waits_are_explicit_pipeline_nodes(self):
        pipeline = json.loads((ROOT / "assets/resource/pipeline/budget_shop.json").read_text(encoding="utf-8"))
        expected = {
            "WaitForBudgetShopStage": ["BudgetShopRead"],
            "WaitForBudgetShopVerificationStage": ["VerifyBudgetShopPending"],
        }
        for name, next_nodes in expected.items():
            with self.subTest(node=name):
                node = pipeline[name]
                self.assertEqual(node["action"], "DoNothing")
                self.assertEqual(node["post_delay"], 300)
                self.assertEqual(node["next"], next_nodes)

    def test_resync_and_round_confirmation_have_explicit_short_wait_nodes(self):
        pipeline = json.loads((ROOT / "assets/resource/pipeline/budget_shop.json").read_text(encoding="utf-8"))
        expected = {
            "WaitForBudgetShopResync": ("resync", ["BudgetShopRead"]),
            "WaitForBudgetShopRound": ("round_transition", ["VerifyBudgetShopPending"]),
        }
        for name, (branch, next_nodes) in expected.items():
            with self.subTest(node=name):
                node = pipeline[name]
                self.assertEqual(node["action"], "DoNothing")
                self.assertEqual(node["custom_recognition_param"]["branch"], branch)
                self.assertEqual(node["post_delay"], 150)
                self.assertEqual(node["next"], next_nodes)

    def test_delayed_purchase_rechecks_without_clicking_or_counting_twice(self):
        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]], commit_delays=[1])
        succeeded, events = self.run_flow(controller)
        self.assertTrue(succeeded)
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual(controller.reader_captures, 4)
        self.assertEqual(controller.stage_reads[-2:], [(3, "2-3", 1), (4, "2-3", 1)])
        verifications = [event["result"] for event in events if event["event"] == "核验"]
        self.assertEqual([result["confirmed"] for result in verifications], [False, True])
        self.assertTrue(verifications[0]["retryable"])
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (2, 1))

    def test_delayed_refresh_rechecks_before_buying_the_new_page(self):
        controller = SimulatedShop(OTHER_PAGE, pages=[[("巴德", 2), *OTHER_PAGE[1:]]],
                                   commit_delays=[1])
        succeeded, events = self.run_flow(controller, budget=4)
        self.assertTrue(succeeded)
        self.assertEqual(len(controller.inputs), 2)
        self.assertEqual(controller.inputs[0], ShopLayout().refresh_point)
        self.assertEqual(controller.stage_reads[2:4], [(3, "2-3", 1), (4, "2-3", 1)])
        self.assertEqual(len([event for event in events if event["event"] == "等待商店更新"]), 1)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (4, 1))

    def test_unchanged_purchase_stops_after_four_verifications_with_one_click(self):
        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]], commit_delays=[None])
        succeeded, events = self.run_flow(controller)
        self.assertFalse(succeeded)
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual(controller.reader_captures, 6)
        self.assertEqual(len([event for event in events if event["event"] == "核验"]), 4)
        self.assertEqual(len([event for event in events if event["event"] == "等待商店更新"]), 3)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (0, 0))
        self.assertIn("未确认", events[-1]["summary"])

    def test_later_gold_ocr_values_are_not_used_to_confirm_purchase(self):
        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]], gold_by_capture={2: 999, 3: 9})
        succeeded, events = self.run_flow(controller)
        self.assertTrue(succeeded)
        self.assertEqual(controller.gold_reads, [(1, 10)])
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (2, 1))

    def test_lower_round_is_not_treated_as_a_new_round_or_confirmed_purchase(self):
        controller = SimulatedShop([("巴德", 2), *OTHER_PAGE[1:]], stage_updates={3: "2-2"})
        succeeded, events = self.run_flow(controller)
        self.assertFalse(succeeded)
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (0, 0))
        self.assertEqual((events[-1]["reserved_spent"], events[-1]["uncertain_buys"]), (0, 0))
        self.assertIn("回合", events[-1]["reason"])

    def test_unchanged_refresh_stops_without_sending_another_refresh_click(self):
        controller = SimulatedShop(OTHER_PAGE, pages=[[("巴德", 2), *OTHER_PAGE[1:]]],
                                   commit_delays=[None])
        succeeded, events = self.run_flow(controller, budget=4)
        self.assertFalse(succeeded)
        self.assertEqual(controller.inputs, [ShopLayout().refresh_point])
        self.assertEqual(controller.reader_captures, 6)
        self.assertEqual(len([event for event in events if event["event"] == "核验"]), 4)
        self.assertEqual(len([event for event in events if event["event"] == "等待商店更新"]), 3)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (0, 0))

    def test_each_action_gets_its_own_three_animation_retries(self):
        controller = SimulatedShop([("巴德", 2), ("巴德", 2), *OTHER_PAGE[2:]],
                                   commit_delays=[3, 3])
        succeeded, events = self.run_flow(controller, budget=4, quantity=2)
        self.assertTrue(succeeded)
        self.assertEqual(len(controller.inputs), 2)
        self.assertEqual(controller.reader_captures, 11)
        retries = [event["retry"] for event in events if event["event"] == "等待商店更新"]
        self.assertEqual(retries, [1, 2, 3, 1, 2, 3])
        confirmed = [event for event in events if event["event"] == "核验" and event["result"]["confirmed"]]
        self.assertEqual(len(confirmed), 2)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (4, 2))

    def test_animation_wait_is_explicit_and_shorter_than_previous_fixed_wait(self):
        pipeline = json.loads((ROOT / "assets/resource/pipeline/budget_shop.json").read_text(encoding="utf-8"))
        for name in ("WaitForBudgetShopPurchase", "WaitForBudgetShopRefresh", "WaitForBudgetShopAnimation"):
            with self.subTest(node=name):
                self.assertEqual(pipeline[name]["action"], "DoNothing")
                self.assertEqual(pipeline[name]["post_delay"], 150)
        self.assertEqual(pipeline["WaitForBudgetShopAnimation"]["next"], ["VerifyBudgetShopPending"])

    def test_unknown_name_is_not_refreshed(self):
        controller = SimulatedShop([("误识别名字", 2), *OTHER_PAGE[1:]])
        succeeded, _ = self.run_flow(controller)
        self.assertFalse(succeeded)
        self.assertEqual(controller.inputs, [])

    def test_bad_target_rejected_before_capture_or_click(self):
        controller = SimulatedShop(OTHER_PAGE)
        succeeded, _ = self.run_flow(controller, target="巴得")
        self.assertFalse(succeeded)
        self.assertEqual(controller.inputs, [])
        self.assertEqual(controller.frames, 0)

    def test_sample_first_read_during_verification_is_saved_before_finish(self):
        controller = SimulatedShop([("巴德", 2), ("误识别名字", 2), *OTHER_PAGE[2:]],
                                   reveal_after_buy=True)
        succeeded, events = self.run_flow(controller)
        self.assertTrue(succeeded)
        self.assertTrue(any(e.get("event") == "保存待核对样本" and e.get("name") == "妮蔻"
                            for e in events))

    def test_dropdown_name_uses_same_budget_and_actual_two_star_price(self):
        controller = SimulatedShop([("巴德", 6), *OTHER_PAGE[1:]], gold=6)
        succeeded, events = self.run_flow(controller, target="", selected_name="巴德", budget=6)
        self.assertTrue(succeeded)
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (6, 1))

    def test_unselected_name_stops_before_capture_or_click(self):
        controller = SimulatedShop(OTHER_PAGE)
        succeeded, _ = self.run_flow(controller, target="", selected_name="")
        self.assertFalse(succeeded)
        self.assertEqual(controller.inputs, [])
        self.assertEqual(controller.frames, 0)

    def test_explicit_cli_name_overrides_unused_dropdown_setting(self):
        controller = SimulatedShop(OTHER_PAGE)
        succeeded, events = self.run_flow(controller, target="亚索", selected_name="巴德", budget=2)
        self.assertTrue(succeeded)
        self.assertEqual(len(controller.inputs), 1)
        self.assertEqual((events[-1]["spent"], events[-1]["bought"]), (2, 1))


if __name__ == "__main__":
    unittest.main()
