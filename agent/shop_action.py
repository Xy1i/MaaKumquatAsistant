"""基础搜牌回调：读商店、决策、单次点击、核验和停止。"""

from dataclasses import asdict, dataclass, replace
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any

import cv2

from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction
from maa.custom_recognition import CustomRecognition
from maa.tasker import TaskerEventSink

from shop_state import ShopDecision, ShopLedger, ShopSettings, ShopSnapshot, normalize_name
from shop_vision import ShopLayout, ShopReader
from shop_name_matcher import CatalogueNameMatcher


VERIFY_RETRIES = 3


def shop_resource_dir() -> Path:
    project = Path(__file__).resolve().parents[1]
    resource = project / "assets/resource"
    return resource if resource.is_dir() else project / "resource"


def hero_names(mode: str) -> frozenset[str]:
    resource = shop_resource_dir()
    with (resource / "catalogue" / f"{mode}_英雄.csv").open(encoding="utf-8-sig", newline="") as stream:
        names = frozenset(normalize_name(row["名称"]) for row in csv.DictReader(stream))
    if not names or "" in names:
        raise ValueError("英雄资料表为空或名称不完整")
    return names


def validate_names(snapshot: ShopSnapshot, known: frozenset[str]) -> ShopSnapshot:
    errors = list(snapshot.errors)
    for card in snapshot.cards:
        if card.name and normalize_name(card.name) not in known:
            errors.append(f"unreadable_slot_{card.slot}")
    return replace(snapshot, errors=tuple(dict.fromkeys(errors)))


@dataclass
class ShopSession:
    settings: ShopSettings
    reader: ShopReader
    ledger: ShopLedger
    known: frozenset[str]
    log_dir: Path
    started_at: float
    snapshot: ShopSnapshot | None = None
    before: ShopSnapshot | None = None
    decision: ShopDecision | None = None
    initial_round: tuple[str, int] | None = None
    route: str = ""
    reason: str = ""
    verify_retries: int = 0
    frame_count: int = 0

    def frame(self, image: Any, label: str) -> str:
        self.frame_count += 1
        path = self.log_dir / f"{self.frame_count:04d}_{label}.png"
        success, encoded = cv2.imencode(".png", image)
        if not success:
            raise OSError("完整截图编码失败")
        encoded.tofile(path)
        return str(path)

    def event(self, event: str, **details: Any) -> None:
        record = {"time": datetime.now(timezone.utc).isoformat(), "event": event,
                  "spent": self.ledger.spent, "bought": self.ledger.bought,
                  "initial_gold": self.ledger.initial_gold, "available_gold": self.ledger.available_gold,
                  **details}
        with (self.log_dir / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps(record, ensure_ascii=False), flush=True)


SESSIONS: dict[int, ShopSession] = {}
FAILURES: dict[int, str] = {}


class ShopTaskCleanup(TaskerEventSink):
    def on_raw_notification(self, tasker, msg: str, details: dict[str, Any]) -> None:
        if msg in {"Tasker.Task.Succeeded", "Tasker.Task.Failed", "Tasker.Task.Stopped"}:
            task_id = details.get("task_id")
            SESSIONS.pop(task_id, None)
            FAILURES.pop(task_id, None)


def _focus(context: Any, node: str, event: str, message: str) -> None:
    context.override_pipeline({node: {"focus": {event: message}}})


def _summary(session: ShopSession) -> str:
    pending = "；最近一次点击结果未确认，不再继续操作" if session.before is not None else ""
    return (f"{session.reason}；确认买入 {session.ledger.bought}/{session.settings.quantity} 张"
            f"{session.settings.target_name}，确认支出 {session.ledger.spent}/{session.settings.budget} 金币{pending}")


def _check_running(context: Any, session: ShopSession) -> None:
    if context.tasker.stopping:
        raise ValueError("任务已取消")
    if time.monotonic() - session.started_at >= session.settings.max_seconds:
        raise ValueError("已达到运行时限")


def _observe(session: ShopSession, label: str) -> ShopSnapshot:
    image = session.reader.capture()
    snapshot = validate_names(session.reader.read(image), session.known)
    if snapshot.errors or not snapshot.is_open:
        label += "_无法识别"
    session.event("观察", snapshot=asdict(snapshot), screenshot=session.frame(image, label),
                  name_matches=getattr(session.reader, "last_name_matches", {}))
    if snapshot.is_open and session.ledger.initial_gold is None:
        session.ledger.initialize_gold(snapshot.gold)
        session.reader.read_gold = False
    current_round = (snapshot.stage, snapshot.level)
    if session.initial_round is not None and current_round != session.initial_round:
        raise ValueError("回合或等级发生变化，本次搜牌停止")
    if snapshot.is_open and snapshot.stage is not None and snapshot.level is not None:
        session.initial_round = current_round
    return snapshot


@AgentServer.custom_recognition("budget_shop_branch")
class BudgetShopBranch(CustomRecognition):
    def analyze(self, context: Any, argv: CustomRecognition.AnalyzeArg):
        session = SESSIONS.get(argv.task_detail.task_id)
        branch = json.loads(argv.custom_recognition_param or "{}").get("branch")
        hit = session is not None and session.route == branch
        return CustomRecognition.AnalyzeResult(box=(0, 0, 1, 1), detail={"branch": branch}) if hit else None


@AgentServer.custom_action("budget_shop")
class BudgetShopAction(CustomAction):
    def run(self, context: Any, argv: CustomAction.RunArg) -> bool:
        task_id = argv.task_detail.task_id
        session = SESSIONS.get(task_id)
        try:
            params = json.loads(argv.custom_action_param or "{}")
            if not isinstance(params, dict):
                raise ValueError("搜牌参数必须是对象")
            operation = params.get("operation")
            if operation == "inspect":
                return self.inspect(context, params)
            if operation == "begin":
                # 已取消任务不再持有旧会话；正常任务由结束通知清理。
                now = time.monotonic()
                for old_id, old in list(SESSIONS.items()):
                    if now - old.started_at >= old.settings.max_seconds:
                        SESSIONS.pop(old_id, None)
                settings_params = dict(params)
                node = context.get_node_data(argv.node_name) or {}
                attach = node.get("attach", {})
                if isinstance(attach, dict) and "target_name" in attach:
                    # UI 的当前选择优先；空占位项也要覆盖旧目标。
                    settings_params["target_name"] = attach["target_name"]
                settings = ShopSettings.from_mapping(settings_params)
                known = hero_names(settings.mode)
                if settings.target_name not in known:
                    raise ValueError("目标不在当前模式的英雄名单中")
                reader = ShopReader(context, ShopLayout.from_mapping(params.get("layout")),
                                    name_matcher=CatalogueNameMatcher(shop_resource_dir(), settings.mode))
                root = Path(os.environ.get("PI_USER_DATA_DIR") or Path(__file__).resolve().parents[1])
                run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + f"_{task_id}"
                log_dir = root / "debug/搜牌运行" / run_id
                log_dir.mkdir(parents=True, exist_ok=True)
                session = ShopSession(settings, reader, ShopLedger(settings), known, log_dir, now)
                SESSIONS[task_id] = session
                FAILURES.pop(task_id, None)
                session.event("开始", settings=asdict(settings))
                return True
            if operation == "failed":
                message = _summary(session) if session is not None else FAILURES.get(task_id, "搜牌启动失败")
                _focus(context, "BudgetShopFailed", "Node.Action.Failed", message)
                SESSIONS.pop(task_id, None)
                FAILURES.pop(task_id, None)
                return False
            if session is None:
                raise ValueError("请从任务入口启动搜牌")
            session.reader.context = context
            if operation == "finish":
                session.event("结束", summary=_summary(session))
                SESSIONS.pop(task_id, None)
                return True
            _check_running(context, session)
            if operation == "read":
                session.snapshot = _observe(session, "读取商店")
            elif operation == "evaluate":
                if session.snapshot is None:
                    raise ValueError("没有商店观察结果")
                session.decision = session.ledger.decide(session.snapshot)
                session.reason = session.decision.reason
                if session.decision.kind == "blocked":
                    raise ValueError(session.reason)
                session.route = "done" if session.decision.kind == "stop" else session.decision.kind
                session.event("决策", decision=asdict(session.decision))
                if session.route == "done":
                    _focus(context, "BudgetShopDone", "Node.Action.Succeeded", _summary(session))
            elif operation in {"buy", "refresh"}:
                self.click(context, session, operation)
            elif operation == "verify":
                self.verify(context, session)
            else:
                raise ValueError(f"未知搜牌操作：{operation}")
            return True
        except Exception as error:
            FAILURES[task_id] = str(error)
            if session is not None:
                session.reason = str(error)
                try:
                    session.event("停止", reason=session.reason, summary=_summary(session))
                except OSError:
                    pass
            _focus(context, "BudgetShopFailed", "Node.Action.Failed", str(error))
            print(f"搜牌停止：{error}", flush=True)
            return False

    @staticmethod
    def inspect(context: Any, params: dict[str, Any]) -> bool:
        mode = params.get("mode", "大橘大利")
        if mode != "大橘大利":
            raise ValueError("当前仅支持大橘大利")
        reader = ShopReader(context, name_matcher=CatalogueNameMatcher(shop_resource_dir(), mode))
        snapshot = validate_names(reader.read(), hero_names(mode))
        root = Path(os.environ.get("PI_USER_DATA_DIR") or Path(__file__).resolve().parents[1])
        directory = root / "debug/商店识别测试" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        directory.mkdir(parents=True, exist_ok=True)
        success, image = cv2.imencode(".png", reader.last_image)
        if not success:
            raise OSError("完整截图编码失败")
        image.tofile(directory / "商店.png")
        result = {**asdict(snapshot), "name_matches": getattr(reader, "last_name_matches", {})}
        (directory / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        offers = "；".join(f"第{card.slot + 1}槽：{'空槽' if card.empty else card.name or '无法识别'} / {card.price if card.price is not None else '?'}"
                          for card in snapshot.cards)
        message = f"金币 {snapshot.gold}，等级 {snapshot.level}，回合 {snapshot.stage}；{offers}"
        print(message, flush=True)
        _focus(context, "ShopOCRDone", "Node.Action.Succeeded", message)
        return True

    @staticmethod
    def click(context: Any, session: ShopSession, kind: str) -> None:
        if session.snapshot is None or session.decision is None or session.decision.kind != kind:
            raise ValueError("点击与当前决策不一致")
        planned = session.snapshot
        fresh = _observe(session, "点击前复核")
        current = session.ledger.decide(fresh)
        if (not fresh.same_shop(planned) or (fresh.level, fresh.stage, fresh.refresh_cost) !=
                (planned.level, planned.stage, planned.refresh_cost) or current != session.decision):
            raise ValueError("点击前商店信息或决策变化，停止旧点击")
        if time.monotonic() - fresh.captured_at > 2:
            raise ValueError("点击前截图超过两秒")
        _check_running(context, session)
        session.before = fresh
        session.verify_retries = 0
        if kind == "buy":
            point = next(card.center for card in fresh.cards if card.slot == current.slot)
        else:
            point = session.reader.layout.refresh_center(session.reader.last_image)
        job = context.tasker.controller.post_click(*point).wait()
        if not job.succeeded:
            raise ValueError("控制器未确认点击成功，停止以避免重复点击")
        session.event("已点击待核验", decision=asdict(current), point=point)

    @staticmethod
    def verify(context: Any, session: ShopSession) -> None:
        if session.before is None or session.decision is None:
            raise ValueError("没有待核验动作")
        after = _observe(session, "点击后核验")
        result = session.ledger.verify_and_commit(session.before, after, session.decision)
        session.event("核验", result=asdict(result))
        if not result.confirmed:
            if result.retryable and session.verify_retries < VERIFY_RETRIES:
                session.verify_retries += 1
                session.route = "settling"
                return
            raise ValueError(result.reason)
        session.snapshot = after
        session.before = None
        session.decision = None
        if session.ledger.bought >= session.settings.quantity:
            session.route, session.reason = "done", "已达到购买数量"
            _focus(context, "BudgetShopDone", "Node.Action.Succeeded", _summary(session))
        else:
            session.route = "continue"


AgentServer.add_tasker_sink(ShopTaskCleanup())
