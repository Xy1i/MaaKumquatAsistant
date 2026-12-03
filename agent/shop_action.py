"""定额搜牌的 Pipeline 回调；每个节点只观察、决策或执行一个动作。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time
from typing import Any

import numpy as np

from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction
from maa.custom_recognition import CustomRecognition
from maa.tasker import TaskerEventSink

from sample_store import SampleStore
from shop_overlay import selection_overlay
from shop_state import ShopDecision, ShopLedger, ShopSettings, ShopSnapshot, normalize_name
from shop_vision import ShopLayout, ShopReader
from shop_name_matcher import CatalogueNameMatcher
from shop_frame_writer import ShopFrameWriter
from shop_frame_gate import ShopFrameGate


STAGE_RETRY_LIMIT = 3
SETTLE_RETRY_LIMIT = 3


@dataclass
class Candidate:
    category: str
    name: str | None
    roi: tuple[int, int, int, int]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ShopSession:
    settings: ShopSettings
    reader: ShopReader
    store: SampleStore
    log_path: Path
    known_heroes: frozenset[str]
    game_version: str | None = None
    started_at: float = field(default_factory=time.monotonic)
    ledger: ShopLedger = field(init=False)
    snapshot: ShopSnapshot | None = None
    before: ShopSnapshot | None = None
    decision: ShopDecision | None = None
    panel: str | None = None
    candidates: list[Candidate] = field(default_factory=list)
    route: str = ""
    reason: str = ""
    saved_samples: int = 0
    frame_count: int = 0
    stage_retries: dict[str, int] = field(default_factory=dict)
    settle_retries: int = 0
    frame_writer: ShopFrameWriter = field(default_factory=ShopFrameWriter)
    frame_gate: ShopFrameGate | None = None
    clicked_at: float = 0.0
    observation_retries: dict[str, int] = field(default_factory=dict)
    round_candidate: tuple[str, int] | None = None
    round_waits: int = 0

    def __post_init__(self) -> None:
        self.ledger = ShopLedger(self.settings)

    def event(self, event: str, **details: Any) -> None:
        record = {
            "time": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "spent": self.ledger.spent,
            "bought": self.ledger.bought,
            "initial_gold": self.ledger.initial_gold,
            "available_gold": self.ledger.available_gold,
            "reserved_spent": self.ledger.reserved_spent,
            "uncertain_buys": self.ledger.uncertain_buys,
            **details,
        }
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps(record, ensure_ascii=False), flush=True)

    def frame(self, image: np.ndarray, label: str, *, failed: bool = False) -> str:
        self.frame_count += 1
        suffix = "_无法识别" if failed else ""
        path = self.log_path.parent / f"{self.frame_count:04d}_{label}{suffix}.png"
        return self.frame_writer.submit(image, path)


SESSIONS: dict[int, ShopSession] = {}
FAILURES: dict[int, str] = {}


def discard_expired_sessions() -> None:
    now = time.monotonic()
    for task_id, session in list(SESSIONS.items()):
        if now - session.started_at > session.settings.max_seconds + 5:
            try:
                session.frame_writer.close()
            except OSError as error:
                print(f"过期搜牌任务的截图保存失败：{error}", flush=True)
            finally:
                SESSIONS.pop(task_id, None)
                FAILURES.pop(task_id, None)
    # 参数错误发生在创建会话之前；取消后这些简短消息也不无限保留。
    while len(FAILURES) > 64:
        FAILURES.pop(next(iter(FAILURES)))


def close_sessions() -> None:
    """Agent 退出时也等取消任务的完整截图写完，不静默丢掉队列。"""
    for task_id, session in list(SESSIONS.items()):
        try:
            session.frame_writer.close()
        except OSError as error:
            print(f"搜牌任务的截图保存失败：{error}", flush=True)
        finally:
            SESSIONS.pop(task_id, None)
            FAILURES.pop(task_id, None)


class ShopTaskCleanup(TaskerEventSink):
    def on_raw_notification(self, tasker, msg: str, details: dict[str, Any]) -> None:
        if msg not in {"Tasker.Task.Succeeded", "Tasker.Task.Failed", "Tasker.Task.Stopped"}:
            return
        task_id = details.get("task_id")
        session = SESSIONS.pop(task_id, None)
        if session is None:
            return
        try:
            session.frame_writer.close()
            session.event("任务结束清理", reason="任务已结束或取消，排队截图已写完")
        except OSError as error:
            print(f"结束搜牌任务时截图保存失败：{error}", flush=True)
        finally:
            FAILURES.pop(task_id, None)


def resource_directory() -> Path:
    project = Path(__file__).resolve().parents[1]
    resource = project / "assets" / "resource"
    if not resource.is_dir():
        resource = project / "resource"
    return resource


def hero_names(mode: str) -> frozenset[str]:
    resource = resource_directory()
    path = resource / "catalogue" / f"{mode}_英雄.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        names = frozenset(normalize_name(row["名称"]) for row in csv.DictReader(stream))
    if not names or "" in names:
        raise ValueError("当前模式的英雄资料表为空或名称不完整")
    return names


def validate_names(snapshot: ShopSnapshot, known: frozenset[str]) -> ShopSnapshot:
    cards, errors = [], list(snapshot.errors)
    for card in snapshot.cards:
        if card.name and normalize_name(card.name) not in known:
            cards.append(replace(card, name="", empty=False))
            error = f"unreadable_slot_{card.slot}"
            if error not in errors:
                errors.append(error)
        else:
            cards.append(card)
    return replace(snapshot, cards=tuple(cards), errors=tuple(errors))


def card_panel(reader: ShopReader, image: np.ndarray) -> tuple[str | None, list[Candidate]]:
    """先识别选卡遮罩，避免在强化选择画面点击底下的商店。

    强化标题和三个候选区域取自仓库历史 1266×720 截图。
    时间卡片只有在标题明确显示其名称时才归入时间卡牌。
    """
    header = reader.read_text(
        image, reader.layout.scale_rect((500, 46, 267, 30), image), only_rec=True,
    )
    text = normalize_name(header.text) if header.valid else ""
    category = None
    if "海克斯" in text or "强化符文" in text or ("选择" in text and "强化" in text):
        category = "海克斯"
    elif "时间卡片" in text or "时间卡牌" in text:
        category = "时间卡牌"
    if category is None and not selection_overlay(image):
        return None, []
    panel = category or "未确认的选卡遮罩"
    if category is None:
        return panel, []
    candidates = []
    for index in range(3):
        title_roi = reader.layout.scale_rect((238 + index * 299, 295, 195, 31), image)
        title = reader.read_text(image, title_roi)
        candidates.append(Candidate(
            category,
            normalize_name(title.text) if category is not None and title.valid else None,
            reader.layout.scale_rect((211 + index * 299, 142, 251, 345), image),
            {"slot": index, "header": asdict(header), "title": asdict(title)},
        ))
    return panel, candidates


def observe(session: ShopSession, image: np.ndarray | None = None) -> None:
    started = time.monotonic()
    if image is None:
        image = session.reader.capture()
    captured = time.monotonic()
    session.panel, candidates = card_panel(session.reader, image)
    panel_read = time.monotonic()
    session.snapshot = None
    if session.panel is None:
        session.snapshot = validate_names(session.reader.read(image), session.known_heroes)
        if session.snapshot.is_open:
            if session.ledger.initialize_gold(session.snapshot.gold):
                session.event("记录启动金币")
            # 解锁提示会遮住金币；记住初始值后，余额只按已确认的实际费用扣账。
            session.reader.read_gold = False
            candidates = [Candidate(
                "英雄", card.name or None, card.box,
                {"slot": card.slot, "offer": asdict(card), "ocr": asdict(session.reader.last_reads[f"hero_{card.slot}"]),
                 "name_match": getattr(session.reader, "last_name_matches", {}).get(card.slot)},
            ) for card in session.snapshot.cards if not card.empty]
    shop_read = time.monotonic()
    session.candidates = [candidate for candidate in candidates
                          if not session.store.has_seen(session.settings.mode, candidate.category, candidate.name)]
    screenshot = session.frame(image, "观察")
    session.event(
        "观察", panel=session.panel,
        snapshot=asdict(session.snapshot) if session.snapshot is not None else None,
        new_samples=len(session.candidates),
        screenshot=screenshot,
        name_matches=getattr(session.reader, "last_name_matches", {}),
        timings_ms={"capture": round((captured - started) * 1000, 1),
                    "panel": round((panel_read - captured) * 1000, 1),
                    "shop": round((shop_read - panel_read) * 1000, 1),
                    "save": round((time.monotonic() - shop_read) * 1000, 1)},
        ocr_stats=getattr(session.reader, "last_ocr_stats", {}),
        price_slots=getattr(session.reader, "last_price_slots", []),
    )


def capture_candidates(session: ShopSession, *, failure: bool = False) -> None:
    image = session.reader.last_image
    if image is None:
        return
    candidates = list(session.candidates)
    if failure:
        session.event("失败画面", reason=session.reason,
                      screenshot=session.frame(image, "停止", failed=True))
    for candidate in candidates:
        saved = session.store.capture(
            image, candidate.roi, session.settings.mode, candidate.category, candidate.name,
            {"source": "MuMu / Maa OCR", "game_version": session.game_version,
             "task": "定额搜牌购买", "failure": failure, **candidate.metadata},
        )
        if saved is not None:
            session.saved_samples += 1
            session.event("保存待核对样本", path=str(saved), category=candidate.category, name=candidate.name)
    session.candidates.clear()


def summary(session: ShopSession) -> str:
    pending = "最近一次操作结果未确认，以上仅记录已确认结果。" if session.before is not None else ""
    reserved = (f"另预留 {session.ledger.reserved_spent} 金币待核对。"
                if session.ledger.reserved_spent else "")
    uncertain = (f"另有 {session.ledger.uncertain_buys} 张购买结果待核对，已计入数量上限。"
                 if session.ledger.uncertain_buys else "")
    return (f"{session.reason}；确认买入 {session.ledger.bought}/{session.settings.quantity} 张"
            f"{session.settings.target_name}，确认支出 {session.ledger.spent}/{session.settings.budget} 金币，"
            f"新增样本 {session.saved_samples} 份。{pending}{reserved}{uncertain}")


def set_focus(context: Any, node: str, event: str, message: str) -> None:
    context.override_pipeline({node: {"focus": {event: message}}})


def prepare_finish_focus(context: Any, session: ShopSession) -> None:
    # 必须在进入终结节点之前覆盖；当前节点执行中改 focus 不影响已读取的通知配置。
    if session.route == "done":
        set_focus(context, "BudgetShopDone", "Node.Action.Succeeded", summary(session))
    elif session.route == "failed":
        set_focus(context, "BudgetShopFailed", "Node.Action.Failed", summary(session))


@AgentServer.custom_recognition("budget_shop_branch")
class BudgetShopBranch(CustomRecognition):
    def analyze(self, context: Any, argv: CustomRecognition.AnalyzeArg):
        session = SESSIONS.get(argv.task_detail.task_id)
        branch = json.loads(argv.custom_recognition_param or "{}").get("branch")
        hit = session is not None and (
            bool(session.candidates) if branch == "samples" else session.route == branch
        )
        return CustomRecognition.AnalyzeResult(box=(0, 0, 1, 1) if hit else None, detail={"branch": branch})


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
            if session is not None:
                # Maa Context 只在当前回调中有效，不能复用上一个节点的原生句柄。
                session.reader.context = context
                if operation not in {"capture_failure", "finish", "failed"}:
                    session.frame_writer.check()
            if operation == "begin":
                discard_expired_sessions()
                FAILURES.pop(task_id, None)
                if params.get("preview"):
                    raise ValueError("只读测试请运行独立的商店识别测试任务")
                settings_params = dict(params)
                if settings_params.get("target_name") in (None, ""):
                    node = context.get_node_data(argv.node_name) or {}
                    settings_params["target_name"] = node.get("attach", {}).get("target_name", "")
                settings = ShopSettings.from_mapping(settings_params)
                known = hero_names(settings.mode)
                if settings.target_name not in known:
                    raise ValueError("目标不在当前模式的英雄名单中，请核对完整正式名称")
                layout = ShopLayout.from_mapping(params.get("layout"))
                root = Path(os.environ.get("PI_USER_DATA_DIR") or Path(__file__).resolve().parents[1])
                run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + f"_{task_id}"
                log_dir = root / "debug" / "搜牌运行" / run_id
                log_dir.mkdir(parents=True, exist_ok=True)
                log_path = log_dir / "events.jsonl"
                session = ShopSession(
                    settings, ShopReader(context, layout, name_matcher=CatalogueNameMatcher(resource_directory(), settings.mode),
                                         target_name=settings.target_name),
                    SampleStore(root / "debug" / "待核对样本"), log_path,
                    known_heroes=known, game_version=params.get("game_version"),
                )
                SESSIONS[task_id] = session
                session.event("开始", settings=asdict(settings))
                return True
            if session is None:
                if operation == "capture_failure":
                    return True
                if operation == "failed":
                    message = FAILURES.pop(task_id, "搜牌会话不存在，请从任务入口重新开始")
                    set_focus(context, "BudgetShopFailed", "Node.Action.Failed", message)
                    return False
                raise ValueError("搜牌会话不存在，请从任务入口重新开始")
            if operation == "read":
                observe(session)
            elif operation == "capture":
                capture_candidates(session)
            elif operation == "capture_failure":
                try:
                    capture_candidates(session, failure=True)
                    session.frame_writer.close()
                except Exception as error:
                    session.reason += f"；保存失败画面时出错：{error}"
                    print(session.reason, flush=True)
                session.route = "failed"
            elif operation == "evaluate":
                self.evaluate(session)
            elif operation in {"buy", "refresh"}:
                self.click(context, session, operation)
            elif operation == "verify":
                self.verify(session)
            elif operation in {"finish", "failed"}:
                succeeded = operation == "finish"
                if succeeded:
                    # 写盘失败交给现有失败分支处理；会话保留至失败节点完成清理。
                    session.frame_writer.close()
                else:
                    try:
                        session.frame_writer.close()
                    except OSError as error:
                        if str(error) not in session.reason:
                            session.reason += f"；{error}"
                message = summary(session)
                try:
                    session.event("结束", success=succeeded, reason=session.reason, summary=message)
                    return succeeded
                finally:
                    SESSIONS.pop(task_id, None)
                    FAILURES.pop(task_id, None)
            else:
                raise ValueError(f"未知搜牌操作：{operation}")
            prepare_finish_focus(context, session)
            return True
        except Exception as error:
            FAILURES[task_id] = str(error)
            if session is not None:
                session.reason = str(error)
                session.route = "failed"
                prepare_finish_focus(context, session)
                try:
                    session.event("停止异常", reason=session.reason)
                except OSError:
                    pass
            else:
                set_focus(context, "BudgetShopFailed", "Node.Action.Failed", str(error))
            print(f"搜牌任务停止：{error}", flush=True)
            return False

    @staticmethod
    def retry_missing_stage(session: ShopSession, snapshot: ShopSnapshot, *, phase: str) -> bool:
        if snapshot.stage is not None:
            session.stage_retries.pop(phase, None)
            return False
        if not snapshot.is_open:
            return False
        if time.monotonic() - session.started_at >= session.settings.max_seconds:
            raise ValueError("达到运行时限，停止回合识别重试")
        retries = session.stage_retries.get(phase, 0)
        if retries >= STAGE_RETRY_LIMIT:
            raise ValueError(f"回合识别失败，已重试 {STAGE_RETRY_LIMIT} 次，停止搜牌")
        session.stage_retries[phase] = retries + 1
        session.route = "retry_stage_verify" if phase == "verify" else "retry_stage_read"
        session.reason = f"回合暂未读清，等待后重试（{retries + 1}/{STAGE_RETRY_LIMIT}）"
        if phase != "verify":
            session.decision = None
        details = {"phase": phase, "retry": retries + 1, "limit": STAGE_RETRY_LIMIT,
                   "snapshot": asdict(snapshot)}
        if phase == "preflight":
            details["screenshot"] = session.frame(session.reader.last_image, "点击前回合", failed=True)
        session.event("回合识别重试", **details)
        return True

    @staticmethod
    def transient_observation(snapshot: ShopSnapshot | None) -> bool:
        if snapshot is None or not isinstance(snapshot.errors, (tuple, list)):
            return False
        allowed = {"unreadable_gold", "unreadable_level", "unreadable_stage", "unreadable_refresh_cost"}
        if any(not isinstance(error, str) or
               (error not in allowed and not re.fullmatch(r"unreadable_slot_[0-4]", error))
               for error in snapshot.errors):
            return False
        return snapshot.is_open is False or bool(snapshot.errors)

    @staticmethod
    def clear_pending(session: ShopSession) -> None:
        session.before = None
        session.decision = None
        session.frame_gate = None
        session.clicked_at = 0.0
        session.round_candidate = None
        session.round_waits = 0
        session.settle_retries = 0

    @staticmethod
    def resync(session: ShopSession, reason: str, *, retry_phase: str | None = None) -> None:
        if retry_phase is not None:
            retries = session.observation_retries.get(retry_phase, 0)
            if retries >= 3:
                raise ValueError("商店信息仍无法读清，已重新观察 3 次，停止搜牌")
            session.observation_retries[retry_phase] = retries + 1
        else:
            session.observation_retries.clear()
        BudgetShopAction.clear_pending(session)
        session.route, session.reason = "resync", reason
        session.event("重新观察商店", reason=reason, retry_phase=retry_phase,
                      observation_retries=dict(session.observation_retries),
                      snapshot=asdict(session.snapshot) if session.snapshot is not None else None,
                      screenshot=session.frame(session.reader.last_image, "重新观察"))

    @staticmethod
    def round_identity(snapshot: ShopSnapshot | None) -> tuple[str, int] | None:
        if (snapshot is None or snapshot.is_open is not True or not isinstance(snapshot.stage, str)
                or not re.fullmatch(r"[1-9][0-9]?-[1-9][0-9]?", snapshot.stage)
                or isinstance(snapshot.level, bool) or not isinstance(snapshot.level, int)
                or not 1 <= snapshot.level <= 20):
            return None
        return snapshot.stage, snapshot.level

    @staticmethod
    def handle_round_transition(session: ShopSession) -> bool:
        old = BudgetShopAction.round_identity(session.before)
        new = BudgetShopAction.round_identity(session.snapshot)
        if old is None or new is None:
            session.round_candidate = None
            return False
        if old == new:
            session.round_candidate = None
            session.round_waits = 0
            return False
        old_tick = tuple(map(int, old[0].split("-")))
        new_tick = tuple(map(int, new[0].split("-")))
        if new_tick >= old_tick and session.round_candidate == new:
            decision = session.decision
            reserved = session.ledger.reserve_unconfirmed(session.before, decision)
            session.event("跨回合动作待核对", from_stage=old[0], to_stage=new[0],
                          from_level=old[1], to_level=new[1], operation=decision.kind,
                          price=decision.price, reserved=reserved)
            BudgetShopAction.resync(session, "回合或等级已变化，旧操作已单独预留，重新观察新商店")
            return True
        if session.round_waits >= 3:
            raise ValueError("回合信息连续变化，等待 3 次后仍无法稳定确认")
        session.round_waits += 1
        # 更早的回合只能是暂时不确定的观察，不能据此预留或确认操作。
        session.round_candidate = new if new_tick >= old_tick else None
        session.route = "round_transition"
        session.reason = "回合或等级正在变化，等待后再次确认，暂不计为购买或刷新成功"
        session.event("等待回合稳定", previous=old, observed=new, retry=session.round_waits)
        return True

    @staticmethod
    def evaluate(session: ShopSession) -> None:
        if session.panel:
            session.route = "done"
            session.reason = f"遇到{session.panel}选择界面，样本已检查保存，请完成选择后再运行搜牌"
        elif time.monotonic() - session.started_at >= session.settings.max_seconds:
            session.route, session.reason = "done", "达到本次运行时限"
        elif session.snapshot is None:
            session.route, session.reason = "failed", "未读取到商店画面"
        elif BudgetShopAction.retry_missing_stage(session, session.snapshot, phase="read"):
            pass
        else:
            session.decision = session.ledger.decide(session.snapshot)
            if session.decision.kind == "blocked" and BudgetShopAction.transient_observation(session.snapshot):
                BudgetShopAction.resync(session, "商店信息暂未读清，等待后重新观察", retry_phase="read")
                return
            if session.decision.kind != "blocked":
                session.observation_retries.pop("read", None)
            session.route = {"stop": "done", "blocked": "failed"}.get(session.decision.kind, session.decision.kind)
            session.reason = session.decision.reason
        session.event("决策", route=session.route, reason=session.reason)

    @staticmethod
    def click(context: Any, session: ShopSession, kind: str) -> None:
        if context.tasker.stopping:
            raise ValueError("任务已停止，未执行新的点击")
        if session.snapshot is None or session.decision is None or session.decision.kind != kind:
            raise ValueError("操作与当前决策不一致")
        if time.monotonic() - session.started_at >= session.settings.max_seconds:
            raise ValueError("达到运行时限，未执行新的点击")
        planned = session.snapshot
        image = session.reader.capture()
        panel, candidates = card_panel(session.reader, image)
        if panel:
            session.panel, session.candidates = panel, candidates
            session.snapshot = None
            BudgetShopAction.resync(session, f"点击前出现{panel}界面，未执行点击，重新观察")
            return
        fresh = validate_names(session.reader.read(image), session.known_heroes)
        if getattr(session.reader, "last_name_matches", {}):
            session.event("点击前名称比对", name_matches=session.reader.last_name_matches)
        if BudgetShopAction.retry_missing_stage(session, fresh, phase="preflight"):
            return
        current = session.ledger.decide(fresh)
        if current.kind == "blocked" and BudgetShopAction.transient_observation(fresh):
            session.snapshot = fresh
            BudgetShopAction.resync(session, "点击前商店信息暂未读清，未执行点击", retry_phase="preflight")
            return
        if (fresh.level, fresh.stage, fresh.refresh_cost) != (
            planned.level, planned.stage, planned.refresh_cost
        ) or not fresh.same_shop(planned) or current != session.decision:
            session.snapshot = fresh
            BudgetShopAction.resync(session, "点击前商店、回合或等级已变化，未执行旧点击，重新决策")
            return
        session.observation_retries.pop("preflight", None)
        if time.monotonic() - session.started_at >= session.settings.max_seconds:
            raise ValueError("达到本次运行时限，未执行新的点击")
        if time.monotonic() - fresh.captured_at > 2:
            raise ValueError("点击前截图超过2秒，停止以免使用过期商店画面")
        if context.tasker.stopping:
            raise ValueError("任务已停止，未执行新的点击")
        session.before = fresh
        session.settle_retries = 0
        session.round_candidate = None
        session.round_waits = 0
        if kind == "buy":
            offer = next(card for card in fresh.cards if card.slot == current.slot)
            x, y = offer.center
        else:
            x, y = session.reader.layout.refresh_center(image)
        job = context.tasker.controller.post_click(x, y).wait()
        if not job.succeeded:
            raise ValueError("控制器未确认点击成功，停止以避免重复操作")
        session.clicked_at = time.monotonic()
        session.frame_gate = ShopFrameGate(image, session.reader.layout, kind, slot=current.slot)
        session.event("已点击待核验", kind=kind, decision=asdict(current), position=[x, y],
                      screenshot=session.frame(image, "点击前"))

    @staticmethod
    def verify(session: ShopSession) -> None:
        if session.before is None or session.decision is None:
            raise ValueError("缺少待核验的购买或刷新")
        if time.monotonic() - session.started_at >= session.settings.max_seconds:
            raise ValueError("达到运行时限，停止等待商店更新")
        capture_started = time.perf_counter()
        image = session.reader.capture()
        captured = time.perf_counter()
        if session.frame_gate is not None:
            elapsed_ms = (time.monotonic() - session.clicked_at) * 1000
            probe = session.frame_gate.probe(image, elapsed_ms)
            timings = {"capture": round((captured - capture_started) * 1000, 1),
                       "probe": round((time.perf_counter() - captured) * 1000, 1)}
            if not probe.ready:
                session.route = "await_frame"
                session.reason = "商店画面尚未更新，先等待，不运行完整识别"
                session.event("等待商店画面", elapsed_ms=round(elapsed_ms, 1), probe=asdict(probe),
                              timings_ms=timings,
                              screenshot=session.frame(image, "等待画面"))
                return
            session.event("商店画面探测", elapsed_ms=round(elapsed_ms, 1), probe=asdict(probe), timings_ms=timings)
        # 探测与完整识别使用同一帧，避免检测完新画面又截到另一帧。
        observe(session, image=image)
        if session.panel or session.snapshot is None:
            if session.panel:
                session.ledger.reserve_unconfirmed(session.before, session.decision)
                BudgetShopAction.clear_pending(session)
                session.route, session.reason = "done", f"出现{session.panel}界面，旧操作待核对，请完成选择后再运行"
                return
            raise ValueError("操作后离开商店，无法确认结果")
        if BudgetShopAction.round_identity(session.snapshot) is None:
            session.round_candidate = None
        if BudgetShopAction.retry_missing_stage(session, session.snapshot, phase="verify"):
            return
        if BudgetShopAction.handle_round_transition(session):
            return
        result = session.ledger.verify_and_commit(session.before, session.snapshot, session.decision)
        if (not result.confirmed and BudgetShopAction.transient_observation(session.snapshot)
                and BudgetShopAction.round_identity(session.snapshot) in
                (None, BudgetShopAction.round_identity(session.before))):
            result = replace(result, retryable=True)
        session.event("核验", result=asdict(result))
        if not result.confirmed:
            if result.retryable and session.settle_retries < SETTLE_RETRY_LIMIT:
                if time.monotonic() - session.started_at >= session.settings.max_seconds:
                    raise ValueError("达到运行时限，操作结果仍未确认")
                session.settle_retries += 1
                session.route = "settling"
                session.reason = "商店画面尚未更新，等待后重新核验"
                session.event("等待商店更新", retry=session.settle_retries, limit=SETTLE_RETRY_LIMIT)
                return
            raise ValueError(result.reason)
        BudgetShopAction.clear_pending(session)
        # 本次 observe 已读取操作后的完整商店，下一轮直接据此决策；
        # click 仍会重新截图复核，不再额外 Read 同一页商店。
        finished = session.ledger.bought + session.ledger.uncertain_buys >= session.settings.quantity
        session.route = "done" if finished else "continue"
        session.reason = (session.ledger.decide(session.snapshot).reason if finished else result.reason)
