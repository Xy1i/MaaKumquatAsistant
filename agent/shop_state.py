"""搜牌任务的参数、观察值和支出账本；本模块不操作模拟器。"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
import unicodedata
from typing import Mapping


Rect = tuple[int, int, int, int]


def normalize_name(text: str) -> str:
    """只统一宽窄字符和空白，不猜别名、不做近似匹配。"""
    return "".join(unicodedata.normalize("NFKC", text).split()).replace("\u200b", "")


def parse_integer(text: str, *, minimum: int = 0, maximum: int = 9999) -> int | None:
    if not isinstance(text, str):
        return None
    normalized = unicodedata.normalize("NFKC", text).strip()
    if not re.fullmatch(r"[0-9]+", normalized):
        return None
    value = int(normalized)
    return value if minimum <= value <= maximum else None


def _parameter_integer(value: object, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{name}必须是整数")
    parsed = parse_integer(str(value), minimum=minimum, maximum=maximum)
    if parsed is None:
        raise ValueError(f"{name}必须在{minimum}到{maximum}之间")
    return parsed


@dataclass(frozen=True)
class ShopSettings:
    mode: str
    target_name: str
    budget: int
    quantity: int
    reserve_gold: int = 0
    max_actions: int = 200
    max_seconds: int = 120

    @classmethod
    def from_mapping(cls, params: Mapping[str, object]) -> "ShopSettings":
        if not isinstance(params, Mapping):
            raise ValueError("任务参数必须是对象")
        mode = str(params.get("mode", "大橘大利")).strip()
        if mode != "大橘大利":
            raise ValueError("当前仅支持大橘大利")
        target = params.get("target_name", params.get("target", ""))
        if not isinstance(target, str):
            raise ValueError("目标弈子名称必须是文字")
        target = normalize_name(target)
        if not target or len(target) > 32 or re.search(r'[\\/:*?"<>|\x00-\x1f]', target):
            raise ValueError("请填写游戏内的弈子正式名称")
        return cls(
            mode=mode,
            target_name=target,
            budget=_parameter_integer(params.get("budget", 20), "金币预算", 0, 10000),
            quantity=_parameter_integer(params.get("quantity", params.get("count", 1)), "购买数量", 1, 999),
            reserve_gold=_parameter_integer(params.get("reserve_gold", 0), "购买预留", 0, 10000),
            max_actions=_parameter_integer(params.get("max_actions", 200), "最大操作数", 1, 1000),
            max_seconds=_parameter_integer(params.get("max_seconds", 120), "最长运行秒数", 1, 1800),
        )


@dataclass(frozen=True)
class ShopOffer:
    slot: int
    name: str
    price: int | None
    box: Rect
    empty: bool = False
    confidence: float = 1.0
    price_checked: bool = True

    @property
    def name_known(self) -> bool:
        return not self.empty and isinstance(self.name, str) and bool(normalize_name(self.name))

    @property
    def available(self) -> bool:
        return (
            self.name_known and self.price_checked and _integer(self.price, 0, 99)
        )

    @property
    def center(self) -> tuple[int, int]:
        x, y, width, height = self.box
        return x + width // 2, y + height // 2


@dataclass(frozen=True)
class ShopSnapshot:
    gold: int | None
    level: int | None
    stage: str | None
    refresh_cost: int | None
    free_refreshes: int | None
    cards: tuple[ShopOffer, ...]
    is_open: bool
    errors: tuple[str, ...] = ()
    captured_at: float = 0.0

    @property
    def signature(self) -> tuple[tuple[str, int | None, bool], ...]:
        return tuple((normalize_name(card.name), card.price, card.empty) for card in self.cards)

    def same_shop(self, other: "ShopSnapshot") -> bool:
        """省略的价格不代表商店变化；两边确实读取过的价格仍须一致。"""
        if not isinstance(other, ShopSnapshot):
            return False
        if any(not isinstance(cards, (tuple, list)) or len(cards) != 5
               or not all(isinstance(card, ShopOffer) for card in cards)
               for cards in (self.cards, other.cards)):
            return False
        before = {card.slot: card for card in self.cards}
        after = {card.slot: card for card in other.cards}
        if set(before) != set(range(5)) or set(after) != set(range(5)):
            return False
        for slot, card in before.items():
            new = after[slot]
            if (normalize_name(card.name), card.empty) != (normalize_name(new.name), new.empty):
                return False
            if card.price_checked and new.price_checked and card.price != new.price:
                return False
        return True


@dataclass(frozen=True)
class ShopDecision:
    kind: str
    reason: str
    slot: int | None = None
    price: int = 0


@dataclass(frozen=True)
class ShopVerification:
    confirmed: bool
    reason: str
    cost: int | None = None
    retryable: bool = False


def _integer(value: object, minimum: int, maximum: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and minimum <= value <= maximum


def _finite_number(value: object, minimum: float, maximum: float = math.inf) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and minimum <= value <= maximum and (isinstance(value, int) or math.isfinite(value))


def _snapshot_problem(snapshot: ShopSnapshot, *, require_gold: bool = True) -> str | None:
    """缺失槽位文字可以暂留待核对，但坏类型、矛盾空槽不能参与付款核验。"""
    if not isinstance(snapshot, ShopSnapshot):
        return "商店观察结果无效"
    if snapshot.is_open is not True:
        return "商店画面未确认"
    if snapshot.gold is None:
        if require_gold:
            return "启动时无法识别金币，请在金币可见时重新运行"
    elif not _integer(snapshot.gold, 0, 9999):
        return "金币数值无效"
    if not _integer(snapshot.level, 1, 20):
        return "等级无法确认"
    if not isinstance(snapshot.stage, str) or not re.fullmatch(r"[1-9][0-9]?-[1-9][0-9]?", snapshot.stage):
        return "回合无法确认"
    if not _finite_number(snapshot.captured_at, 0):
        return "截图时间无效"
    if snapshot.refresh_cost is not None and not _integer(snapshot.refresh_cost, 0, 99):
        return "刷新费用无效"
    if snapshot.free_refreshes is not None and not _integer(snapshot.free_refreshes, 0, 9999):
        return "免费刷新次数无效"
    if not isinstance(snapshot.errors, (tuple, list)) or not all(isinstance(error, str) for error in snapshot.errors):
        return "识别错误信息无效"
    if not isinstance(snapshot.cards, (tuple, list)) or len(snapshot.cards) != 5:
        return "商店卡槽不完整"
    if not all(isinstance(card, ShopOffer) and _integer(card.slot, 0, 4) for card in snapshot.cards):
        return "商店卡槽编号无效"
    if {card.slot for card in snapshot.cards} != set(range(5)):
        return "商店卡槽编号重复"
    for card in snapshot.cards:
        if not isinstance(card.name, str) or not isinstance(card.empty, bool):
            return "卡片名称或空槽状态无效"
        if not isinstance(card.price_checked, bool) or (not card.price_checked and card.price is not None):
            return "卡片价格读取状态无效"
        if card.price is not None and not _integer(card.price, 0, 99):
            return "卡片价格无效"
        if not _finite_number(card.confidence, 0, 1):
            return "卡片可信度无效"
        if not isinstance(card.box, (tuple, list)) or len(card.box) != 4:
            return "卡片位置无效"
        if not all(_integer(value, 0, 100000) for value in card.box) or min(card.box[2:]) <= 0:
            return "卡片位置无效"
        if card.empty and (normalize_name(card.name) or card.price is not None or not card.price_checked):
            return "空槽与卡片文字或价格矛盾"
    return None


def _critical_errors(errors: tuple[str, ...] | list[str]) -> bool:
    return any(not re.fullmatch(r"unreadable_slot_[0-4]", error)
               and error not in {"unreadable_refresh_cost", "unreadable_gold"} for error in errors)


def _observation_key(snapshot: ShopSnapshot) -> tuple:
    # 不用对象 id 去重：相同截图经过复制/反序列化，仍只能记账一次。
    cards = tuple((card.slot, normalize_name(card.name), card.price, card.empty) for card in sorted(snapshot.cards, key=lambda item: item.slot))
    return snapshot.captured_at, snapshot.level, snapshot.stage, snapshot.refresh_cost, snapshot.free_refreshes, cards


class ShopLedger:
    """确认支出与跨回合预留分开记账；后续收入不扩大额度。"""

    def __init__(self, settings: ShopSettings):
        self.settings = ShopSettings.from_mapping(vars(settings))
        self.spent = 0
        self.bought = 0
        self.actions = 0
        self.reserved_spent = 0
        self.uncertain_buys = 0
        self.initial_gold: int | None = None
        self._committed_evidence: set[tuple] = set()
        self._resolved_action_keys: set[tuple] = set()

    def initialize_gold(self, gold: int | None) -> bool:
        """首次记录启动金币；返回是否首次记录，后续调用不覆盖原值。"""
        if self.initial_gold is not None:
            return False
        if not _integer(gold, 0, 9999):
            raise ValueError("启动时无法识别金币，请在金币可见时重新运行")
        self.initial_gold = gold
        return True

    @property
    def available_gold(self) -> int | None:
        return None if self.initial_gold is None else self.initial_gold - self.spent - self.reserved_spent

    @property
    def remaining_budget(self) -> int:
        return self.settings.budget - self.spent - self.reserved_spent

    def decide(self, snapshot: ShopSnapshot) -> ShopDecision:
        if self.bought + self.uncertain_buys >= self.settings.quantity:
            if self.uncertain_buys:
                return ShopDecision("stop", f"已达到购买次数上限，其中 {self.uncertain_buys} 次购买结果待核对")
            return ShopDecision("stop", "已达到本次购买数量")
        if self.actions >= self.settings.max_actions:
            return ShopDecision("stop", "已达到最大操作数")
        problem = _snapshot_problem(snapshot, require_gold=self.initial_gold is None)
        if problem:
            return ShopDecision("blocked", problem)
        if _critical_errors(snapshot.errors):
            return ShopDecision("blocked", "关键商店信息存在识别失败")
        self.initialize_gold(snapshot.gold)
        available_gold = self.available_gold
        targets = [card for card in snapshot.cards if card.available and normalize_name(card.name) == self.settings.target_name and f"unreadable_slot_{card.slot}" not in snapshot.errors]
        if targets:
            # 先买本页，且优先购买当前实际价格最低的一张。
            card = min(targets, key=lambda item: (item.price, item.slot))
            if card.price > self.remaining_budget:
                return ShopDecision("stop", "目标已出现，但剩余预算不足以购买")
            if card.price > available_gold:
                return ShopDecision("stop", "目标已出现，但启动金币不足以购买")
            return ShopDecision("buy", "购买当前商店中的目标弈子", card.slot, card.price)
        # 可以先买已经确认的目标，但不能把尚未识别清楚的卡槽直接D掉。
        errors = tuple(error for error in snapshot.errors if error != "unreadable_gold")
        if errors or any(
            not card.empty and not card.available
            and not (card.name_known and not card.price_checked
                     and normalize_name(card.name) != self.settings.target_name)
            for card in snapshot.cards
        ):
            return ShopDecision("blocked", "存在无法确认名称或价格的卡槽，停止刷新")
        fee = snapshot.refresh_cost
        if fee is None:
            return ShopDecision("blocked", "无法确认当前实际刷新费用")
        if isinstance(fee, bool) or not isinstance(fee, int) or fee < 0:
            return ShopDecision("blocked", "刷新费用无效")
        if fee > 0 and snapshot.free_refreshes is not None and snapshot.free_refreshes > 0:
            return ShopDecision("blocked", "免费刷新次数与实际刷新费用不一致")
        if fee > self.remaining_budget or fee + self.settings.reserve_gold > self.remaining_budget:
            return ShopDecision("stop", "剩余预算不足以继续刷新")
        if fee > available_gold or fee + self.settings.reserve_gold > available_gold:
            return ShopDecision("stop", "启动金币不足以继续刷新")
        return ShopDecision("refresh", "当前商店没有目标弈子", price=fee)

    @staticmethod
    def _action_key(before: ShopSnapshot, decision: ShopDecision) -> tuple:
        # 原输入帧就是一次操作的身份；后续换回合或重读不得把同一点击计两次。
        return _observation_key(before), decision.kind, decision.slot, decision.price

    def reserve_unconfirmed(self, before: ShopSnapshot, decision: ShopDecision) -> bool:
        """跨回合未确认操作预留一次费用；不增加确认支出或确认购买数。

        首次成功返回 True，同一动作已确认/已预留返回 False；无效或未经当前额度
        授权的操作抛 ValueError。调用方仍需确认确实发生跨回合，不能用来绕过核验。
        """
        if (not isinstance(decision, ShopDecision) or not isinstance(decision.kind, str)
                or decision.kind not in {"buy", "refresh"}):
            raise ValueError("不是可预留的购买或刷新动作")
        if (not _integer(decision.price, 0, 99)
                or (decision.kind == "buy" and not _integer(decision.slot, 0, 4))
                or (decision.kind == "refresh" and decision.slot is not None)):
            raise ValueError("待预留操作的价格或卡槽无效")
        problem = _snapshot_problem(before, require_gold=self.initial_gold is None)
        if problem:
            raise ValueError(problem)
        key = self._action_key(before, decision)
        if key in self._resolved_action_keys:
            return False
        expected = self.decide(before)
        if (expected.kind, expected.slot, expected.price) != (decision.kind, decision.slot, decision.price):
            raise ValueError("待预留操作不符合当前预算或商店决策")
        self.reserved_spent += decision.price
        self.uncertain_buys += int(decision.kind == "buy")
        self.actions += 1
        self._resolved_action_keys.add(key)
        return True

    def verify_and_commit(
        self,
        before: ShopSnapshot,
        after: ShopSnapshot,
        decision: ShopDecision,
    ) -> ShopVerification:
        """成功时更新账本；失败不重试点击，调用方应保存截图并停止。"""
        if not isinstance(decision, ShopDecision) or not isinstance(decision.kind, str) or decision.kind not in {"buy", "refresh"}:
            return ShopVerification(False, "不是可核验的购买或刷新动作")
        if not _integer(decision.price, 0, 99) or (decision.kind == "buy" and not _integer(decision.slot, 0, 4)) or (decision.kind == "refresh" and decision.slot is not None):
            return ShopVerification(False, "待核验决策的价格或卡槽无效")
        for snapshot, require_gold in ((before, self.initial_gold is None), (after, False)):
            problem = _snapshot_problem(snapshot, require_gold=require_gold)
            if problem:
                return ShopVerification(False, problem)
        action_key = self._action_key(before, decision)
        if action_key in self._resolved_action_keys:
            return ShopVerification(False, "这次操作已经计入确认或预留记录，不能重复记账")
        # 不能信任调用方传来的 kind/price/slot。重新按当前预算、数量和原画面判定。
        expected = self.decide(before)
        if (expected.kind, expected.slot, expected.price) != (decision.kind, decision.slot, decision.price):
            return ShopVerification(False, "待核验操作不符合当前预算或商店决策")
        evidence = _observation_key(before), _observation_key(after), decision.kind, decision.slot, decision.price
        if evidence in self._committed_evidence:
            return ShopVerification(False, "这组动作画面已经计入账本")
        errors = tuple(error for error in (*before.errors, *after.errors) if error != "unreadable_gold")
        critical_errors = _critical_errors(errors)
        if not before.is_open or not after.is_open or critical_errors or (decision.kind == "refresh" and errors):
            return ShopVerification(False, "动作前后商店画面无法确认")
        if before.stage is None or before.stage != after.stage or before.level != after.level:
            return ShopVerification(False, "动作期间回合或等级发生变化")
        if before.captured_at > 0 and after.captured_at <= before.captured_at:
            return ShopVerification(False, "动作后的截图不是更新的观察")
        if decision.price < 0 or decision.price > self.remaining_budget:
            return ShopVerification(False, "动作费用超出剩余预算")
        if len(before.cards) != 5 or len(after.cards) != 5:
            return ShopVerification(False, "动作前后卡槽不完整")
        if decision.kind == "buy":
            old = next((card for card in before.cards if card.slot == decision.slot), None)
            new = next((card for card in after.cards if card.slot == decision.slot), None)
            if old is None or new is None or not old.available or normalize_name(old.name) != self.settings.target_name:
                return ShopVerification(False, "待购买卡槽与目标不一致")
            if old.price != decision.price or not new.empty:
                still_old = (not new.name_known or (normalize_name(new.name) == normalize_name(old.name)
                             and (not new.price_checked or new.price is None or new.price == old.price)))
                return ShopVerification(False, "购买后目标卡槽未明确变空，可能是备战区已满",
                                        retryable=old.price == decision.price and still_old)
            if f"unreadable_slot_{decision.slot}" in errors:
                return ShopVerification(False, "目标卡槽的识别结果不确定")
            previous = {card.slot: card for card in before.cards}
            for card in after.cards:
                old_card = previous[card.slot]
                if card.slot != decision.slot and f"unreadable_slot_{card.slot}" not in errors and (old_card.empty or old_card.name_known) and (card.empty or card.name_known):
                    names_changed = (normalize_name(old_card.name), old_card.empty) != (normalize_name(card.name), card.empty)
                    prices_changed = old_card.available and card.available and old_card.price != card.price
                    if names_changed or prices_changed:
                        return ShopVerification(False, "购买期间其他已确认卡槽也发生变化")
        elif before.refresh_cost != decision.price:
            return ShopVerification(False, "待核验刷新价格与原画面不一致")
        elif before.same_shop(after):
            # 刷新后可能出现完全相同的商店；这时仅在免费次数明确减少时才有额外证据。
            used_free = (
                decision.price == 0
                and before.free_refreshes is not None
                and after.free_refreshes is not None
                and before.free_refreshes - after.free_refreshes == 1
            )
            if not used_free:
                return ShopVerification(False, "刷新后商店未变化，无法确认是否成功", retryable=True)
        self.spent += decision.price
        self.bought += int(decision.kind == "buy")
        self.actions += 1
        self._committed_evidence.add(evidence)
        self._resolved_action_keys.add(action_key)
        return ShopVerification(True, "购买已确认" if decision.kind == "buy" else "刷新已确认", decision.price)
