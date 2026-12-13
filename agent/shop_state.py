"""搜牌参数、商店数据与确认后记账；不截图，不点击。"""

from dataclasses import dataclass
import math
import re
from typing import Mapping
import unicodedata


Rect = tuple[int, int, int, int]


def normalize_name(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def parse_integer(text: str, *, minimum: int = 0, maximum: int = 9999) -> int | None:
    text = normalize_name(text)
    if not text.isascii() or not text.isdecimal():
        return None
    value = int(text)
    return value if minimum <= value <= maximum else None


def _integer(value: object, minimum: int, maximum: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and minimum <= value <= maximum


def _parameter(params: Mapping[str, object], key: str, default: int, minimum: int, maximum: int) -> int:
    value = params.get(key, default)
    if not _integer(value, minimum, maximum):
        raise ValueError(f"{key} 必须是 {minimum}～{maximum} 的整数")
    return value


@dataclass(frozen=True)
class ShopSettings:
    mode: str
    target_name: str
    budget: int
    quantity: int
    max_actions: int = 200
    max_seconds: int = 120

    @classmethod
    def from_mapping(cls, params: Mapping[str, object]) -> "ShopSettings":
        if not isinstance(params, Mapping) or params.get("mode", "大橘大利") != "大橘大利":
            raise ValueError("当前仅支持大橘大利")
        target = params.get("target_name", "")
        if not isinstance(target, str):
            raise ValueError("目标名称必须是文字")
        target = normalize_name(target)
        if not target or len(target) > 32 or re.search(r'[\\/:*?"<>|\x00-\x1f]', target):
            raise ValueError("请填写英雄完整名称")
        return cls(
            "大橘大利", target,
            _parameter(params, "budget", 20, 0, 10000),
            _parameter(params, "quantity", 1, 1, 999),
            _parameter(params, "max_actions", 200, 1, 1000),
            _parameter(params, "max_seconds", 120, 1, 1800),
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
        return self.name_known and self.price_checked and _integer(self.price, 0, 99)

    def same_offer(self, other: "ShopOffer") -> bool:
        """未读取的价格不作为卡槽变化证据；双方都读取时仍须相同。"""
        return (isinstance(other, ShopOffer) and self.slot == other.slot
                and normalize_name(self.name) == normalize_name(other.name) and self.empty == other.empty
                and (not (self.price_checked and other.price_checked) or self.price == other.price))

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

    def same_shop(self, other: "ShopSnapshot") -> bool:
        return (isinstance(other, ShopSnapshot) and len(self.cards) == len(other.cards)
                and all(old.same_offer(new) for old, new in zip(
                    sorted(self.cards, key=lambda card: card.slot),
                    sorted(other.cards, key=lambda card: card.slot))))

    @property
    def signature(self) -> tuple:
        return tuple((card.slot, normalize_name(card.name), card.price, card.empty, card.price_checked)
                     for card in sorted(self.cards, key=lambda card: card.slot))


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


def _snapshot_problem(snapshot: ShopSnapshot, *, require_gold: bool) -> str | None:
    if not isinstance(snapshot, ShopSnapshot) or snapshot.is_open is not True:
        return "商店画面未确认"
    if snapshot.gold is None:
        if require_gold:
            return "启动时无法识别金币"
    elif not _integer(snapshot.gold, 0, 9999):
        return "金币数值无效"
    if not _integer(snapshot.level, 1, 20):
        return "等级无法确认"
    if not isinstance(snapshot.stage, str) or not re.fullmatch(r"[1-9][0-9]?-[1-9][0-9]?", snapshot.stage):
        return "回合无法确认"
    if (isinstance(snapshot.captured_at, bool) or not isinstance(snapshot.captured_at, (int, float))
            or not math.isfinite(snapshot.captured_at) or snapshot.captured_at < 0):
        return "截图时间无效"
    if snapshot.refresh_cost is not None and not _integer(snapshot.refresh_cost, 0, 99):
        return "刷新费用无效"
    if snapshot.free_refreshes is not None and not _integer(snapshot.free_refreshes, 0, 9999):
        return "免费刷新次数无效"
    if not isinstance(snapshot.errors, (tuple, list)) or not all(isinstance(error, str) for error in snapshot.errors):
        return "识别错误信息无效"
    if (not isinstance(snapshot.cards, (tuple, list)) or len(snapshot.cards) != 5
            or not all(isinstance(card, ShopOffer) and _integer(card.slot, 0, 4) for card in snapshot.cards)
            or {card.slot for card in snapshot.cards} != set(range(5))):
        return "商店必须包含五个不同卡槽"
    for card in snapshot.cards:
        if (not isinstance(card.name, str) or not isinstance(card.empty, bool)
                or not isinstance(card.price_checked, bool)):
            return "卡片名称或空槽状态无效"
        if card.price is not None and not _integer(card.price, 0, 99):
            return "卡片价格无效"
        if (isinstance(card.confidence, bool) or not isinstance(card.confidence, (int, float))
                or not math.isfinite(card.confidence) or not 0 <= card.confidence <= 1):
            return "卡片可信度无效"
        if (not isinstance(card.box, (tuple, list)) or len(card.box) != 4
                or not all(_integer(value, 0, 100000) for value in card.box)
                or min(card.box[2:]) <= 0):
            return "卡片位置无效"
        if not card.price_checked and (card.price is not None or card.empty):
            return "未读取的价格不能带数值或用来确认空槽"
        if card.empty and (normalize_name(card.name) or card.price is not None):
            return "空槽与名称或费用矛盾"
    return None


class ShopLedger:
    """只用启动金币与已确认支出计算余额，外部收入不增加本次额度。"""

    def __init__(self, settings: ShopSettings):
        self.settings = ShopSettings.from_mapping(vars(settings))
        self.initial_gold: int | None = None
        self.spent = self.bought = self.actions = 0
        self.reserved_spent = self.uncertain_buys = 0
        self._committed: set[tuple] = set()

    def initialize_gold(self, gold: int | None) -> None:
        if self.initial_gold is None:
            if not _integer(gold, 0, 9999):
                raise ValueError("启动时无法识别金币")
            self.initial_gold = gold

    @property
    def available_gold(self) -> int | None:
        return None if self.initial_gold is None else self.initial_gold - self.spent - self.reserved_spent

    @property
    def remaining_budget(self) -> int:
        return self.settings.budget - self.spent - self.reserved_spent

    def _unreadable_cards(self, snapshot: ShopSnapshot) -> bool:
        return any(not card.empty and (
            not card.name_known or (card.price_checked and not card.available)
            or (normalize_name(card.name) == self.settings.target_name and not card.available)
        ) for card in snapshot.cards)

    def decide(self, snapshot: ShopSnapshot) -> ShopDecision:
        if self.bought + self.uncertain_buys >= self.settings.quantity:
            reason = "购买数量已包含待核对动作，停止以免重复购买" if self.uncertain_buys else "已达到购买数量"
            return ShopDecision("stop", reason)
        if self.actions >= self.settings.max_actions:
            return ShopDecision("stop", "已达到最大操作数")
        problem = _snapshot_problem(snapshot, require_gold=self.initial_gold is None)
        if problem:
            return ShopDecision("blocked", problem)
        errors = [error for error in snapshot.errors if error != "unreadable_gold" or self.initial_gold is None]
        if errors or self._unreadable_cards(snapshot):
            return ShopDecision("blocked", "存在未识别清楚的商店信息")
        self.initialize_gold(snapshot.gold)
        available = self.available_gold
        assert available is not None  # 上面已经读取并校验启动金币。
        balance = min(self.remaining_budget, available)
        targets = [card for card in snapshot.cards if card.available and normalize_name(card.name) == self.settings.target_name]
        if targets:
            card = min(targets, key=lambda offer: (offer.price, offer.slot))
            if card.price > balance:
                return ShopDecision("stop", "目标已出现，但本次剩余额度不足")
            return ShopDecision("buy", "购买当前商店目标", card.slot, card.price)
        fee = snapshot.refresh_cost
        if fee is None or (fee > 0 and snapshot.free_refreshes is not None and snapshot.free_refreshes > 0):
            return ShopDecision("blocked", "实际刷新费用无法确认")
        if fee > balance:
            return ShopDecision("stop", "本次剩余额度不足以刷新")
        return ShopDecision("refresh", "当前商店没有目标", price=fee)

    @staticmethod
    def _key(before: ShopSnapshot, decision: ShopDecision) -> tuple:
        return before.captured_at, before.stage, before.level, before.signature, decision.kind, decision.slot, decision.price

    def reserve_unconfirmed(self, before: ShopSnapshot, decision: ShopDecision) -> bool:
        """跨回合丢失核验依据时预留额度和数量，不记作确认成功。"""
        if (not isinstance(decision, ShopDecision) or decision.kind not in {"buy", "refresh"}
                or not _integer(decision.price, 0, 99)
                or (decision.kind == "buy" and not _integer(decision.slot, 0, 4))
                or (decision.kind == "refresh" and decision.slot is not None)):
            raise ValueError("待预留动作无效")
        problem = _snapshot_problem(before, require_gold=self.initial_gold is None)
        if problem:
            raise ValueError(problem)
        key = self._key(before, decision)
        if key in self._committed:
            return False
        expected = self.decide(before)
        if (expected.kind, expected.slot, expected.price) != (decision.kind, decision.slot, decision.price):
            raise ValueError("待预留动作不符合当前预算或商店")
        self.reserved_spent += decision.price
        self.uncertain_buys += int(decision.kind == "buy")
        self.actions += 1
        self._committed.add(key)
        return True

    def verify_and_commit(self, before: ShopSnapshot, after: ShopSnapshot,
                          decision: ShopDecision) -> ShopVerification:
        if (not isinstance(decision, ShopDecision) or not isinstance(decision.kind, str)
                or decision.kind not in {"buy", "refresh"}
                or not _integer(decision.price, 0, 99)
                or (decision.kind == "buy" and not _integer(decision.slot, 0, 4))
                or (decision.kind == "refresh" and decision.slot is not None)):
            return ShopVerification(False, "待核验动作无效")
        for snapshot, require_gold in ((before, self.initial_gold is None), (after, False)):
            problem = _snapshot_problem(snapshot, require_gold=require_gold)
            if problem:
                return ShopVerification(False, problem)
        if (before.stage, before.level) != (after.stage, after.level):
            return ShopVerification(False, "动作期间回合或等级变化，停止")
        if after.captured_at <= before.captured_at:
            return ShopVerification(False, "动作后截图没有更新")
        key = self._key(before, decision)
        if key in self._committed:
            return ShopVerification(False, "同一动作已经确认或预留，不能重复记账")
        expected = self.decide(before)
        if (expected.kind, expected.slot, expected.price) != (decision.kind, decision.slot, decision.price):
            return ShopVerification(False, "待核验动作不符合当前预算或商店")
        errors = [error for error in after.errors if error != "unreadable_gold"]
        if errors or self._unreadable_cards(after):
            return ShopVerification(False, "动作后商店信息未读清", retryable=True)
        if decision.kind == "buy":
            previous = {card.slot: card for card in before.cards}
            current = {card.slot: card for card in after.cards}
            for slot in range(5):
                if slot != decision.slot and not previous[slot].same_offer(current[slot]):
                    return ShopVerification(False, "购买期间其他卡槽发生变化")
            if not current[decision.slot].empty:
                old, new = previous[decision.slot], current[decision.slot]
                unchanged = old.same_offer(new)
                return ShopVerification(False, "购买后目标槽未明确变空，可能备战区已满", retryable=unchanged)
        elif before.same_shop(after):
            used_free = (decision.price == 0 and before.free_refreshes is not None
                         and after.free_refreshes is not None and before.free_refreshes - after.free_refreshes == 1)
            if not used_free:
                return ShopVerification(False, "刷新后商店未变化，结果未确认", retryable=True)
        self.spent += decision.price
        self.bought += int(decision.kind == "buy")
        self.actions += 1
        self._committed.add(key)
        return ShopVerification(True, "购买已确认" if decision.kind == "buy" else "刷新已确认", decision.price)
