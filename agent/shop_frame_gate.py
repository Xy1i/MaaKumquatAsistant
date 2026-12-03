"""先检查商店画面是否更新，再交完整 OCR；本模块不确认购买或刷新成功。"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from shop_overlay import selection_overlay
from shop_vision import ShopLayout, ShopReader


@dataclass(frozen=True)
class GateResult:
    ready: bool
    reason: str
    changes: list[float]


def _image(value: np.ndarray) -> np.ndarray:
    if (not isinstance(value, np.ndarray) or value.dtype != np.uint8 or value.size == 0
            or value.ndim not in (2, 3)
            or (value.ndim == 3 and value.shape[2] not in (3, 4))):
        raise ValueError("画面更新检测需要非空 uint8 灰度、BGR 或 BGRA 截图")
    return value


def _white_letters(crop: np.ndarray) -> np.ndarray:
    if crop.ndim == 2:
        return crop > 170
    pixels = crop[:, :, :3]
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
    return (gray > 170) & ((pixels.max(axis=2) - pixels.min(axis=2)) < 65)


class ShopFrameGate:
    """只决定何时值得再次识别，超时后仍强制完整核验。"""

    TITLE_CHANGE_THRESHOLD = .03

    def __init__(self, before_image: np.ndarray, layout: ShopLayout, kind: str,
                 slot: int | None = None, max_wait_ms: float = 600):
        before_image = _image(before_image)
        if kind not in {"buy", "refresh"}:
            raise ValueError("画面更新检测只支持购买或刷新")
        if kind == "buy" and (isinstance(slot, bool) or not isinstance(slot, int) or not 0 <= slot < 5):
            raise ValueError("购买画面更新检测需要第 0～4 槽")
        if kind == "refresh" and slot is not None:
            raise ValueError("刷新画面更新检测不指定卡槽")
        if (isinstance(max_wait_ms, bool) or not isinstance(max_wait_ms, (int, float))
                or not math.isfinite(max_wait_ms) or max_wait_ms <= 0):
            raise ValueError("画面更新等待上限必须是正的有限毫秒数")
        self.kind = kind
        self.slot = slot
        self.max_wait_ms = max_wait_ms
        self._shape = before_image.shape
        self._name_boxes = [layout.scale_rect(box, before_image) for box in layout.name_boxes]
        self._before_masks = []
        for x, y, width, height in self._name_boxes:
            self._before_masks.append(_white_letters(before_image[y:y + height, x:x + width]))
        self._target_box = layout.scale_rect(layout.card_boxes[slot], before_image) if kind == "buy" else None

    def probe(self, image: np.ndarray, elapsed_ms: float) -> GateResult:
        image = _image(image)
        if (isinstance(elapsed_ms, bool) or not isinstance(elapsed_ms, (int, float))
                or not math.isfinite(elapsed_ms) or elapsed_ms < 0):
            raise ValueError("画面更新经过时间必须是非负有限毫秒数")
        if image.shape != self._shape:
            return GateResult(True, "shape_changed", [])
        if elapsed_ms >= self.max_wait_ms:
            return GateResult(True, "timeout", [])
        if selection_overlay(image):
            return GateResult(True, "selection_overlay", [])
        changes = []
        for old, (x, y, width, height) in zip(self._before_masks, self._name_boxes):
            current = _white_letters(image[y:y + height, x:x + width])
            changes.append(float(np.mean(old != current)))
        if self.kind == "buy":
            # 明显变空也仅触发 OCR；成功与否仍由原有卡槽、回合和预算核验决定。
            pixels = image[:, :, :3] if image.ndim == 3 else image
            if ShopReader._empty_card(pixels, self._target_box):
                return GateResult(True, "target_slot_empty", changes)
            changed = changes[self.slot] > self.TITLE_CHANGE_THRESHOLD
        else:
            changed = any(value > self.TITLE_CHANGE_THRESHOLD for value in changes)
        return GateResult(changed, "titles_changed" if changed else "same_page", changes)
