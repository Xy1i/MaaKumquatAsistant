"""不靠文字和模板 PNG，检查已标定的强化三选卡遮罩。

依据：仓库历史 1266×720 的 11-11-13、11-11-19、11-11-24 对局截图。
三个候选卡片下方各有相同尺寸的重抽按钮；按钮可为金色可用态或灰色耗尽态。
这里只识别该版式，不能据此声称能识别所有未知弹窗或所有时间卡片页面。
命中可用于拒绝搜牌点击；不能代替识别卡牌类别或自动选择卡牌。
"""

from __future__ import annotations

import cv2
import numpy as np


_BASE_SIZE = (1266, 720)
_BUTTON_BOXES = ((295, 498, 81, 38), (594, 498, 81, 38), (893, 498, 81, 38))


def _outlined_button(mask: np.ndarray, box: tuple[int, int, int, int]) -> bool:
    x, y, width, height = box
    region = mask[y:y + height, x:x + width]
    # 检查四条边，允许压缩、抗锯齿和几像素的位置差。
    # 只出现横线、实心色块或图标均不够，不能凭整体变暗/变亮判定遮罩。
    band = 6
    coverage = (
        region[:band, band:-band].any(axis=0).mean(),
        region[-band:, band:-band].any(axis=0).mean(),
        region[band:-band, :band].any(axis=1).mean(),
        region[band:-band, -band:].any(axis=1).mean(),
    )
    inside_coverage = region[band:-band, band:-band].mean()
    return all(value >= 0.78 for value in coverage) and inside_coverage < 0.48


def selection_overlay(image: np.ndarray) -> bool:
    """至少两个预期位置有完整按钮边框时，判定已知三选卡遮罩仍在显示。"""
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        return False
    if image.ndim != 3 or image.shape[2] not in (3, 4) or min(image.shape[:2]) < 100:
        return False
    interpolation = cv2.INTER_AREA if image.shape[1] > _BASE_SIZE[0] else cv2.INTER_LINEAR
    normalized = cv2.resize(image[:, :, :3], _BASE_SIZE, interpolation=interpolation)
    hsv = cv2.cvtColor(normalized, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    gold = (hue >= 10) & (hue <= 42) & (saturation >= 25) & (value >= 100)
    gray = (saturation <= 60) & (value >= 60)
    border_pixels = gold | gray
    return bool(sum(_outlined_button(border_pixels, box) for box in _BUTTON_BOXES) >= 2)
