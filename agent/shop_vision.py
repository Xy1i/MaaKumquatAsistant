"""普通 OCR 读取五槽名称，搜牌时只补读目标及待确认卡槽的价格。"""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
import math
import re
import time
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np

from shop_overlay import selection_overlay
from shop_name_matcher import CatalogueNameMatcher
from shop_state import Rect, ShopOffer, ShopSnapshot, normalize_name, parse_integer


DEFAULT_ROIS: dict[str, Rect] = {
    "gold": (619, 559, 49, 24),
    "level": (228, 558, 50, 25),
    "stage": (400, 0, 450, 42),
    "refresh_cost": (248, 683, 30, 26),
    "free_refreshes": (292, 664, 18, 15),
    "refresh_label": (236, 661, 46, 22),
    "experience_label": (236, 606, 80, 22),
}
STAGE_PATTERN = r"^\s*[1-9][0-9]?\s*[-－—–]\s*[1-9][0-9]?\s*$"
OCR_CACHE_LIMIT = 64
OCRKey = tuple[Rect, bool, str | None]
CacheKey = tuple[tuple[int, ...], str, Rect, bool, str | None, float]


def _rect(value: object) -> Rect:
    if (not isinstance(value, (list, tuple)) or len(value) != 4
            or any(isinstance(item, bool) or not isinstance(item, int) for item in value)):
        raise ValueError("识别区域必须是四个整数")
    x, y, width, height = value
    if min(x, y) < 0 or min(width, height) <= 0:
        raise ValueError("识别区域无效")
    return x, y, width, height


@dataclass(frozen=True)
class ShopLayout:
    width: int = 1266
    height: int = 720
    rois: Mapping[str, Rect] = field(default_factory=lambda: dict(DEFAULT_ROIS))
    card_boxes: tuple[Rect, ...] = tuple((359 + i * 139, 600, 134, 111) for i in range(5))
    name_boxes: tuple[Rect, ...] = tuple((365 + i * 139, 680, 92, 30) for i in range(5))
    price_boxes: tuple[Rect, ...] = tuple((470 + i * 139, 684, 20, 24) for i in range(5))
    refresh_point: tuple[int, int] = (316, 685)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> "ShopLayout":
        if value is None:
            return cls()
        if not isinstance(value, Mapping):
            raise ValueError("layout 必须是对象")
        width, height = value.get("width", 1266), value.get("height", 720)
        if any(isinstance(item, bool) or not isinstance(item, int) or item <= 0
               for item in (width, height)):
            raise ValueError("布局基准宽高必须为正整数")
        updates = value.get("rois", {})
        if not isinstance(updates, Mapping) or set(updates) - set(DEFAULT_ROIS):
            raise ValueError("布局包含未知识别区域")
        rois = dict(DEFAULT_ROIS)
        rois.update({key: _rect(box) for key, box in updates.items()})
        arguments: dict[str, Any] = {"width": width, "height": height, "rois": rois}
        for name in ("card_boxes", "name_boxes", "price_boxes"):
            if name in value:
                boxes = value[name]
                if not isinstance(boxes, (list, tuple)) or len(boxes) != 5:
                    raise ValueError(f"{name} 必须包含五个卡槽")
                arguments[name] = tuple(_rect(box) for box in boxes)
        if "refresh_point" in value:
            point = value["refresh_point"]
            if (not isinstance(point, (list, tuple)) or len(point) != 2
                    or any(isinstance(item, bool) or not isinstance(item, int) or item < 0
                           for item in point)):
                raise ValueError("刷新坐标必须是两个非负整数")
            if point[0] >= width or point[1] >= height:
                raise ValueError("刷新坐标超出布局基准范围")
            arguments["refresh_point"] = tuple(point)
        return cls(**arguments)

    def scale_rect(self, rect: Rect, image: np.ndarray) -> Rect:
        height, width = image.shape[:2]
        x, y, rw, rh = rect
        result = (round(x * width / self.width), round(y * height / self.height),
                  max(1, round(rw * width / self.width)), max(1, round(rh * height / self.height)))
        if min(result[:2]) < 0 or result[0] + result[2] > width or result[1] + result[3] > height:
            raise ValueError("识别区域超出截图")
        return result

    def roi(self, key: str, image: np.ndarray) -> Rect:
        return self.scale_rect(self.rois[key], image)

    def refresh_center(self, image: np.ndarray) -> tuple[int, int]:
        height, width = image.shape[:2]
        x = round(self.refresh_point[0] * width / self.width)
        y = round(self.refresh_point[1] * height / self.height)
        if not 0 <= x < width or not 0 <= y < height:
            raise ValueError("刷新坐标超出截图")
        return x, y


@dataclass(frozen=True)
class OCRText:
    text: str = ""
    score: float = 0.0
    box: Rect | None = None
    valid: bool = False
    has_text: bool = False
    read_succeeded: bool = True


class ShopReader:
    def __init__(self, context: Any, layout: ShopLayout | None = None, min_score: float = 0.85,
                 *, name_matcher: CatalogueNameMatcher | None = None, target_name: str | None = None):
        if isinstance(min_score, bool) or not isinstance(min_score, (int, float)) or not 0.85 <= min_score <= 1:
            raise ValueError("OCR 最低可信度必须在 0.85 到 1 之间")
        self.context = context
        self.layout = layout or ShopLayout()
        self.min_score = min_score
        self.last_image: np.ndarray | None = None
        self.last_reads: dict[str, OCRText] = {}
        self.name_matcher = name_matcher
        self.target_name = normalize_name(target_name) if target_name is not None else None
        self.last_price_slots: list[int] = []
        self.last_name_matches: dict[int, dict[str, object]] = {}
        self.read_gold = True
        self._captured_at = 0.0
        self._batch_image: np.ndarray | None = None
        self._batch_results: dict[tuple[Rect, bool, str | None], SimpleNamespace] = {}
        self.last_batch_used = False
        self._ocr_cache: OrderedDict[CacheKey, tuple[np.ndarray, SimpleNamespace]] = OrderedDict()
        self._cache_environment: tuple[object, ...] | None = None
        self._cache_owner: object | None = None
        self.last_ocr_stats = {"rpc_calls": 0, "cache_hits": 0}

    def capture(self) -> np.ndarray:
        captured_at = time.monotonic()
        job = self.context.tasker.controller.post_screencap()
        job.wait()
        image = job.get()
        self._validate_image(image)
        self.last_image, self._captured_at = image, captured_at
        return image

    @staticmethod
    def _validate_image(image: Any) -> None:
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                or image.ndim != 3 or image.shape[2] not in (3, 4) or image.size == 0):
            raise ValueError("截图必须是非空的 uint8 彩色图像")

    def _run_ocr(self, image: np.ndarray, roi: Rect, *, only_rec: bool, expected: str | None = None):
        if image is self._batch_image:
            detail = self._batch_results.get((roi, only_rec, expected))
            if detail is not None:
                return detail
        self._refresh_cache_environment()
        cached = self._cached_ocr(image, (roi, only_rec, expected))
        if cached is not None:
            return cached
        params = self._ocr_parameters(roi, only_rec=only_rec, expected=expected)
        self.last_ocr_stats["rpc_calls"] += 1
        return self.context.run_recognition("ShopReadText", image, pipeline_override={"ShopReadText": params})

    def clear_ocr_cache(self) -> None:
        """主动更换识别环境时可清空；每个 ShopReader 的缓存独立。"""
        self._ocr_cache.clear()

    def _refresh_cache_environment(self) -> None:
        # Agent 每个节点的代理包装会变化；同一任务、设备和资源内容才可复用。
        try:
            task_id = self.context.get_task_job().job_id
            tasker = self.context.tasker
            device_uuid = tasker.controller.uuid
            resource_hash = tasker.resource.hash
            if isinstance(task_id, bool) or not isinstance(task_id, int) or task_id <= 0:
                raise ValueError("任务标识无效")
            if not isinstance(device_uuid, str) or not device_uuid:
                raise ValueError("设备标识为空")
            if not isinstance(resource_hash, str) or not resource_hash:
                raise ValueError("资源标识为空")
            environment = (task_id, device_uuid, resource_hash)
            owner = None
        except (AttributeError, RuntimeError, TypeError, ValueError):
            # 不认识的控制器或测试环境只在同一个 Context 对象内复用。
            environment = ("context", id(self.context))
            owner = self.context
        if environment != self._cache_environment:
            self.clear_ocr_cache()
            self._cache_environment = environment
        self._cache_owner = owner

    def _cache_key(self, image: np.ndarray, key: OCRKey) -> CacheKey:
        roi, only_rec, expected = key
        return image.shape, image.dtype.str, roi, only_rec, expected, float(self.min_score)

    def _cached_ocr(self, image: np.ndarray, key: OCRKey) -> SimpleNamespace | None:
        cache_key = self._cache_key(image, key)
        entry = self._ocr_cache.get(cache_key)
        if entry is None:
            return None
        x, y, width, height = key[0]
        if not np.array_equal(entry[0], image[y:y + height, x:x + width]):
            return None
        self._ocr_cache.move_to_end(cache_key)
        self.last_ocr_stats["cache_hits"] += 1
        return deepcopy(entry[1])

    def _forget_ocr(self, image: np.ndarray, roi: Rect, *, only_rec: bool = True,
                    expected: str | None = None) -> None:
        self._ocr_cache.pop(self._cache_key(image, (roi, only_rec, expected)), None)

    def _remember_ocr(self, image: np.ndarray, key: OCRKey, detail: Any, value: OCRText) -> None:
        # 只保存字段已经接受的正常 OCR；低分、歧义、无字和候选模型结果都重新识别。
        if not value.valid or not value.read_succeeded:
            return
        raw = getattr(detail, "raw_detail", None)
        choices = raw.get("all") if isinstance(raw, dict) else None
        if not isinstance(choices, list):
            return
        for item in choices:
            candidate = SimpleNamespace(hit=False, raw_detail={"all": [item]})
            if not self._read_succeeded(candidate, key[0]):
                return
        best = getattr(detail, "best_result", None)
        if not self._result(getattr(best, "text", None), getattr(best, "score", None),
                            getattr(best, "box", None), key[0]).valid:
            return
        saved_best = {"text": getattr(best, "text", None), "score": getattr(best, "score", None),
                      "box": deepcopy(getattr(best, "box", None))}
        saved = SimpleNamespace(hit=True, raw_detail=deepcopy(raw),
                                best_result=SimpleNamespace(**saved_best))
        x, y, width, height = key[0]
        cache_key = self._cache_key(image, key)
        self._ocr_cache[cache_key] = image[y:y + height, x:x + width].copy(), saved
        self._ocr_cache.move_to_end(cache_key)
        while len(self._ocr_cache) > OCR_CACHE_LIMIT:
            self._ocr_cache.popitem(last=False)

    def _uncached_specs(self, image: np.ndarray, keys: list[OCRKey]) -> list[OCRKey]:
        self._refresh_cache_environment()
        results: dict[OCRKey, SimpleNamespace] = {}
        pending: list[OCRKey] = []
        for key in keys:
            if image is self._batch_image and key in self._batch_results:
                continue
            cached = self._cached_ocr(image, key)
            if cached is None:
                pending.append(key)
            else:
                results[key] = cached
        self._batch_results.update(results)
        self._batch_image = image
        return pending

    def _ocr_parameters(self, roi: Rect, *, only_rec: bool, expected: str | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"recognition": "OCR", "roi": list(roi),
                                  "only_rec": only_rec, "threshold": self.min_score}
        if expected is not None:
            params["expected"] = [expected]
        return params

    def _prepare_batch(self, image: np.ndarray) -> None:
        """同一帧的原有 ROI 合成一次请求，空白或低分结果也不打断后面的识别。"""
        keys: list[tuple[Rect, bool, str | None]] = []
        for name in DEFAULT_ROIS:
            if name == "gold" and not self.read_gold:
                continue
            keys.append((self.layout.roi(name, image), name not in {"stage", "refresh_cost"},
                         STAGE_PATTERN if name == "stage" else None))
        for name_box, price_box in zip(self.layout.name_boxes, self.layout.price_boxes):
            keys.append((self.layout.scale_rect(name_box, image), False, "[一-龥]"))
            if self.target_name is None:
                keys.append((self.layout.scale_rect(price_box, image), True, None))
        self._prepare_specs(image, keys)

    def _prepare_specs(self, image: np.ndarray, keys: list[tuple[Rect, bool, str | None]]) -> None:
        if not keys:
            return
        specs = [self._ocr_parameters(roi, only_rec=only_rec, expected=expected)
                 for roi, only_rec, expected in keys]
        pending = set(self._uncached_specs(image, keys))
        specs = [spec for key, spec in zip(keys, specs) if key in pending]
        keys = [key for key in keys if key in pending]
        if not keys:
            return
        params = {"recognition": "And", "all_of": [
            {"recognition": "Or", "any_of": [spec, {"recognition": "DirectHit"}]} for spec in specs
        ]}
        try:
            self.last_ocr_stats["rpc_calls"] += 1
            detail = self.context.run_recognition("ShopReadText", image,
                                                  pipeline_override={"ShopReadText": params})
        except (RuntimeError, ValueError):
            return  # 不支持批量识别时，下面仍按原方式逐项读取。
        rows = getattr(detail, "raw_detail", None)
        if not isinstance(rows, list) or len(rows) != len(keys):
            return
        results: dict[tuple[Rect, bool, str | None], SimpleNamespace] = {}
        for key, row in zip(keys, rows):
            if not isinstance(row, dict) or row.get("algorithm") != "Or":
                return
            children = row.get("detail")
            if not isinstance(children, list) or not children or not isinstance(children[0], dict):
                return
            child = children[0]
            raw = child.get("detail")
            if (child.get("algorithm") != "OCR" or not isinstance(raw, dict)
                    or not isinstance(raw.get("all"), list) or not isinstance(raw.get("filtered"), list)
                    or "best" not in raw):
                return
            best = raw["best"]
            if best is not None and not isinstance(best, dict):
                return
            # 检查每个文字框属于本项 ROI；整批错位时不能把相邻卡槽的价格或名字拿来用。
            for item in raw["all"] + raw["filtered"] + ([best] if best is not None else []):
                if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                    return
                candidate = SimpleNamespace(hit=False, raw_detail={"all": [item]})
                if not self._read_succeeded(candidate, key[0]):
                    return
            results[key] = SimpleNamespace(hit=best is not None, raw_detail=raw,
                                           best_result=SimpleNamespace(**best) if best is not None else None)
        self._batch_results.update(results)
        self._batch_image = image
        self.last_batch_used = True

    def _result(self, text: Any, score: Any, box: Any, roi: Rect,
                *, retain_unfiltered: bool = False) -> OCRText:
        has_text = isinstance(text, str) and bool(text.strip())
        if (not isinstance(text, str) or not text.strip() or isinstance(score, bool)
                or not isinstance(score, (int, float)) or not math.isfinite(score)
                or not 0 <= score <= 1 or (score < self.min_score and not retain_unfiltered)):
            return OCRText(has_text=has_text)
        try:
            rectangle = _rect(box)
        except ValueError:
            return OCRText(has_text=has_text)
        x, y, width, height = rectangle
        rx, ry, rw, rh = roi
        if x < rx or y < ry or x + width > rx + rw or y + height > ry + rh:
            return OCRText(has_text=has_text)
        return OCRText(text, float(score), rectangle, score >= self.min_score, has_text)

    @staticmethod
    def _has_text(detail: Any) -> bool:
        """低分或未命中 expected 的文字也会阻止卡槽被判为空。"""
        best = getattr(detail, "best_result", None)
        text = getattr(best, "text", None)
        if isinstance(text, str) and text.strip():
            return True
        raw = getattr(detail, "raw_detail", None)
        choices = raw.get("all", []) if isinstance(raw, dict) else []
        return isinstance(choices, list) and any(
            isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip()
            for item in choices
        )

    @staticmethod
    def _read_succeeded(detail: Any, roi: Rect) -> bool:
        if detail is None or not isinstance(getattr(detail, "hit", None), bool):
            return False
        if detail.hit:
            text = getattr(getattr(detail, "best_result", None), "text", None)
            return isinstance(text, str) and bool(text.strip())
        raw = getattr(detail, "raw_detail", None)
        choices = raw.get("all") if isinstance(raw, dict) else None
        # only_rec 的空白区域会返回 text=""、score=0 的合法候选。
        # 缺结果/字段与这种结构完整的“无字”结果需要分开。
        if not isinstance(choices, list):
            return False
        rx, ry, rw, rh = roi
        for item in choices:
            if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                return False
            score = item.get("score")
            if (isinstance(score, bool) or not isinstance(score, (int, float))
                    or not math.isfinite(score) or not 0 <= score <= 1):
                return False
            try:
                x, y, width, height = _rect(item.get("box"))
            except ValueError:
                return False
            if x < rx or y < ry or x + width > rx + rw or y + height > ry + rh:
                return False
        return True

    def read_text(self, image: np.ndarray, roi: Rect, *, only_rec: bool = True,
                  expected: str | None = None, retain_unfiltered: bool = False) -> OCRText:
        detail = self._run_ocr(image, roi, only_rec=only_rec, expected=expected)
        has_text = self._has_text(detail)
        if not self._read_succeeded(detail, roi):
            return OCRText(has_text=has_text, read_succeeded=False)
        if not detail.hit and retain_unfiltered:
            raw = getattr(detail, "raw_detail", None)
            choices = raw.get("all", []) if isinstance(raw, dict) else []
            candidates = []
            for item in choices if isinstance(choices, list) else []:
                if not isinstance(item, dict):
                    continue
                value = self._result(item.get("text"), item.get("score"), item.get("box"), roi,
                                     retain_unfiltered=True)
                if value.box is not None:
                    candidates.append(value)
            if candidates:
                value = max(candidates, key=lambda candidate: candidate.score)
                valid = value.valid and (expected is None or bool(re.search(expected, value.text)))
                return OCRText(value.text, value.score, value.box, valid, value.has_text)
        if not detail.hit:
            return OCRText(has_text=has_text)
        result = detail.best_result
        value = self._result(getattr(result, "text", None), getattr(result, "score", None),
                             getattr(result, "box", None), roi, retain_unfiltered=retain_unfiltered)
        if expected is not None and not re.search(expected, value.text):
            if retain_unfiltered and value.box is not None:
                return OCRText(value.text, value.score, value.box, False, has_text or value.has_text)
            return OCRText(has_text=has_text or value.has_text)
        value = OCRText(value.text, value.score, value.box, value.valid, has_text or value.has_text)
        self._remember_ocr(image, (roi, only_rec, expected), detail, value)
        return value

    def match_name(self, image: np.ndarray, roi: Rect, original: OCRText, slot: int) -> OCRText:
        """只用 OCR 已检测到的名称文字框比对，不对整个卡槽猜名字。"""
        report: dict[str, object] = {
            "raw_text": original.text, "raw_score": original.score, "raw_box": original.box,
        }
        self.last_name_matches[slot] = report
        if original.box is None or self.name_matcher is None:
            report.update(accepted=False, reason="未检测到名称文字框")
            return original
        x, y, width, height = original.box
        rx, ry, rw, rh = roi
        if width <= 0 or height <= 0 or x < rx or y < ry or x + width > rx + rw or y + height > ry + rh:
            report.update(accepted=False, reason="名称文字框超出卡槽标题区域")
            return original
        try:
            result = self.name_matcher.match(image[y:y + height, x:x + width])
            report.update(result)
        except (OSError, RuntimeError, ValueError) as error:
            report.update(accepted=False, reason=f"候选比对失败：{error}")
            return original
        if result["accepted"]:
            return OCRText(result["name"], result["first"]["score"], original.box, True, True)
        return original

    def read_stage(self, image: np.ndarray, roi: Rect) -> OCRText:
        detail = self._run_ocr(image, roi, only_rec=False, expected=STAGE_PATTERN)
        if not self._read_succeeded(detail, roi):
            return OCRText(has_text=self._has_text(detail), read_succeeded=False)
        if not detail.hit:
            return OCRText()
        raw = detail.raw_detail
        choices = raw.get("all", []) if isinstance(raw, dict) else []
        if not isinstance(choices, list):
            return OCRText()
        candidates = []
        for result in choices:
            if not isinstance(result, dict):
                continue
            value = self._result(result.get("text"), result.get("score"), result.get("box"), roi)
            if not value.valid or not re.fullmatch(STAGE_PATTERN, value.text):
                continue
            text = normalize_name(value.text).replace("－", "-").replace("—", "-").replace("–", "-")
            candidates.append(OCRText(text, value.score, value.box, True, True))
        if len({candidate.text for candidate in candidates}) != 1:
            return OCRText()
        value = max(candidates, key=lambda candidate: candidate.score)
        self._remember_ocr(image, (roi, False, STAGE_PATTERN), detail, value)
        return value

    @staticmethod
    def _empty_card(image: np.ndarray, box: Rect) -> bool:
        x, y, width, height = box
        inside = image[y + height // 8:y + height * 7 // 8, x + width // 8:x + width * 7 // 8, :3]
        return bool(inside.size and np.mean(inside.max(axis=2) < 45) >= 0.97)

    def read(self, image: np.ndarray | None = None) -> ShopSnapshot:
        started_at = time.monotonic()
        if image is None:
            image = self.capture()
        self._validate_image(image)
        if image is not self.last_image:
            self._captured_at = started_at
        self.last_image = image
        self.last_reads = {}
        self.last_name_matches = {}
        self.last_price_slots = []
        self.last_batch_used = False
        self.last_ocr_stats = {"rpc_calls": 0, "cache_hits": 0}
        try:
            self._prepare_batch(image)
            return self._read_snapshot(image)
        finally:
            # 同帧临时结果读完即清理；跨观察缓存只保存已接受且像素未变的普通 OCR。
            self._batch_results = {}
            self._batch_image = None

    def _read_snapshot(self, image: np.ndarray) -> ShopSnapshot:
        errors = []
        def read(key: str, roi: Rect, *, only_rec: bool = True, expected: str | None = None) -> OCRText:
            value = (self.read_stage(image, roi) if key == "stage"
                     else self.read_text(image, roi, only_rec=only_rec, expected=expected))
            self.last_reads[key] = value
            return value
        values = {}
        for key in DEFAULT_ROIS:
            if key == "gold" and not self.read_gold:
                self.last_reads[key] = values[key] = OCRText()
            else:
                values[key] = read(key, self.layout.roi(key, image), only_rec=key != "refresh_cost")
        gold = parse_integer(values["gold"].text) if values["gold"].valid else None
        level_match = re.fullmatch(r"([0-9]{1,2})级", normalize_name(values["level"].text)) if values["level"].valid else None
        level = int(level_match[1]) if level_match and 1 <= int(level_match[1]) <= 20 else None
        stage = values["stage"].text if values["stage"].valid else None
        fee = parse_integer(values["refresh_cost"].text, maximum=99) if values["refresh_cost"].valid else None
        free = parse_integer(values["free_refreshes"].text, maximum=999) if values["free_refreshes"].valid else None
        # 字有高分不代表字段正确：数字、等级及固定按钮文字没解析成功仍要重新识别。
        for key, value in (("gold", gold), ("level", level), ("stage", stage),
                           ("refresh_cost", fee), ("free_refreshes", free)):
            if value is None:
                self._forget_ocr(image, self.layout.roi(key, image),
                                 only_rec=key not in {"stage", "refresh_cost"},
                                 expected=STAGE_PATTERN if key == "stage" else None)
        for key, text in (("refresh_label", "刷新"), ("experience_label", "购买经验")):
            if normalize_name(values[key].text) != text:
                self._forget_ocr(image, self.layout.roi(key, image))
        overlay = selection_overlay(image)
        is_open = (not overlay and values["refresh_label"].valid and values["experience_label"].valid
                   and normalize_name(values["refresh_label"].text) == "刷新"
                   and normalize_name(values["experience_label"].text) == "购买经验")
        if overlay:
            errors.append("selection_overlay")
        for key, value in (("gold", gold), ("level", level), ("stage", stage), ("refresh_cost", fee)):
            if value is None and (key != "gold" or self.read_gold):
                errors.append(f"unreadable_{key}")
        names = [self.read_text(
            image, self.layout.scale_rect(roi, image), only_rec=False, expected="[一-龥]",
            retain_unfiltered=self.name_matcher is not None,
        ) for roi in self.layout.name_boxes]
        # 只有普通 OCR 已确认、且在 catalogue 里的非目标，才可以跳过价格。
        # 不确定的名称仍先读价格，再按原条件尝试候选比对。
        price_slots = [index for index, name in enumerate(names)
                       if self.target_name is None or not name.valid or self.name_matcher is None
                       or normalize_name(name.text) not in self.name_matcher.names
                       or normalize_name(name.text) == self.target_name
                       or self._empty_card(image, self.layout.scale_rect(self.layout.card_boxes[index], image))]
        self.last_price_slots = price_slots
        if self.target_name is not None:
            self._prepare_specs(image, [(self.layout.scale_rect(self.layout.price_boxes[index], image), True, None)
                                        for index in price_slots])
        cards = []
        for index in range(5):
            box = self.layout.scale_rect(self.layout.card_boxes[index], image)
            name_roi = self.layout.scale_rect(self.layout.name_boxes[index], image)
            name = names[index]
            price_checked = index in price_slots
            price = (read(f"price_{index}", self.layout.scale_rect(self.layout.price_boxes[index], image))
                     if price_checked else OCRText())
            self.last_reads[f"price_{index}"] = price
            amount = parse_integer(price.text, maximum=99) if price.valid else None
            known = self.name_matcher is None or normalize_name(name.text) in self.name_matcher.names
            if not (name.valid and known):
                self._forget_ocr(image, name_roi, only_rec=False, expected="[一-龥]")
            if amount is None:
                self._forget_ocr(image, self.layout.scale_rect(self.layout.price_boxes[index], image))
            if (self.name_matcher is not None and is_open and amount is not None
                    and not (name.valid and known) and not self._empty_card(image, box)):
                name = self.match_name(image, name_roi, name, index)
                known = normalize_name(name.text) in self.name_matcher.names
            self.last_reads[f"hero_{index}"] = name
            empty = bool(is_open and price_checked and name.read_succeeded and price.read_succeeded
                         and not name.valid and amount is None
                         and not name.has_text and not price.has_text
                         and self._empty_card(image, box))
            if not empty and (not name.valid or not known or (price_checked and amount is None)):
                errors.append(f"unreadable_slot_{index}")
            cards.append(ShopOffer(index, normalize_name(name.text) if name.valid and known else "", amount,
                                   box, empty, min(name.score, price.score) if price_checked else name.score,
                                   price_checked))
        return ShopSnapshot(gold, level, stage, fee, free, tuple(cards), bool(is_open),
                            tuple(errors), self._captured_at)
