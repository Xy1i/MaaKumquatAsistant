"""用 Maa OCR 读取商店，不依赖英雄图片模板。

默认布局来自仓库历史 1266×720 对局截图。新版本/新比例必须先跑只读预览核对，
不能把这些坐标视为所有客户端均已验证。布局可通过任务参数覆盖。
"""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
import json
import re
import time
from types import SimpleNamespace
from typing import Any, Mapping

import cv2
import numpy as np

from shop_state import Rect, ShopOffer, ShopSnapshot, normalize_name, parse_integer
from shop_overlay import selection_overlay


DEFAULT_ROIS: dict[str, Rect] = {
    "gold": (619, 559, 49, 24),
    "level": (228, 558, 50, 25),
    # 顶部图标数量变化时，居中的回合栏会移动；在整段顶部区域检测文字。
    "stage": (400, 0, 450, 42),
    "refresh_cost": (248, 683, 30, 26),
    "free_refreshes": (292, 664, 18, 15),
    "refresh_label": (236, 661, 46, 22),
    "experience_label": (236, 606, 80, 22),
}


STAGE_PATTERN = r"^\s*[1-9][0-9]?\s*[-－—–]\s*[1-9][0-9]?\s*$"


def _rect(value: object, field_name: str) -> Rect:
    if not isinstance(value, (list, tuple)) or len(value) != 4 or any(isinstance(item, bool) or not isinstance(item, int) for item in value):
        raise ValueError(f"{field_name}必须是4个整数的矩形")
    x, y, width, height = value
    if min(x, y) < 0 or min(width, height) <= 0:
        raise ValueError(f"{field_name}矩形无效")
    return x, y, width, height


@dataclass(frozen=True)
class ShopLayout:
    width: int = 1266
    height: int = 720
    rois: Mapping[str, Rect] = field(default_factory=lambda: dict(DEFAULT_ROIS))
    card_boxes: tuple[Rect, ...] = tuple((359 + index * 139, 600, 134, 111) for index in range(5))
    name_boxes: tuple[Rect, ...] = tuple((365 + index * 139, 680, 92, 30) for index in range(5))
    price_boxes: tuple[Rect, ...] = tuple((470 + index * 139, 684, 20, 24) for index in range(5))
    refresh_point: tuple[int, int] = (316, 685)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> "ShopLayout":
        if value is None:
            return cls()
        if not isinstance(value, Mapping):
            raise ValueError("layout必须是对象")
        width, height = value.get("width", 1266), value.get("height", 720)
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (width, height)):
            raise ValueError("layout基准宽高必须是正整数")
        rois = dict(DEFAULT_ROIS)
        for key, box in value.get("rois", {}).items():
            if key not in rois:
                raise ValueError(f"未知布局字段：{key}")
            rois[key] = _rect(box, key)
        kwargs: dict[str, Any] = {"width": width, "height": height, "rois": rois}
        for name in ("card_boxes", "name_boxes", "price_boxes"):
            if name in value:
                boxes = value[name]
                if not isinstance(boxes, (list, tuple)) or len(boxes) != 5:
                    raise ValueError(f"{name}必须包含5个卡槽")
                kwargs[name] = tuple(_rect(box, name) for box in boxes)
        if "refresh_point" in value:
            point = value["refresh_point"]
            if not isinstance(point, (list, tuple)) or len(point) != 2 or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in point):
                raise ValueError("refresh_point必须是2个非负整数")
            kwargs["refresh_point"] = tuple(point)
        return cls(**kwargs)

    def scale_rect(self, rect: Rect, image: np.ndarray) -> Rect:
        height, width = image.shape[:2]
        x, y, rw, rh = rect
        box = (round(x * width / self.width), round(y * height / self.height), max(1, round(rw * width / self.width)), max(1, round(rh * height / self.height)))
        if box[0] < 0 or box[1] < 0 or box[0] + box[2] > width or box[1] + box[3] > height:
            raise ValueError("缩放后的识别区域超出截图")
        return box

    def roi(self, key: str, image: np.ndarray) -> Rect:
        return self.scale_rect(self.rois[key], image)

    def refresh_center(self, image: np.ndarray) -> tuple[int, int]:
        height, width = image.shape[:2]
        return round(self.refresh_point[0] * width / self.width), round(self.refresh_point[1] * height / self.height)


@dataclass(frozen=True)
class OCRText:
    text: str = ""
    score: float = 0.0
    box: Rect | None = None
    valid: bool = False


class ShopReader:
    def __init__(self, context: Any, layout: ShopLayout | None = None, min_score: float = 0.85,
                 *, name_matcher: Any = None, target_name: str | None = None):
        if not 0.85 <= min_score <= 1:
            raise ValueError("OCR最低可信度必须在0.85到1之间")
        self.context = context
        self.layout = layout or ShopLayout()
        self.min_score = min_score
        self.last_image: np.ndarray | None = None
        self.last_reads: dict[str, OCRText] = {}
        self.name_matcher = name_matcher
        if target_name is not None and (not isinstance(target_name, str) or not normalize_name(target_name)):
            raise ValueError("按需读取价格需要完整目标名称")
        self.target_name = normalize_name(target_name) if target_name is not None else None
        self.last_price_slots: list[int] = []
        self.last_name_matches: dict[int, dict[str, Any]] = {}
        self._captured_at = 0.0
        self._batch_results: dict[str, Any] = {}
        self._batch_image: np.ndarray | None = None
        self.last_batch_used = False
        self._ocr_cache: OrderedDict[str, tuple[np.ndarray, Any]] = OrderedDict()
        self.last_ocr_stats = {"rpc_calls": 0, "cache_hits": 0}
        self.read_gold = True

    def capture(self) -> np.ndarray:
        captured_at = time.monotonic()
        job = self.context.tasker.controller.post_screencap()
        job.wait()
        image = job.get()
        if image is None or image.size == 0:
            raise RuntimeError("MuMu截图失败")
        self.last_image = image
        self._captured_at = captured_at
        return image

    @staticmethod
    def _ocr_key(params: dict[str, Any]) -> str:
        return json.dumps(params, ensure_ascii=False, sort_keys=True)

    def _cache_key(self, image: np.ndarray, params: dict[str, Any]) -> str:
        return f"{image.shape}:{self._ocr_key(params)}"

    def _cached_ocr(self, image: np.ndarray, params: dict[str, Any]):
        key = self._cache_key(image, params)
        entry = self._ocr_cache.get(key)
        if entry is None:
            return None
        x, y, width, height = params["roi"]
        if not np.array_equal(entry[0], image[y:y + height, x:x + width]):
            return None
        self._ocr_cache.move_to_end(key)
        self.last_ocr_stats["cache_hits"] += 1
        return entry[1]

    def _remember_ocr(self, image: np.ndarray, params: dict[str, Any], detail: Any) -> None:
        if detail is None or not detail.hit:
            return
        raw = detail.raw_detail
        # 回合有歧义时也按失败处理，下一次仍实际识别。
        if params.get("expected") == [STAGE_PATTERN]:
            stages = {normalize_name(item["text"]).replace("－", "-").replace("—", "-").replace("–", "-")
                      for item in raw.get("all", [])
                      if item.get("score", 0) >= self.min_score and re.fullmatch(STAGE_PATTERN, item.get("text", ""))}
            if len(stages) != 1:
                return
        # 只保留纯 Python 结果，不持有 Maa 的 Context 或 RecognitionDetail 原生句柄。
        best = getattr(detail, "best_result", None)
        saved = SimpleNamespace(hit=True, raw_detail=deepcopy(raw), best_result=SimpleNamespace(
            text=getattr(best, "text", ""), score=getattr(best, "score", 0.0), box=deepcopy(getattr(best, "box", None))))
        x, y, width, height = params["roi"]
        key = self._cache_key(image, params)
        self._ocr_cache[key] = image[y:y + height, x:x + width].copy(), saved
        self._ocr_cache.move_to_end(key)
        while len(self._ocr_cache) > 64:
            self._ocr_cache.popitem(last=False)

    def _run_ocr(self, image: np.ndarray, params: dict[str, Any]):
        if image is self._batch_image:
            cached = self._batch_results.get(self._ocr_key(params))
            if cached is not None:
                return cached
        cached = self._cached_ocr(image, params)
        if cached is not None:
            return cached
        self.last_ocr_stats["rpc_calls"] += 1
        detail = self.context.run_recognition("ShopReadText", image, pipeline_override={"ShopReadText": params})
        self._remember_ocr(image, params, detail)
        return detail

    def _prepare_batch(self, image: np.ndarray) -> None:
        """一次往返读取原来的独立 ROI，不拼接图片或改变数字识别方式。"""
        self.last_batch_used = False
        specs = []
        for key in DEFAULT_ROIS:
            if key == "gold" and not self.read_gold:
                continue
            spec = {"recognition": "OCR", "roi": list(self.layout.roi(key, image)),
                    "only_rec": key not in {"stage", "refresh_cost"}, "threshold": self.min_score}
            if key == "stage":
                spec["expected"] = [STAGE_PATTERN]
            specs.append(spec)
        for name_box, price_box in zip(self.layout.name_boxes, self.layout.price_boxes):
            specs.append({"recognition": "OCR", "roi": list(self.layout.scale_rect(name_box, image)),
                          "only_rec": False, "threshold": self.min_score, "expected": ["[一-龥]"]})
            if self.target_name is None:
                specs.append({"recognition": "OCR", "roi": list(self.layout.scale_rect(price_box, image)),
                              "only_rec": True, "threshold": self.min_score})
        self._prepare_specs(image, specs)

    def _prepare_specs(self, image: np.ndarray, specs: list[dict[str, Any]]) -> None:
        """将同帧所需字段合批；第二批价格不丢弃第一批名字结果。"""
        pending = []
        results = {}
        for spec in specs:
            cached = self._cached_ocr(image, spec)
            if cached is None:
                pending.append(spec)
            else:
                results[self._ocr_key(spec)] = cached
        self._batch_results.update(results)
        self._batch_image = image
        if not pending:
            return
        # Or 的 DirectHit 只让空槽/低分项不打断剩余识别；业务只读取它前面的 OCR 结果。
        params = {"recognition": "And", "all_of": [
            {"recognition": "Or", "any_of": [spec, {"recognition": "DirectHit"}]} for spec in pending
        ]}
        self.last_ocr_stats["rpc_calls"] += 1
        detail = self.context.run_recognition("ShopReadText", image, pipeline_override={"ShopReadText": params})
        rows = detail.raw_detail if detail is not None else None
        if not isinstance(rows, list) or len(rows) != len(pending):
            return
        fresh_results = {}
        for spec, row in zip(pending, rows):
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
            best = raw.get("best")
            if best is not None and not isinstance(best, dict):
                return
            # 校验框仍属于对应 ROI，结构错位时整批退回逐项读取，避免把价格分给相邻卡槽。
            x, y, width, height = spec["roi"]
            for item in raw["all"] + ([best] if best is not None else []):
                if not isinstance(item, dict):
                    return
                box = item.get("box")
                if not isinstance(box, (tuple, list)) or len(box) != 4 or not all(isinstance(v, int) for v in box):
                    return
                bx, by, bw, bh = box
                if bw < 0 or bh < 0 or bx < x or by < y or bx + bw > x + width or by + bh > y + height:
                    return
            fresh_results[self._ocr_key(spec)] = SimpleNamespace(
                hit=best is not None, best_result=SimpleNamespace(**best) if best is not None else None,
                raw_detail=raw,
            )
        for spec in pending:
            self._remember_ocr(image, spec, fresh_results[self._ocr_key(spec)])
        self._batch_results.update(fresh_results)
        self.last_batch_used = True

    def read_text(self, image: np.ndarray, roi: Rect, *, only_rec: bool = True, expected: str | None = None,
                  scale: int = 1, retain_unfiltered: bool = False) -> OCRText:
        source, recognition_roi = image, roi
        if scale != 1:
            if scale not in (2, 3):
                raise ValueError("OCR放大倍率仅支持1、2、3")
            x, y, width, height = roi
            source = cv2.resize(image[y:y + height, x:x + width], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            recognition_roi = (0, 0, source.shape[1], source.shape[0])
        params: dict[str, Any] = {"recognition": "OCR", "roi": list(recognition_roi), "only_rec": only_rec, "threshold": self.min_score}
        if expected is not None:
            params["expected"] = [expected]
        detail = self._run_ocr(source, params)
        if detail is None:
            return OCRText()
        if detail.hit and detail.best_result is not None:
            result = detail.best_result
            text = getattr(result, "text", "")
            score = float(getattr(result, "score", 0.0))
            box = getattr(result, "box", None)
        elif retain_unfiltered:
            # Maa 保留了低分检测框；不再为候选比对重复跑一次文字检测。
            choices = [item for item in (detail.raw_detail or {}).get("all", [])
                       if expected is None or re.search(expected, str(item.get("text", "")))]
            if not choices:
                return OCRText()
            result = max(choices, key=lambda item: item.get("score", 0.0))
            text, score, box = result.get("text", ""), float(result.get("score", 0.0)), result.get("box")
        else:
            return OCRText()
        if scale != 1 and box is not None:
            box = (roi[0] + round(box[0] / scale), roi[1] + round(box[1] / scale), round(box[2] / scale), round(box[3] / scale))
        return OCRText(str(text), score, tuple(box) if box is not None else None, score >= self.min_score and bool(str(text).strip()))

    def read_stage(self, image: np.ndarray, roi: Rect) -> OCRText:
        params = {
            "recognition": "OCR", "roi": list(roi), "only_rec": False,
            "expected": [STAGE_PATTERN], "threshold": self.min_score,
        }
        detail = self._run_ocr(image, params)
        if detail is None or not detail.hit:
            return OCRText()
        candidates = []
        for result in (detail.raw_detail or {}).get("all", []):
            text = str(result.get("text", ""))
            score = float(result.get("score", 0.0))
            if score < self.min_score or not re.fullmatch(STAGE_PATTERN, text):
                continue
            stage = normalize_name(text).replace("－", "-").replace("—", "-").replace("–", "-")
            box = result.get("box")
            candidates.append(OCRText(stage, score, tuple(box) if box is not None else None, True))
        # 多个不同回合同时命中时，不用最高分猜一个；交给等待节点重新截图。
        if len({candidate.text for candidate in candidates}) != 1:
            return OCRText()
        return max(candidates, key=lambda candidate: candidate.score)

    def match_name(self, image: np.ndarray, roi: Rect, original: OCRText, slot: int) -> OCRText:
        report = {"raw_text": original.text, "raw_score": original.score, "raw_box": original.box}
        self.last_name_matches[slot] = report
        if original.box is None:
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
        except Exception as error:
            report.update(accepted=False, reason=f"候选比对失败：{error}")
            return original
        if result["accepted"]:
            # score 保留真实候选分数；有效依据是分差，不把分数伪装成原 OCR 的0.85。
            return OCRText(result["name"], result["first"]["score"], original.box, True)
        return original

    @staticmethod
    def _empty_card(image: np.ndarray, box: Rect) -> bool:
        # 历史商店的空槽是一片很暗的固定底纹。仅在绝大部分像素都很暗时确认空槽；
        # 不能因为OCR没有读到文字，就把仍有英雄的卡片当成空槽。
        x, y, width, height = box
        inner = image[y + height // 8:y + height * 7 // 8, x + width // 8:x + width * 7 // 8]
        if inner.size == 0:
            return False
        maximum = inner.max(axis=2) if inner.ndim == 3 else inner
        return float(np.mean(maximum < 45)) >= 0.97

    def read(self, image: np.ndarray | None = None) -> ShopSnapshot:
        read_started_at = time.monotonic()
        if image is None:
            image = self.capture()
        if image is None or image.size == 0:
            raise ValueError("截图不能为空")
        if image is not self.last_image:
            # 外部传入的静态图片没有控制器时间戳，以本次读取开始时间为上界。
            self._captured_at = read_started_at
        self.last_image = image
        self.last_reads = {}
        self.last_name_matches = {}
        self.last_price_slots = []
        self.last_ocr_stats = {"rpc_calls": 0, "cache_hits": 0}
        self._batch_results, self._batch_image = {}, None
        try:
            self._prepare_batch(image)
            return self._read_snapshot(image)
        finally:
            # 清理本次批量结果；跨帧复用必须重新通过 ROI 像素完全一致检查。
            self._batch_results, self._batch_image = {}, None

    def _read_snapshot(self, image: np.ndarray) -> ShopSnapshot:
        errors: list[str] = []
        overlay = selection_overlay(image)
        if overlay:
            errors.append("selection_overlay")
        def read(key: str, roi: Rect, *, only_rec: bool = True, scale: int = 1) -> OCRText:
            if key == "gold" and not self.read_gold:
                value = OCRText()
            else:
                value = (self.read_stage(image, roi) if key == "stage"
                         else self.read_text(image, roi, only_rec=only_rec, scale=scale))
            self.last_reads[key] = value
            return value
        reads = {key: read(key, self.layout.roi(key, image), only_rec=key != "refresh_cost") for key in DEFAULT_ROIS}
        gold = parse_integer(reads["gold"].text) if reads["gold"].valid else None
        level_match = re.fullmatch(r"([0-9]{1,2})级", normalize_name(reads["level"].text)) if reads["level"].valid else None
        level = int(level_match.group(1)) if level_match and 1 <= int(level_match.group(1)) <= 20 else None
        stage = reads["stage"].text if reads["stage"].valid else None
        fee = parse_integer(reads["refresh_cost"].text, maximum=99) if reads["refresh_cost"].valid else None
        free = parse_integer(reads["free_refreshes"].text, maximum=999) if reads["free_refreshes"].valid else None
        is_open = not overlay and reads["refresh_label"].valid and normalize_name(reads["refresh_label"].text) == "刷新" and reads["experience_label"].valid and normalize_name(reads["experience_label"].text) == "购买经验"
        for key, value in (("gold", gold), ("level", level), ("stage", stage), ("refresh_cost", fee)):
            if value is None and (key != "gold" or self.read_gold):
                errors.append(f"unreadable_{key}")
        names = [self.read_text(
            image, self.layout.scale_rect(name_rect, image), only_rec=False, expected="[一-龥]",
            retain_unfiltered=self.name_matcher is not None,
        ) for name_rect in self.layout.name_boxes]
        def known_name(value: OCRText) -> bool:
            return value.valid and (self.name_matcher is None
                                    or normalize_name(value.text) in self.name_matcher.names)
        if self.target_name is None:
            price_slots = set(range(5))
        else:
            # 搜指定弈子时先补充名字，不为每个低分单字额外读取无用的售价。
            # 候选只处理已确认商店里的非空卡片；文字框范围仍由 match_name 检查。
            possible_empty = set()
            for index, value in enumerate(names):
                if known_name(value):
                    continue
                if self._empty_card(image, self.layout.scale_rect(self.layout.card_boxes[index], image)):
                    possible_empty.add(index)
                elif self.name_matcher is not None and is_open:
                    names[index] = self.match_name(
                        image, self.layout.scale_rect(self.layout.name_boxes[index], image), value, index,
                    )
            price_slots = {
                index for index, value in enumerate(names)
                if (known_name(value) and normalize_name(value.text) == self.target_name)
                or (not known_name(value) and index in possible_empty)
            }
            self._prepare_specs(image, [{
                "recognition": "OCR", "roi": list(self.layout.scale_rect(self.layout.price_boxes[index], image)),
                "only_rec": True, "threshold": self.min_score,
            } for index in sorted(price_slots)])
        self.last_price_slots = sorted(price_slots)
        cards = []
        for index, (card_rect, name_rect, price_rect) in enumerate(zip(self.layout.card_boxes, self.layout.name_boxes, self.layout.price_boxes)):
            box = self.layout.scale_rect(card_rect, image)
            name_roi = self.layout.scale_rect(name_rect, image)
            name_read = names[index]
            price_checked = index in price_slots
            price_read = (read(f"price_{index}", self.layout.scale_rect(price_rect, image))
                          if price_checked else OCRText())
            self.last_reads[f"price_{index}"] = price_read
            price = parse_integer(price_read.text, maximum=99) if price_read.valid else None
            if self.name_matcher is not None:
                known = normalize_name(name_read.text) in self.name_matcher.names
                if (is_open and price is not None and not (name_read.valid and known)
                        and (self.target_name is None or index not in self.last_name_matches)):
                    name_read = self.match_name(image, name_roi, name_read, index)
                known = normalize_name(name_read.text) in self.name_matcher.names
            else:
                known = True
            self.last_reads[f"hero_{index}"] = name_read
            name = normalize_name(name_read.text) if name_read.valid and known else ""
            empty = bool(is_open and not name and price_checked and price is None and self._empty_card(image, box))
            if not empty and (not name or (price_checked and price is None)):
                errors.append(f"unreadable_slot_{index}")
            confidence = min(name_read.score, price_read.score) if price_checked else name_read.score
            cards.append(ShopOffer(index, name, price, box, empty, confidence, price_checked))
        return ShopSnapshot(gold, level, stage, fee, free, tuple(cards), bool(is_open), tuple(errors), self._captured_at)
