"""保存首次见到的名字和未识别画面，供人工核对，不修改正式资源。"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import tempfile
from threading import Lock
import time
from typing import Any, Sequence
import unicodedata

import cv2
import numpy as np


LOGGER = logging.getLogger(__name__)
CATEGORIES = frozenset({"英雄", "时间卡牌", "海克斯"})


def normalize_name(name: str | None) -> str:
    """统一全角字符、空白和不可见格式字符，保留名字中的等级标识。"""
    if name is None:
        return ""
    text = unicodedata.normalize("NFKC", name)
    return "".join(
        char for char in text
        if not char.isspace() and unicodedata.category(char) not in {"Cc", "Cf"}
    )


def _filename_name(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "_", name).strip(". ")[:48] or "未识别"


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"不能写入样本元数据的类型：{type(value).__name__}")


class SampleStore:
    """按模式、类别、名字持久去重；无名字时按视觉摘要去重并限流。"""

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        unknown_interval_seconds: float = 30.0,
    ) -> None:
        if not math.isfinite(unknown_interval_seconds) or unknown_interval_seconds < 0:
            raise ValueError("未识别样本的保存间隔必须是非负有限数值")
        self.root = (
            Path(root) if root is not None
            else Path(__file__).resolve().parents[1] / "debug" / "待核对样本"
        ).resolve()
        self.unknown_interval_seconds = unknown_interval_seconds
        self._seen: set[tuple[str, str, str, str]] = set()
        self._last_unknown: dict[tuple[str, str], float] = {}
        self._lock = Lock()
        self._load_saved_samples()

    @staticmethod
    def _mode(mode: str) -> str:
        if mode == "daju_dali":
            return "大橘大利"
        if mode == "大橘大利" or re.fullmatch(r"s[0-9]+", mode):
            return mode
        raise ValueError("样本模式只接受大橘大利或 s 加赛季编号")

    @staticmethod
    def _identity(
        mode: str, category: str, name: str, visual_hash: str
    ) -> tuple[str, str, str, str]:
        if name:
            return mode, category, "name", name.casefold()
        return mode, category, "visual", visual_hash

    def _load_saved_samples(self) -> None:
        """完整的样本目录就是持久记录；损坏或未完成的保存不进入 seen。"""
        now = time.time()
        for metadata_path in self.root.glob("*/*/*/metadata.json"):
            if metadata_path.parent.name.startswith(".pending-"):
                continue
            if not metadata_path.resolve().is_relative_to(self.root):
                continue
            try:
                data = json.loads(metadata_path.read_text(encoding="utf-8"))
                if data.get("sample_version") != 1 or data["category"] not in CATEGORIES:
                    continue
                mode = self._mode(data["mode"])
                name = normalize_name(data["normalized_name"])
                visual_hash = data["visual_hash"]
                if not isinstance(visual_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", visual_hash):
                    continue
                files = data["files"]
                for key in ("full", "roi"):
                    filename = files[key]
                    if not isinstance(filename, str) or Path(filename).name != filename:
                        raise ValueError("样本文件名越出了样本目录")
                    file_path = metadata_path.parent / filename
                    if not file_path.resolve().is_relative_to(self.root) or not file_path.is_file():
                        raise ValueError("样本图片不完整")
                captured_at = float(data["captured_at_unix"])
                if not math.isfinite(captured_at):
                    continue
                category = data["category"]
                self._seen.add(self._identity(mode, category, name, visual_hash))
                if not name:
                    group = (mode, category)
                    self._last_unknown[group] = max(
                        self._last_unknown.get(group, 0), min(captured_at, now)
                    )
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                LOGGER.debug("跳过不完整的待核对样本：%s", metadata_path)

    def has_seen(self, mode: str, category: str, name: str | None) -> bool:
        """查询已成功保存的名字；没有名字的画面仍由 capture 按摘要和间隔限流。"""
        mode = self._mode(mode)
        if category not in CATEGORIES:
            raise ValueError("未知样本类别")
        normalized = normalize_name(name)
        if not normalized or normalized == "未识别":
            return False
        with self._lock:
            return self._identity(mode, category, normalized, "") in self._seen

    @staticmethod
    def _visual_hash(crop: np.ndarray) -> str:
        if crop.ndim == 2:
            gray = crop
        elif crop.shape[2] == 1:
            gray = crop[:, :, 0]
        else:
            code = cv2.COLOR_BGRA2GRAY if crop.shape[2] == 4 else cv2.COLOR_BGR2GRAY
            gray = cv2.cvtColor(crop, code)
        small = cv2.resize(gray, (17, 16), interpolation=cv2.INTER_AREA)
        edges = np.packbits(small[:, 1:] > small[:, :-1]).tobytes()
        brightness = bytes([int(gray.mean()) // 16])
        return hashlib.sha256(edges + brightness).hexdigest()

    def capture(
        self,
        image: np.ndarray,
        roi: Sequence[int],
        mode: str,
        category: str,
        name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Path | None:
        """首次保存返回样本目录；重复、被限流、无效输入或保存失败返回 None。

        roi 使用原截图坐标 [x, y, width, height]，超出边界的部分会裁掉。
        metadata 保存来源、版本、OCR 原始结果等附加信息，不参与正式资源更新。
        """
        try:
            mode = self._mode(mode)
            if category not in CATEGORIES:
                raise ValueError("未知样本类别")
            if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
                raise ValueError("样本截图必须是 uint8 的 numpy 数组")
            if image.ndim not in (2, 3) or image.size == 0:
                raise ValueError("样本截图为空或维度无效")
            if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
                raise ValueError("样本截图只支持灰度、BGR 或 BGRA")
            if len(roi) != 4:
                raise ValueError("样本 ROI 需要四个坐标值")
            x, y, width, height = (int(value) for value in roi)
            if width <= 0 or height <= 0:
                raise ValueError("样本 ROI 的宽高必须大于零")
            image_height, image_width = image.shape[:2]
            left, top = max(0, x), max(0, y)
            right, bottom = min(image_width, x + width), min(image_height, y + height)
            if right <= left or bottom <= top:
                raise ValueError("样本 ROI 不在截图内")
            crop = np.ascontiguousarray(image[top:bottom, left:right])
            normalized_name = normalize_name(name)
            if normalized_name == "未识别":
                normalized_name = ""
            visual_hash = self._visual_hash(crop)
            identity = self._identity(mode, category, normalized_name, visual_hash)
            with self._lock:
                if identity in self._seen:
                    return None
                captured_at = time.time()
                group = (mode, category)
                if not normalized_name and (
                    captured_at - self._last_unknown.get(group, float("-inf"))
                    < self.unknown_interval_seconds
                ):
                    return None
                stamp = datetime.fromtimestamp(captured_at, timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                short_hash = hashlib.sha256(
                    json.dumps(identity, ensure_ascii=False).encode("utf-8")
                ).hexdigest()[:10]
                sample_id = f"{stamp}_{short_hash}"
                base = f"{mode}_{category}_{_filename_name(normalized_name or '未识别')}"
                suffix = "" if normalized_name else "_无法识别"
                files = {
                    "full": f"{base}_full_{sample_id}{suffix}.png",
                    "roi": f"{base}_roi_{sample_id}{suffix}.png",
                }
                data = {
                    "sample_version": 1,
                    "status": "待核对",
                    "captured_at": datetime.fromtimestamp(captured_at, timezone.utc).isoformat(),
                    "captured_at_unix": captured_at,
                    "mode": mode,
                    "category": category,
                    "ocr_name": name,
                    "normalized_name": normalized_name,
                    "reason": "首次见到的名字" if normalized_name else "未识别",
                    "visual_hash": visual_hash,
                    "image_size": [image_width, image_height],
                    "requested_roi": [x, y, width, height],
                    "roi": [left, top, right - left, bottom - top],
                    "files": files,
                    "metadata": metadata if metadata is not None else {},
                }
                serialized = json.dumps(
                    data, ensure_ascii=False, indent=2,
                    default=_json_default, allow_nan=False,
                )
                group_path = self.root / mode / category
                if not group_path.resolve().is_relative_to(self.root):
                    raise ValueError("样本目录越出了待核对目录")
                group_path.mkdir(parents=True, exist_ok=True)
                destination = group_path / sample_id
                with tempfile.TemporaryDirectory(prefix=".pending-", dir=group_path) as pending:
                    pending_path = Path(pending)
                    for key, pixels in (("full", image), ("roi", crop)):
                        ok, encoded = cv2.imencode(".png", pixels)
                        if not ok:
                            raise ValueError("样本 PNG 编码失败")
                        encoded.tofile(str(pending_path / files[key]))
                    (pending_path / "metadata.json").write_text(serialized + "\n", encoding="utf-8")
                    pending_path.rename(destination)
                self._seen.add(identity)
                if not normalized_name:
                    self._last_unknown[group] = captured_at
                return destination
        except (OSError, ValueError, TypeError, OverflowError, AttributeError, cv2.error):
            LOGGER.warning("待核对样本保存失败", exc_info=True)
            return None
