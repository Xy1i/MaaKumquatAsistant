"""OCR 不确定时，对 catalogue 的全部英雄名称进行 CTC 候选评分。"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from threading import Lock
import time

import cv2
import numpy as np

from shop_state import normalize_name


class CatalogueNameMatcher:
    MIN_MARGIN = 0.2

    def __init__(self, resource_dir: Path, mode: str = "大橘大利"):
        self.resource_dir = Path(resource_dir).resolve()
        filename = f"{mode}_英雄.csv"
        if Path(filename).name != filename or "\\" in filename:
            raise ValueError("弈子候选模式名称不能包含路径")
        catalogue = self.resource_dir / "catalogue" / filename
        try:
            with catalogue.open(encoding="utf-8-sig", newline="") as stream:
                rows = csv.DictReader(stream)
                if "名称" not in (rows.fieldnames or []):
                    raise ValueError("英雄资料表缺少名称列")
                values = [normalize_name(row["名称"] or "") for row in rows]
        except OSError as error:
            raise RuntimeError(f"无法读取英雄候选资料：{catalogue}") from error
        if not values or any(not name for name in values):
            raise ValueError("英雄候选资料中没有完整名称")
        self._names = tuple(dict.fromkeys(values))
        self.names = frozenset(self._names)
        if len(self._names) < 2:
            raise ValueError("候选评分至少需要两个不同的英雄名称")

        self.model_path = self.resource_dir / "model/ocr/rec.onnx"
        keys_path = self.resource_dir / "model/ocr/keys.txt"
        try:
            self._keys = [""] + keys_path.read_text(encoding="utf-8-sig").splitlines() + [" "]
        except OSError as error:
            raise RuntimeError(f"无法读取 OCR 字典：{keys_path}") from error
        self._character_ids = {char: index for index, char in enumerate(self._keys)}
        missing = sorted({char for name in self._names for char in name} - self._character_ids.keys())
        if missing:
            raise ValueError(f"OCR 字典缺少英雄名称用字：{''.join(missing)}")
        sequences = [[self._character_ids[char] for char in name] for name in self._names]
        self._lengths = np.asarray([2 * len(value) + 1 for value in sequences], dtype=np.int64)
        self._labels = np.zeros((len(sequences), int(max(self._lengths))), dtype=np.int64)
        self._valid = np.arange(self._labels.shape[1])[None] < self._lengths[:, None]
        for index, sequence in enumerate(sequences):
            self._labels[index, 1:self._lengths[index]:2] = sequence
        self._can_skip = np.zeros_like(self._valid)
        self._can_skip[:, 2:] = ((self._labels[:, 2:] != 0)
                                & (self._labels[:, 2:] != self._labels[:, :-2])
                                & self._valid[:, 2:])
        self._session = None
        self._input_name = None
        self._session_lock = Lock()

    def _ensure_session(self):
        if self._session is not None:
            return self._session
        with self._session_lock:
            if self._session is None:
                if not self.model_path.is_file():
                    raise RuntimeError(f"缺少弈子名称识别模型：{self.model_path}")
                try:
                    import onnxruntime as ort
                except ImportError as error:
                    raise RuntimeError("候选比对需要 onnxruntime，请安装 agent/requirements.txt") from error
                options = ort.SessionOptions()
                options.intra_op_num_threads = 1
                options.inter_op_num_threads = 1
                try:
                    session = ort.InferenceSession(str(self.model_path), options,
                                                   providers=["CPUExecutionProvider"])
                except Exception as error:
                    raise RuntimeError(f"无法加载弈子名称识别模型：{self.model_path}：{error}") from error
                self._input_name = session.get_inputs()[0].name
                self._session = session
        return self._session

    @staticmethod
    def _preprocess(crop: np.ndarray) -> np.ndarray:
        if not isinstance(crop, np.ndarray) or crop.dtype != np.uint8 or crop.size == 0:
            raise ValueError("弈子名称截图必须是非空 uint8 图像")
        if crop.ndim == 2:
            crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        elif crop.ndim == 3 and crop.shape[2] == 1:
            crop = cv2.cvtColor(crop[:, :, 0], cv2.COLOR_GRAY2BGR)
        elif crop.ndim == 3 and crop.shape[2] == 4:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGRA2BGR)
        elif crop.ndim != 3 or crop.shape[2] != 3:
            raise ValueError("弈子名称截图需要灰度、BGR 或 BGRA 图像")
        # 与 Maa 的 PP-OCRv6 识别预处理保持一致：BGR、48 高、原值127补边。
        ratio = 48 * crop.shape[1] / crop.shape[0]
        width = max(320, int(ratio))
        resized_width = min(width, math.ceil(ratio))
        resized = cv2.resize(crop, (resized_width, 48), interpolation=cv2.INTER_LINEAR)
        padded = np.full((48, width, 3), 127, dtype=np.uint8)
        padded[:, :resized_width] = resized
        normalized = (padded.astype(np.float32) / np.float32(255) - np.float32(.5)) / np.float32(.5)
        return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])

    def _ctc_probabilities(self, probabilities: np.ndarray) -> np.ndarray:
        probabilities = np.asarray(probabilities)
        if probabilities.ndim != 2 or probabilities.shape[0] == 0 or probabilities.shape[1] != len(self._keys):
            raise ValueError("OCR 模型输出与当前字典不匹配")
        # 只取候选用到的概率再计算log，避免复制整个18710字符词表。
        selected = np.asarray(probabilities[:, self._labels], dtype=np.float64)
        if not np.isfinite(selected).all() or np.any(selected < 0) or np.any(selected > 1):
            raise ValueError("OCR 模型输出的候选概率无效")
        emit = np.full(selected.shape, -np.inf)
        np.log(selected, out=emit, where=selected > 0)
        alpha = np.full(self._labels.shape, -np.inf)
        alpha[:, 0] = emit[0, :, 0]
        alpha[:, 1] = emit[0, :, 1]
        for timestep in range(1, len(probabilities)):
            one = np.full_like(alpha, -np.inf)
            one[:, 1:] = alpha[:, :-1]
            two = np.full_like(alpha, -np.inf)
            two[:, 2:] = alpha[:, :-2]
            two[~self._can_skip] = -np.inf
            alpha = np.logaddexp(np.logaddexp(alpha, one), two) + emit[timestep]
            alpha[~self._valid] = -np.inf
        rows = np.arange(len(self._names))
        final = np.logaddexp(alpha[rows, self._lengths - 1], alpha[rows, self._lengths - 2])
        return np.minimum(1., np.exp(final))

    def rank_probabilities(self, probabilities: np.ndarray) -> dict:
        """原始 CTC 整词概率；不对 catalogue 再做 softmax，也不按名称长度放大。"""
        started = time.perf_counter()
        scores = self._ctc_probabilities(probabilities)
        first, second = np.argsort(-scores, kind="stable")[:2]
        margin = float(scores[first] - scores[second])
        accepted = margin > self.MIN_MARGIN
        return {
            "accepted": accepted,
            "name": self._names[first] if accepted else "",
            "first": {"name": self._names[first], "score": float(scores[first])},
            "second": {"name": self._names[second], "score": float(scores[second])},
            "margin": margin,
            "elapsed_ms": (time.perf_counter() - started) * 1000,
        }

    def match(self, crop: np.ndarray) -> dict:
        started = time.perf_counter()
        pixels = self._preprocess(crop)
        session = self._ensure_session()
        output = session.run(None, {self._input_name: pixels})[0]
        if output.ndim != 3 or output.shape[0] != 1:
            raise ValueError("OCR 识别模型输出形状无效")
        result = self.rank_probabilities(output[0])
        result["elapsed_ms"] = (time.perf_counter() - started) * 1000
        return result
