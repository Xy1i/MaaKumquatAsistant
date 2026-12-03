"""后台保存完整截图；只处理图片和路径，不使用 Maa 上下文。"""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import cv2
import numpy as np


def _write_png(image: np.ndarray, path: Path) -> None:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError("完整截图 PNG 编码失败")
    encoded.tofile(str(path))


class ShopFrameWriter:
    """单个写盘线程，有限排队；队列满时等待，结束时不丢截图。"""

    def __init__(self, max_pending: int = 4):
        if isinstance(max_pending, bool) or not isinstance(max_pending, int) or max_pending < 1:
            raise ValueError("截图排队上限必须是正整数")
        self.max_pending = max_pending
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="shop-screenshots")
        self._pending: deque[Future] = deque()
        self._error: Exception | None = None
        self._closed = False
        self._lock = Lock()

    def _raise_error(self) -> None:
        if self._error is not None:
            raise OSError(f"完整截图保存失败：{self._error}") from self._error

    def _check_completed(self) -> None:
        while self._pending and self._pending[0].done():
            try:
                self._pending.popleft().result()
            except Exception as error:
                if self._error is None:
                    self._error = error
        self._raise_error()

    def check(self) -> None:
        with self._lock:
            self._check_completed()

    def submit(self, image: np.ndarray, path: str | Path) -> str:
        with self._lock:
            if self._closed:
                raise RuntimeError("截图写盘队列已关闭")
            self._check_completed()
            if not isinstance(image, np.ndarray) or image.size == 0:
                raise ValueError("完整截图不能为空")
            if len(self._pending) >= self.max_pending:
                try:
                    self._pending[0].result()
                except Exception as error:
                    self._error = error
                self._check_completed()
            target = Path(path)
            # 在提交线程复制，避免调用方复用/修改截图影响后台保存的画面。
            self._pending.append(self._executor.submit(_write_png, image.copy(), target))
            return str(target)

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                try:
                    while self._pending:
                        try:
                            self._pending.popleft().result()
                        except Exception as error:
                            if self._error is None:
                                self._error = error
                finally:
                    self._executor.shutdown(wait=True)
            self._raise_error()
