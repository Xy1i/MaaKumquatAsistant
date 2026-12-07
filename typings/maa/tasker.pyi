"""MaaFw 5.16.1：日志、控制器属性及搜牌任务结束通知。"""

# Controller、EventSink 沿用 SDK 源码中的类型；缺少发布声明仍保留警告。
# pyright: reportMissingTypeStubs=warning

from pathlib import Path
from typing import Any

from maa.controller import Controller
from maa.event_sink import EventSink


class Tasker:
    @staticmethod
    def set_log_dir(path: Path | str) -> bool: ...

    @property
    def controller(self) -> Controller: ...


class TaskerEventSink(EventSink):
    def on_raw_notification(
        self, tasker: Tasker, msg: str, details: dict[str, Any]
    ) -> None: ...
