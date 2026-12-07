"""MaaFw 5.16.1：Agent 生命周期及自定义功能注册接口。"""

# 两个基类沿用 SDK 源码中的类型；缺少发布声明仍保留警告。
# pyright: reportMissingTypeStubs=warning

from collections.abc import Callable
from typing import TypeVar

from maa.custom_action import CustomAction
from maa.custom_recognition import CustomRecognition
from maa.tasker import TaskerEventSink


_Action = TypeVar("_Action", bound=CustomAction)
_Recognition = TypeVar("_Recognition", bound=CustomRecognition)


class AgentServer:
    @staticmethod
    def custom_action(name: str) -> Callable[[type[_Action]], type[_Action]]: ...

    @staticmethod
    def custom_recognition(
        name: str,
    ) -> Callable[[type[_Recognition]], type[_Recognition]]: ...

    @staticmethod
    def register_custom_action(name: str, action: CustomAction) -> bool: ...

    @staticmethod
    def register_custom_recognition(
        name: str, recognition: CustomRecognition
    ) -> bool: ...

    @staticmethod
    def add_tasker_sink(sink: TaskerEventSink) -> None: ...

    @staticmethod
    def start_up(identifier: str) -> bool: ...

    @staticmethod
    def join() -> None: ...

    @staticmethod
    def shut_down() -> None: ...
