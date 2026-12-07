"""MaaFw 5.16.1：日志设置及当前动作示例使用的控制器属性。"""

# Controller 沿用 SDK 源码中的类型；缺少发布声明仍保留警告。
# pyright: reportMissingTypeStubs=warning

from pathlib import Path

from maa.controller import Controller


class Tasker:
    @staticmethod
    def set_log_dir(path: Path | str) -> bool: ...

    @property
    def controller(self) -> Controller: ...
