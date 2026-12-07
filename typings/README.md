# 本地类型声明

这里保存当前 Agent 入口及注册示例用到的 MaaFw 类型声明，对照版本为 `agent/requirements.txt` 中的 `MaaFw 5.16.1`。

`.vscode/settings.json` 的 `python.analysis.stubPath` 指向此目录，Pylance 检查代码时优先读取这些 `.pyi` 文件。程序运行时仍导入安装的 MaaFw，不需要把此目录加入 `PYTHONPATH`，也不需要复制到安装包。

当前只覆盖 `Library.version`、`Tasker.set_log_dir`、`Tasker.controller`、`TaskerEventSink.on_raw_notification`，以及 `AgentServer` 的启动、等待、关闭、动作和识别注册、`add_tasker_sink` 接口。搜牌任务通过结束通知清理会话；其余模块继续使用 MaaFw 源码提供的信息，这不是整个 SDK 的完整声明。

声明中引用的 `CustomAction`、`CustomRecognition`、`Controller`、`EventSink` 继续采用 SDK 源码里的类型标注。它们尚无标准声明文件，对应提示只在这两份声明文件中保留为警告，其他类型检查规则不变。通知中的 `details: dict[str, Any]` 与 SDK 的真实回调签名一致，内容由通知类型决定。

使用这些模块的其他接口，或升级 MaaFw 时，应核对实际源码并补充声明。`.pyi` 会替代对应模块的类型信息，不能仅为消除提示而编造参数、返回值，或统一写成 `Any`。

`onnxruntime/__init__.pyi` 只补充候选比对使用的 `SessionOptions`、`InferenceSession` 和输入名称接口，按本机 ONNX Runtime 1.24.4 核对。`run()` 的输出声明为 `Sequence[object]`，由调用代码检查它是否为预期的概率张量；这不是整个 ONNX Runtime 的完整声明。
