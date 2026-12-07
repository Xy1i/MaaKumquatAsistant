# Agent 运行接入

Agent 是通用客户端启动的 Python 辅助程序，负责注册自定义动作与识别器。截图测试和开始游戏仍使用原来的 pipeline。

## 启动路线

`assets/interface.json` 的 `agent` 配置 → `python -u ../agent/main.py` → 核对 SDK 与原生库版本 → 导入 `my_action` 动作示例与 `shop_action` 搜牌模块，完成注册 → 等待客户端调用。

这项配置对整个客户端生效，使用前需要安装 Python 3.10 或更新版本。源码依赖安装与自检：

```powershell
python -m pip install -r agent/requirements.txt
python -X utf8 agent/main.py --check
```

`--check` 只核对依赖、版本和注册，不连接模拟器或启动任务。正常运行时的连接标识由客户端传入，不需要手工填写。日志位于用户数据目录下的 `debug/agent/`。

## 打包

`tools/install.py` 将 Agent 复制进安装包，排除 Python 缓存，将启动路径改为 `./agent/main.py`，并根据包内 MaaFramework 的实际版本生成 SDK 依赖和 `agent/framework-version.txt`。

CI 从 MaaFramework 下载步骤的 `tag_name` 输出传入版本；本地打包也可以设置 `MAAFW_RESOLVED_VERSION`。未设置时，脚本尝试读取保留的下载包名，或在同系统、同架构下读取原生库版本。跨平台打包需要明确版本，不能加载其他平台的库。

下载的安装包使用其自身的 `agent/requirements.txt` 安装依赖。SDK、原生库或客户端版本不一致时，Agent 会给出错误并退出。

## 本地验证

```powershell
python -m pip install -r tools/requirements.txt -r agent/requirements.txt
python -X utf8 -m unittest discover -s tests -p test_agent_runtime.py -v
```

测试覆盖启动自检、进程连接与退出，以及在临时目录中验证打包路径和版本配套；不连接模拟器，不改已有的 `install/`。
