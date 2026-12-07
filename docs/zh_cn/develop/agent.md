# AgentServer 编写指引

> [!NOTE]
> Agent 属于 MaaFramework 的高级功能之一。在学习本章节以前请确保你已经掌握以下技能，否则请先学习[基础](https://maafw.com/docs/1.1-QuickStarted/)的编写方法。
>
> - 至少熟练掌握一门编程语言，并理解面向对象的实现方法。
> - 至少用 `Pipeline` 编写过一个完整的可用`通用UI` 执行的任务链，了解 `ProjectInterface 协议`和 `Pipeline`。
> - 本教程推荐使用 VSCode 进行编写。

本教程使用 Python 编写 AgentServer 示例。如果你有面向对象编程的经验，也可选用[任意 MaaFramework 支持的编程语言](https://github.com/MaaXYZ/MaaFramework/blob/main/docs/zh_cn/2.1-%E9%9B%86%E6%88%90%E6%96%87%E6%A1%A3.md)来实现，将示例代码套用到其他语言是一件很容易的事。

> [!TIP]
>
> 本教程可能会使用到 Python 的某些高级特性。如果你正在使用其他的编程语言，请查阅[源码](https://github.com/MaaXYZ/MaaFramework/blob/main/docs/zh_cn/2.1-%E9%9B%86%E6%88%90%E6%96%87%E6%A1%A3.md)以了解某些特殊写法的差异。

_（本篇为编写基础指引，仅介绍 custom recognition 和 custom action 的编写方法，如需了解更多，请参考 [其他内容](#其他内容)）_

## ProjectInterface

要使用 AgentServer 首先要在 interface.json 中补充相关的字段。

```json
{
    ...
    "agent": {
        // 执行命令，可以是 interface.json 所在目录的相对位置，也可以是Path中已有的路径
        "child_exec": "python",
        // 命令的参数
        "child_args": [
            "./agent/main.py"
        ]
    },
    ...
}
```

若按以上内容进行填写，则通用 UI 在启动时会尝试执行 `python ./agent/main.py`。（CWD为 interface.json 所在目录）

## 内容编写

本文使用 [shop_action.py](../../../agent/shop_action.py) 中的自定义识别和 [my_action.py](../../../agent/my_action.py) 中的动作示例进行讲解。

在开始前，请确保你已经安装了 Python 依赖。

```bash
pip install MaaFw
```

> [!CAUTION]
> **千万不要装错了！**

### 自定义识别

#### 基本结构

实际例子见 [shop_action.py](../../../agent/shop_action.py) 中的 `BudgetShopBranch`。它根据当前搜牌会话的 `route`，判断是否进入指定分支。

```python
import json

from maa.agent.agent_server import AgentServer
from maa.custom_recognition import CustomRecognition


# 以下节选自 shop_action.py；SESSIONS 是该模块中保存任务会话的字典。
@AgentServer.custom_recognition("budget_shop_branch")
class BudgetShopBranch(CustomRecognition):
    def analyze(self, context, argv):
        session = SESSIONS.get(argv.task_detail.task_id)
        branch = json.loads(argv.custom_recognition_param or "{}").get("branch")
        hit = session is not None and session.route == branch
        return CustomRecognition.AnalyzeResult(
            box=(0, 0, 1, 1), detail={"branch": branch}
        ) if hit else None
```

当 pipeline 检查 `BudgetShopBuy` 节点时，框架会按注册名调用 `BudgetShopBranch.analyze()`。命中时返回 `AnalyzeResult`，未命中时返回 `None`。下面节选识别配置，完整节点见 [budget_shop.json](../../../assets/resource/pipeline/budget_shop.json)。

```json
{
    "BudgetShopBuy": {
        "recognition": "Custom",
        "custom_recognition": "budget_shop_branch",
        "custom_recognition_param": {
            "branch": "buy"
        }
    }
}
```

如果需要向自定义识别传入参数，可以在 pipeline 中填写 `custom_recognition_param`。Python 侧收到的 `argv.custom_recognition_param` 是 JSON 字符串，需要自行解析：

```python
param = json.loads(argv.custom_recognition_param or "{}")
branch = param.get("branch")
```

这里的 `branch` 为 `"buy"`。只有当前任务的会话也处于 `buy` 路线时，这个识别器才会命中。

#### 高级用法

请参考[其他内容](#其他内容)）

### 自定义动作

#### 基本结构

完整内容请参考 [my_action.py](../../../agent/my_action.py)。

```python
# my_action.py
...


@AgentServer.custom_action("click_target")
class ClickTargetAction(CustomAction):
    def run(
        self,
        context: Context,
        argv: CustomAction.RunArg,
    ) -> bool:

        # dosomething...

        return True
```

下面以 `ClickTarget` 作为示例节点名，框架会按注册名调用 `ClickTargetAction` 的 `run` 方法。

```json
{
    ...
    "ClickTarget": {
        ...
        "action": "Custom",
        "custom_action": "click_target",
        "custom_action_param": {
            "target": [10, 20]
        }
    }
}
```

#### 高级用法

请参考[其他内容](#其他内容)）

### 方法注册

在启动 AgentServer 前，需要先将方法注册到 AgentServer 中。本项目在选择原生库并核对版本后，由 `load_agent()` 导入对应模块。完整启动步骤见 [main.py](../../../agent/main.py)。

```python
# main.py（节选）
def load_agent(native_dir):
    ...  # 核对 MaaFramework 版本
    import my_action
    import shop_action
    ...
    return AgentServer, Tasker


def main():
    ...
    native_dir = configure_native_dir(args.native_dir)
    agent_server, _ = load_agent(native_dir)
    agent_server.start_up(args.socket_id)
    try:
        agent_server.join()
    finally:
        agent_server.shut_down()


if __name__ == "__main__":
    main()
```

<details>
  <summary><b>原理说明</b></summary>

```python
# my_action.py
...


@AgentServer.custom_action("click_target")
class ClickTargetAction(CustomAction): ...
```

虽然没有在 `main.py` 中进行显式调用，但这里利用了 Python 的特性，在导入时会自动执行 `my_action.py` 中的 `@AgentServer.custom_action` 装饰器，将 `ClickTargetAction` 注册到 `AgentServer` 中。

</details>

## 调试

> [!WARNING]
>
> 本教程推荐使用 VSCode 并安装 [Maa Pipeline Support 插件](https://marketplace.visualstudio.com/items?itemName=nekosu.maa-support) 进行调试，如果你正在使用 VSCode 以外的编辑器，请查阅其他[开发工具](https://github.com/MaaXYZ/MaaFramework#%E5%BC%80%E5%8F%91%E5%B7%A5%E5%85%B7)的文档。

在 VSCode 里通过 [Maa Pipeline Support 插件](https://marketplace.visualstudio.com/items?itemName=nekosu.maa-support) 正常启动 pipeline 调试即可。**无需手动启动 AgentServer**

<details>
  <summary><b>关于使用其他调试工具的差异</b></summary>

目前只有 [Maa Pipeline Support 插件](https://marketplace.visualstudio.com/items?itemName=nekosu.maa-support)支持在运行 pipeline 时自动启动 `debug session` 并自动插入 `socket id`。若要使用其他开发工具调试，请手动启动 AgentServer 并传入 socket id。

> [!TIP]
>
> 如果你看不懂上面这句话，那我建议你还是用 [Maa Pipeline Support 插件](https://marketplace.visualstudio.com/items?itemName=nekosu.maa-support)进行开发会更好。
</details>

## 打包

我们不能保证所有用户的电脑上都已经安装好了 Python，因此推荐的做法是直接在打包时附带上[便携式 Python 解释器](https://docs.python.org/zh-cn/3/using/windows.html#the-embeddable-package)以及需要用到的依赖。（由于打包后命令执行的对象与开发时不同，所以还要**在打包时修改** interface.json 中 agent 的 exec 字段）

具体流程可以参考这几个文件： [ci 配置文件](https://github.com/duorua/narutomobile/blob/19cc32fc81ef53da2476540c48a60b72f0e07f6a/.github/workflows/install.yml#L148)、[安装 Python](https://github.com/duorua/narutomobile/blob/main/tools/ci/setup_embed_python.py)、[安装依赖](https://github.com/duorua/narutomobile/blob/main/tools/ci/download_deps.py)、[修改interface.json](https://github.com/duorua/narutomobile/blob/55ab710e3293bdbcee8cfb696f4607bfefc2e0c1/tools/ci/install.py#L153)

> [!WARNING]
>
> 如果你正在使用其他编译型语言，请考虑编译链和调用包的跨平台能力。

## 其他内容

有关 AgentServer 的更多调用方法请参考[集成接口一览](https://github.com/MaaXYZ/MaaFramework/blob/main/docs/zh_cn/2.2-%E9%9B%86%E6%88%90%E6%8E%A5%E5%8F%A3%E4%B8%80%E8%A7%88.md)或[接口源码](https://github.com/MaaXYZ/MaaFramework/blob/main/docs/zh_cn/2.1-%E9%9B%86%E6%88%90%E6%96%87%E6%A1%A3.md)

推荐的参考项目：[M9A](https://github.com/MAA1999/M9A)（Python）、[MaaEnd](https://github.com/MaaEnd/MaaEnd)（Go）
