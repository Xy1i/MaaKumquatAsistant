# MaaKumquatAsistant

基于 MaaFramework 的图像识别与 UI 自动化技术演示项目，使用 MuMu 模拟器及《金铲铲之战》相关界面作为演示环境。

> **使用前请阅读 [免责声明](https://github.com/Xy1i/MaaKumquatAsistant/blob/master/DISCLAIMER.md)。相关画面和任务流程仅作为技术演示样例。**

项目处于开发阶段，当前任务入口如下。

| 任务 | 功能 |
| --- | --- |
| 截图测试 | 连接 MuMu，保存一张当前游戏画面的截图 |
| 点击开始游戏 | 从开始游戏界面或大厅进入商城，检查道具页的每日免费礼包，领取后返回大厅，未发现可领取礼包时返回大厅 |
| 商店识别测试 | 在当前对局读取金币、等级、回合及五槽英雄名字和实际价格，不点击 |
| 定额搜牌购买 | 按手填英雄名、金币预算和新增购买数量购买或刷新，达到限制后停止 |

开始游戏流程已通过资源检查和 JSON Schema 校验，重写后的实际点击、识别与领取效果仍需实机回归。新增的大橘大利基础搜牌任务通过 Python Agent 运行，使用前需安装下述依赖。

## 运行准备

- Windows 系统。
- 已安装 Node.js，终端中可以使用 `npm` 和 `npx`。
- 已安装 Python 3.10 或更新版本。客户端会启动 Python Agent，首次运行前按下方说明安装依赖。
- 已打开 MuMu 模拟器及金铲铲之战。
- 使用开始游戏任务时，游戏停留在开始游戏界面或大厅。

获取项目代码，并在项目目录运行后续命令。

```powershell
git clone https://github.com/Xy1i/MaaKumquatAsistant.git
cd MaaKumquatAsistant
```

运行源码前执行 `python -m pip install -r agent/requirements.txt`。下载的安装包使用包内的 `agent/requirements.txt`，使 Python SDK 与客户端的 MaaFramework 版本一致。Agent 启动配置对整个客户端生效；原有两个任务仍使用原来的 JSON 流程。检查与打包方式见 [Agent 运行接入](docs/zh_cn/develop/agent_runtime.md)。

两个运行脚本使用 `maactl@0.5.0`，首次执行时需要联网下载运行依赖。

## 连接 MuMu

脚本默认连接地址为 `127.0.0.1:16384`。如果你的 MuMu 实例使用其他 ADB 地址，请将以下两个脚本中 `--adb-address` 后面的值改为该实例的地址。

- [截图测试脚本](script/screenshot-test.bat)
- [开始游戏脚本](script/start-game.bat)

控制器、资源路径和任务入口在 [assets/interface.json](assets/interface.json) 中声明。资源名称为“本地资源”，加载目录为 `assets/resource`。

## 运行任务

在 PowerShell 中先运行截图测试，确认能获取模拟器画面。

```powershell
.\script\screenshot-test.bat
```

再运行开始游戏任务。

```powershell
.\script\start-game.bat
```

开始游戏任务会进入商城道具页检查每日免费礼包，执行购买、确认和奖励弹窗确认，再返回大厅。每个点击步骤最多执行四次，包括首次点击和三次重试。

运行搜牌任务前，安装 `agent/requirements.txt`，按 [基础搜牌说明](docs/zh_cn/develop/budget_shop.md) 使用。本版遇到换回合、已标定选择遮罩或无法确认的画面时停止。

## 查看日志和截图

| 运行脚本 | 日志目录 |
| --- | --- |
| 截图测试 | `debug/screenshot-test-manual` |
| 开始游戏 | `debug/start-game-manual` |

截图测试保存的图片位于 `debug/screenshot-test-manual/screencap/`。反馈运行问题时，请说明游戏停留在哪个页面，并附上对应日志和截图。

## 开发与贡献

任务流程位于 `assets/resource/pipeline`，识别图片位于 `assets/resource/image`。新增或修改任务时，应同时检查流程、图片和 `assets/interface.json` 的入口是否对应。

提交改动前，请阅读 [PR 规范](docs/zh_cn/develop/pull_request_guidelines.md)，其中包含分支命名、提交格式、PR 检查和合并流程。

编写任务时遵守 [任务撰写约定](docs/zh_cn/develop/task_writing_guidelines.md)，新增 PNG 遵守 [图片命名规范](docs/zh_cn/assets-READEME.md)。

MaaFramework 的接口和任务流水线说明可查阅 [官方开发文档](https://maafw.com/docs/1.1-QuickStarted/)。

## 许可证与鸣谢

本项目采用 [MIT 许可证](LICENSE)。

感谢 [MaaFramework](https://github.com/MaaXYZ/MaaFramework) 提供自动化框架，以及 [MaaPracticeBoilerplate](https://github.com/MaaXYZ/MaaPracticeBoilerplate) 提供项目基础。
