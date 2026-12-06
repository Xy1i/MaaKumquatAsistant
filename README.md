# MaaKumquatAsistant

基于 MaaFramework 的图像识别与 UI 自动化技术演示项目，使用 MuMu 模拟器及《金铲铲之战》相关界面作为演示环境。

> **使用前请阅读 [免责声明](https://github.com/Xy1i/MaaKumquatAsistant/blob/master/DISCLAIMER.md)。相关画面和任务流程仅作为技术演示样例。**

项目处于开发阶段，现有任务与后续计划如下。

| 任务 | 功能 |
| --- | --- |
| 截图测试 | 连接 MuMu，保存一张当前游戏画面的截图 |
| 点击开始游戏 | 从开始游戏界面或大厅进入商城，检查道具页的每日免费礼包，领取后返回大厅，未发现可领取礼包时返回大厅 |
| 商店识别测试 | 读取当前金币、等级及商店五个卡槽的英雄名字和实际费用，不执行购买或刷新 |
| 定额搜牌购买 | 按模式、目标英雄、金币预算和本次新增购买数量搜牌，记录日志、完整截图及首次样本 |

开始游戏流程已通过资源检查和实机测试。定额搜牌购买已加入任务列表，并通过本地模拟流程和历史截图回放；当前版本尚未进行真实对局购买验证。

## 运行准备

- Windows 系统。
- 已安装 Node.js，终端中可以使用 `npm` 和 `npx`。
- 已安装 Python 3.10 或更新版本，运行 `python -m pip install -r agent/requirements.txt` 安装自定义任务依赖。
- 已打开 MuMu 模拟器及金铲铲之战。
- 使用开始游戏任务时，游戏停留在开始游戏界面或大厅。

获取项目代码，并在项目目录运行后续命令。

```powershell
git clone https://github.com/Xy1i/MaaKumquatAsistant.git
cd MaaKumquatAsistant
```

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

运行定额搜牌购买时，先在当前对局打开弈子商店，再在通用 UI 勾选该任务，填写模式、英雄名、预算和购买数量。准备与核对方法见 [定额搜牌购买](docs/zh_cn/develop/budget_shop.md)。

## 查看日志和截图

| 运行脚本 | 日志目录 |
| --- | --- |
| 截图测试 | `debug/screenshot-test-manual` |
| 开始游戏 | `debug/start-game-manual` |
| 定额搜牌购买 | `debug/搜牌运行/<本次运行编号>/`，包含 `events.jsonl` 和完整截图 |

截图测试保存的图片位于 `debug/screenshot-test-manual/screencap/`。反馈运行问题时，请说明游戏停留在哪个页面，并附上对应日志和截图。

## 开发与贡献

任务流程位于 `assets/resource/pipeline`，识别图片位于 `assets/resource/image`。新增或修改任务时，应同时检查流程、图片和 `assets/interface.json` 的入口是否对应。

提交改动前，请阅读 [PR 规范](docs/zh_cn/develop/pull_request_guidelines.md)，其中包含分支命名、提交格式、PR 检查和合并流程。

编写任务时遵守 [任务撰写约定](docs/zh_cn/develop/task_writing_guidelines.md)，新增 PNG 遵守 [图片命名规范](docs/zh_cn/assets-READEME.md)。

MaaFramework 的接口和任务流水线说明可查阅 [官方开发文档](https://maafw.com/docs/1.1-QuickStarted/)。

## 许可证与鸣谢

本项目采用 [MIT 许可证](LICENSE)。

感谢 [MaaFramework](https://github.com/MaaXYZ/MaaFramework) 提供自动化框架，以及 [MaaPracticeBoilerplate](https://github.com/MaaXYZ/MaaPracticeBoilerplate) 提供项目基础。
