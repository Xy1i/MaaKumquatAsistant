# PR 规范

本文档用于说明向 MaaKumquatAsistant 提交 Pull Request（PR）时的基本约定。

## 基本原则

- **目标分支**：向本项目提交 PR 时，默认目标分支为 `master`。
- **主分支更新**：所有改动通过 PR 合并到 `master`，包括功能、修复、文档和依赖更新。禁止直接向远程 `master` 推送提交。
- **范围单一**：一个 PR 只解决一个明确问题，避免混入无关格式化、重构或功能改动。
- **说明完整**：PR 描述应写清楚改动原因、影响范围和验证方式。
- **优先复用**：开发功能前，先确认是否已有项目代码、MaaFramework、MaaCommonAssets 或工作流配置可复用。
- **自己负责**：可以使用 AI 辅助，但提交者必须理解并能解释 PR 中的关键改动。

## 分支与提交

### 分支命名

任务分支使用以下格式：

| 类型 | 示例 | 适用场景 |
| ------ | ------ | ---------- |
| `feature/<name>` | `feature/add-task` | 新增功能、任务或更新资源 |
| `hotfixs/<name>` | `hotfixs/check-workflow` | 修复 Bug |
| `docs/<name>` | `docs/pr-guidelines` | 文档改动 |
| `chore/<name>` | `chore/update-deps` | 依赖更新 |

### 分支使用流程

以下以 `feature/add-task` 为例，实际使用时替换为本次任务的分支名。每个独立任务使用自己的分支。

1. 开始新任务前，先处理好当前工作区未提交的改动，再切换到本地 `master`，从 GitHub 拉取最新代码，并创建任务分支。

   ```powershell
   git switch master
   git pull --ff-only origin master
   git switch -c feature/add-task
   ```

   此处的 `pull` 将远程更新拉到本地。

2. 在任务分支上开发和验证，仅暂存本次任务相关的文件，检查暂存区改动后再提交。提交说明遵循下方的格式约定。
3. 开发期间，如果 `master` 有新提交且当前任务需要这些更新，在当前任务分支上执行以下命令，将主分支的更新合入任务分支。有冲突时，解决冲突并完成合并提交，再验证合并后的代码。

   ```powershell
   git fetch origin
   git merge origin/master
   ```

4. 推送前，使用 `git branch --show-current` 确认当前处于任务分支。首次推送时明确指定该任务分支，并建立远程跟踪关系。

   ```powershell
   git push -u origin feature/add-task
   ```

5. 在 GitHub 创建 PR，来源分支选择 `feature/add-task`，目标分支选择 `master`。PR 中说明改动原因、内容和验证结果。
6. 根据 review 意见继续在同一任务分支修改、验证和提交，再推送到同名远程分支，已有 PR 会自动更新。

   ```powershell
   git push origin feature/add-task
   ```

7. 确认改动、检查结果和评审通过后，在 GitHub 的 PR 页面执行合并，使改动进入远程 `master`。禁止在本地将任务分支合并到 `master` 后直接推送。
8. PR 合并后，切换到本地 `master`，拉取 GitHub 上已合并的代码。

   ```powershell
   git switch master
   git pull --ff-only origin master
   ```

   随后删除已完成任务的本地分支和 GitHub 上的远程分支。下一个任务继续从最新的 `master` 创建新分支。

### master 分支保护

仓库管理员应在 GitHub 配置分支规则，让 GitHub 拦截直接推送到 `master` 的操作。

1. 在仓库的 `Settings` 中打开 `Rulesets`，创建 `New branch ruleset`。
2. 将规则的目标分支设置为 `master`，并将执行状态设置为 `Active`。
3. 启用 `Require a pull request before merging`，要求改动通过 PR 合并。
4. 将 `Bypass list` 保持为空，使管理员和其他协作者也遵守这条规则。

文档中的约定需要配合已生效的 GitHub 规则才能实现直接推送拦截。规则设置与绕过权限的说明可参考 [GitHub 官方文档](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/creating-rulesets-for-a-repository)。

### PR 自动格式检查

`.github/workflows/pr_policy.yml` 合并到 `master` 后，会在 PR 创建、重新打开、更新标题或描述、修改目标分支、推送新提交及转为待评审时检查最新的 PR 信息。

以下任一情况会导致机器人留言说明原因，并自动关闭 PR。

- 目标分支为 `master` 以外的分支。
- 来源分支未使用 `feature/`、`hotfixs/`、`docs/` 或 `chore/` 前缀，或者前缀后没有填写具体名称。来源分支直接使用 `master` 也会被关闭。
- 标题未使用下方规定的类型和格式，缺少简短说明，或者说明末尾带有句号。
- PR 描述为空。

修正标题、描述或目标分支后，可以重新打开 PR，机器人会重新检查。来源分支名称不合规时，使用符合规范的分支新建 PR。改动范围、说明是否充分以及代码质量由 review 和资源检查确认。

### 提交信息

```text
<type>(<scope>): <subject>
```

`type` 使用 `feature`（新增功能、任务或更新资源）、`hotfixs`（修复 Bug）或 `docs`（文档改动）。依赖更新使用 `chore(deps)`。

示例：

```text
feature: 添加大橘大利任务
hotfixs(ci): 修复资源检查触发路径
docs: 补充 PR 规范
chore(deps): 更新 MaaFramework 依赖版本
```

`scope` 可选，建议填写影响范围。`subject` 使用简短描述，不以句号结尾。

发版时，`.github/cliff.toml` 会将上述提交分别归入新功能、Bug 修复、文档和依赖更新。`chore(deps)` 中的 `deps` 用于标记依赖更新。

## PR 标题

PR 标题必须使用下方规定的类型和格式，并与改动内容相符，方便维护者快速判断变更类型。

| 推荐标题 | 不推荐标题 |
| ---------- | ------------ |
| `docs: 补充 PR 规范` | `update docs` |
| `hotfixs(ci): 修复资源检查触发路径` | `修一下工作流` |
| `feature: 添加示例任务配置` | `添加东西` |
| `chore(deps): 更新 MaaFramework 依赖版本` | `更新依赖` |

`feature`、`hotfixs`、`docs` 可填写 scope，例如 `hotfixs(shop): 修复商城点击`。依赖更新使用 `chore(deps)`。标题必须填写非空说明，并省略说明末尾的英文句点或中文句号。涉及不兼容改动时，可在冒号前添加 `!`，例如 `feature(api)!: 调整任务接口`。

如果 PR 仍在开发中，请使用 GitHub Draft PR，而不是在标题前长期保留 `WIP`。

## PR 描述

PR 描述至少应包含以下信息：

### 关联内容

- 关联 Issue：`Closes #123`、`Fixes #123` 或 `Related #123`
- 如果没有 Issue，请说明需求来源、复现方式或为什么需要这个改动

### 变更摘要

用 2～5 条 bullet 说明改了什么，例如：

- 更新开发文档中的配置说明
- 调整 GitHub Actions 资源检查流程
- 新增本项目的 PR 提交说明

### 验证记录

说明你做过哪些验证。不要只写“已测试”，应写清楚执行了什么、结果如何。

推荐格式：

```markdown
## 验证

- [x] 执行 `npm ci && npx @nekosu/maa-tools check`
- [x] 执行 `python tools/validate_schema.py --schema-dir deps/tools --resource-dirs assets/resource --exclude-dirs assets/resource/announcement --interface-files assets/interface.json`
- [x] 检查文档链接可正常跳转
```

### 截图、日志与素材

涉及界面、资源识别、工作流失败或 Bug 修复时，应尽量提供：

- 修改前后的行为对比
- 失败日志或 GitHub Actions 链接
- 新增或修改资源文件的路径
- 必要的截图或复现步骤

## 变更要求

### 任务与资源改动

- 坐标、ROI、模板图片等资源应遵循 MaaFramework 的 720p 基准约定。
- 新增任务或资源时，需要检查 `assets/interface.json`、`assets/resource` 与任务配置是否一致。
- 不要提交本地缓存、运行产物、调试截图或下载得到的大体积模型文件。
- 修改 schema、资源目录或工作流时，需要说明对本项目任务运行、资源加载或构建发布的影响。

### Python / 工具改动

- 保持脚本逻辑简单可读，避免引入不必要的依赖。
- 修改工具脚本后，应补充对应命令的验证结果。
- 涉及长流程或用户可中断操作时，应考虑异常处理和退出路径。

### 文档与配置改动

- 用户可见流程、项目使用方式或开发约定发生变化时，应同步更新文档。
- 依赖、构建、发布相关改动需要说明动机，并提交对应锁文件变更。
- 如果改动会影响现有配置或任务，请在 PR 描述中明确说明迁移影响。

## 提交前检查清单

提交 PR 前至少自查：

- [ ] PR 目标分支是 `master`
- [ ] 改动已推送到任务分支，等待通过本次 PR 合并
- [ ] 来源分支和 PR 标题符合自动格式检查要求，PR 描述已填写
- [ ] 变更范围单一，没有混入无关改动
- [ ] 已同步最新 `origin/master`
- [ ] 已说明变更原因、影响范围和验证结果
- [ ] 涉及资源、工作流或脚本时，已提供必要日志或复现信息
- [ ] 文档已随用户可见行为或开发约定同步更新
- [ ] 没有提交缓存、构建产物、调试文件或大体积模型文件

## 评审与合并

- 维护者可能要求补充日志、复现步骤、截图或验证记录；请在同一 PR 中继续修正。
- 如果评审意见涉及设计方向，请先回复确认方案，再继续大量改动。
- PR 被合并后，如发现后续问题，请新开 Issue 或 PR 跟进，不要在已合并 PR 中继续讨论新的无关需求。
