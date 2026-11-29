# FDU-PRML-2026Fall —— 课程仓库

> 上级索引：`../_ABOUT.md`（项目总览、两条铁律、工作原则）
> 本文件只描述**本仓库**的构成。本目录是**仓库内**，内容会 push 到 GitHub。

## 基本信息

- **远程仓库**：<https://github.com/domohong/FDU-PRML-2026Fall.git>（分支 `main`）
- **性质**：复旦大学 2026 年秋《模式识别与机器学习》课程材料仓库，含各次作业与期末项目
- **上游来源**：课程提供。`README.md`、各选题 `README.md`、`evaluate.py` 等属**老师原件，不得改动**；
  我方新增内容以 `_ABOUT.md` 及新建目录区分，不覆盖原件

## 内部构成

| 路径 | 类型 | 内容 |
| --- | --- | --- |
| `README.md` | 老师原件 | 仓库总说明，指向期末项目材料 |
| `.gitignore` | 老师原件 | 仅排除作业答案（`Assignment*/...`），不排除期末项目产物 |
| `FinalProject/` | 老师原件 | 期末项目材料入口 → 见 `FinalProject/_ABOUT.md` |

> 注：`Assignment1/`、`Assignment2/` 在 `.gitignore` 中被提及但当前目录不存在，属历史遗留配置。

## 当前状态（2026-11-29）

- 本地仓库**已初始化**：`git init -b main`，`origin` 已指向上述远程；git 身份为 `domohong <domohong@outlook.com>`。
- 尚未 commit / push；远程仍不可达（`schannel: server closed abruptly`），需代理。
- 仓库内目前只有期末项目选题二的材料（内容完整）。

## 维护约定

- 本文件随仓库提交，属**我方新增文件**；上游若更新材料，只需在此表补行。
- **课程代码可以直接改**（这是 fork 到自己账户的仓库），无需为了"不动原件"去外包脚本。
  红线只有一条：README 明文禁止的部分——评测代码与提示词逻辑、测试集及其校验文件。详见
  `FinalProject/topic2-vlm-games/_ABOUT.md` §八 的三色区。
- 我方代码、脚本、笔记按归属就近放置：代码进 `FinalProject/topic2-vlm-games/` 下相应子目录，
  过程记录与记忆**一律放仓库外**（`../../journal/`、`../../.workbuddy/`）。
