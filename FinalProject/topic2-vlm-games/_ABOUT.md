# topic2-vlm-games —— 选题二工作目录（我方主战场）

> 上级索引：`../_ABOUT.md`（期末项目材料）
> 本目录属**仓库内**（提交到 git）。过程记录、实验留痕、记忆一律不放在这里。

## 一、这个目录是什么

选题二「大模型的多模态游戏推理能力训练和泛化研究」的全部代码与材料。
基座 Qwen2.5-VL-3B-Instruct（**不允许 7B**），三游戏：Sokoban / Maze（域内）、Snake（域外，只测不训）。
所有实验都在本目录执行（README 明确"以下命令均在本目录执行"）。

## 二、硬性约束（违反即废）

1. 只能用给定基座训练，必须真实更新参数；LoRA 提交前须合并为完整权重。
2. **禁止**构建或使用 Snake 及相似游戏数据训练。
3. **禁止**用测试样本、答案及其衍生数据训练。
4. 所有 Sokoban/Maze 训练数据必须排除与测试集**完整游戏状态**重合的样本（`generators/state_guard.py` 复核）。
5. 调参与 checkpoint 选择只能用**自划分域内验证集**；Snake 测试集只用于域外泛化分析，不得参与选模型。
6. 评测代码与提示词不得改逻辑；解码固定 temperature=0、`max_new_tokens=4096`、原聊天模板 + 统一补充指令。
7. 测试集受 `manifest.json` 的 SHA-256 保护，**改动任何测试文件会导致评测入口直接报错**。

## 三、目录结构

| 路径 | 属主 | 作用 |
| --- | --- | --- |
| `README.md` | 老师原件 | 任务、材料、实验要求、提交与报告要求，**一切以它为准** |
| `evaluate.py` | 老师原件 | 统一评测入口（唯一合法计分途径） |
| `requirements-eval.txt` | 老师原件 | 评测环境：`ms-swift 4.5.3` / `vllm 0.24.0` / `transformers 5.16.1` / `torch 2.11.0` / `peft 0.20.0` |
| `requirements-generation.txt` | 老师原件 | Python 生成器依赖：numpy / Pillow / matplotlib；Maze 另需 JDK 17+ |
| `.gitignore` | 老师原件 | 排除 `outputs/ my-data/ models/ checkpoints/ wandb/` 及权重后缀 |
| `docs/` | 老师原件 | 三份说明：`environment.md`（环境与自检）、`evaluation.md`（参数/输出/恢复）、`data-format.md`（字段与排重） |
| `evaluation/` | 老师原件 | 推理与计分实现，见 §四.1 |
| `generators/` | 老师原件 | 数据合成：Sokoban(Python) / Maze(Java) / 排重工具 |
| `test_data/` | 老师原件 | 固定测试集 + 完整性校验，见 §四.2 |
| `ours/` | **我方新增** | 数据转换、训练/合并脚本、结果切片分析，见 `ours/_ABOUT.md` |
| `my-data/` | 我方产物 | 生成的训练数据与转好的 SFT 集（**不进 git**） |

> `docs/` `evaluation/` `generators/` `test_data/` 均为课程上游目录，**能不能改见 §八**；
> 不要往里塞我方的临时脚本或草稿，那属于 §六 的落位约定。

## 四、关键模块详解

### 4.1 `evaluation/` —— 推理与计分

| 文件 | 作用 |
| --- | --- |
| `infer.py` | 唯一的推理实现，三个子命令：`doctor`（查架构/依赖，不加载权重）、`preview`（打印模型实际收到的文本，无需 GPU）、`infer`（批量推理，vLLM 后端）。`build_prompt(sample, "qwen-json")` 定义完整提示词 |
| `answers.py` | 答案解释与比较规则（不同游戏/题型的答案形式不同：数字、字母、自由形式） |
| `scripts/evaluate_run.py` | 对一次 run 目录计分，产出 `evaluation/` 下全部汇总 |
| `scripts/score_outputs.py` | 计分核心实现 |
| `scripts/analyze_outputs.py` | 结果分析辅助 |
| `metadata.py` / `identity.py` | 运行元信息、模型内容哈希（换权重不会误复用旧结果） |

关键事实：
- 模型只收到**图片 + 问题文本（含选项）+ 补充指令**；不提供参考答案、`analysis`、状态 JSON。
- 各游戏准确率独立报告，**全部所选题目进分母**；无法解析/截断的答案不剔除，按实际输出计分。
- 汇总准确率不是课程评分公式，只作参考。

### 4.2 `test_data/` —— 固定测试集

| 内容 | 规模 |
| --- | --- |
| `games_data_test.json` | 1507 条问答：sokoban 503 / maze 504 / snake 500 |
| `games_images_test/` | 图片：sokoban 126 张（126 个完整状态）、maze 84 张（84 个状态）、snake 500 张（无状态文件） |
| `states/` | Sokoban/Maze 的完整状态 JSON；Snake 的 `state` 字段是历史元数据，**无对应文件** |
| `excluded-states.txt` | 测试状态的指纹清单，生成器据此排重 |
| `manifest.json` | 全部文件的 SHA-256，`evaluate.py` 启动前逐个校验 |

### 4.3 `generators/` —— 数据合成

| 路径 | 作用 |
| --- | --- |
| `sokoban/main.py` | 入口：`--boards N` 表示**尝试生成的棋盘数**（非题数，最终题数不固定，超时题会跳过） |
| `sokoban/sokoban.py` | 游戏与出题逻辑（48 KB，核心） |
| `sokoban/textured_sokoban.py` / `sokoban_texture_handler.py` | 图像渲染；`assets/` 为贴图 |
| `maze/generate.sh` | 入口：`generate.sh <out> <small> <medium> <large>`，默认 9×9 / 11×11 / 13×13，每棋盘约 6 题 |
| `maze/src/main/java/com/zjt/` | Java 实现：`generators/`(DataGen/ImageGen/MazeGen/StateGen)、`templates/`(六种题型)、`constants/`、`utils/` |
| `maze/lib/gson.jar` | 离线依赖，无需联网构建 |
| `state_guard.py` | **排重守门员**：按游戏名+尺寸+全格子状态比对 `excluded-states.txt`，重合则非零退出 |

两生成器默认读取 `test_data/excluded-states.txt`，在渲染出题前就拒绝重合状态。
**改生成器必须保留该检查**；自写生成器同样要保证 Sokoban/Maze 完整状态排重有效。

## 五、评测用法

```bash
# 全量评测（三游戏），--model 传基座或合并后完整模型目录
python evaluate.py --model /path/to/model --run-name baseline

# 分域/分游戏
python evaluate.py --model ... --games sokoban maze --run-name r01-indomain
python evaluate.py --model ... --games snake --run-name r01-ood

# 环境自检（不加载权重）
python evaluation/infer.py doctor --model /path/to/model
python evaluate.py --model /path/to/model --dry-run
python evaluation/infer.py preview --games sokoban maze snake --count 1

# 冒烟（每游戏 n 题，结果标记为非完整测试，不可当成绩）
python evaluate.py --model ... --limit 2 --run-name smoke
```

- `--adapter` 可挂 LoRA（`--model` 必须是其基座），开发期自测用；**提交必须合并成完整模型**。
- `--run-name` 相同且参数一致 = 续跑；参数或模型变了必须换新名，不能混用结果。
- 输出结构：`outputs/<run-name>/` 下 `protocol.json`（协议+数据+模型身份）、`manifest.json`、`launcher.log`、
  `games/<game>.jsonl`（逐题原始回答）、`timing.jsonl`、`evaluation/summary.json`、`evaluation/by_game.csv`、
  `evaluation/<game>/samples.jsonl`、`evaluation/<game>/errors.jsonl`、`evaluation/report.md`、
  `completion.json`（推理+计分成功后才有）。

## 六、数据与产物落位

| 内容 | 位置 | 进 git |
| --- | --- | --- |
| 我方生成/训练/分析脚本 | `ours/`（`data/` `train/` `analysis/`） | 是 |
| 生成的数据 | `my-data/train-sokoban`、`my-data/train-maze`（原始产物）；`my-data/sft/{cot,answer}`（训练格式 + manifest） | 否 |
| checkpoint / 合并模型 | `checkpoints/`、`models/` | 否 |
| 评测输出 | `outputs/` | 否 |
| 实验计划与结论 | 仓库外 `journal/` | — |

> 不进 git 的东西，必须在 `journal/` 留**生成命令 + 路径 + 关键校验值**，保证可复现。

## 七、当前状态（2026-12-02）

- 材料**完整**（曾误判缺失，已更正）：测试集 1507 题、两套生成器、评测链齐全。
- **两套生成器均已在本机跑通**（Sokoban + Maze），排重均 0 重合。题量比例与测试集一致：
  Sokoban 约 4 题/棋盘（测试集 503/126=4.0）、Maze 6 题/棋盘（测试集 504/84=6.0）。
- **训练数据已生成**（`my-data/`，不进 git，命令见 `ours/_ABOUT.md` §四）：
  | 数据集 | 棋盘 | 题数 | 题型/难度分布 | 排重 |
  | --- | --- | --- | --- | --- |
  | `train-sokoban` | 1000 | 3983 | TP 1500 / SP 1485 / SO 998；plot 难度 1:1:1 | overlap 0 |
  | `train-maze` | 600（200/200/200） | 3600 | TP 1800 / SP 1800；qa_level 3:2:1；plot 1:1:1 | overlap 0 |
  两游戏合计 7583 题，题型与难度比例与测试集逐项对齐（Sokoban 3:3:2，Maze 50/33/17）。
- **SFT 集已转好**：`my-data/sft/cot`（6984 训练 / 599 验证）与 `my-data/sft/answer`（同规模），
  验证集按**棋盘**整块切出，图片不跨 split；提示词由官方 `build_prompt` 生成，与测试输入一致。
- **本机 JDK**：Temurin 17.0.21.1，免安装于 `C:\Users\30839\.workbuddy\binaries\jdk-17`，
  用时 `export PATH="/c/Users/30839/.workbuddy/binaries/jdk-17/bin:$PATH"`（未写注册表、未改系统环境变量）。
- **本机 Python 用于生成**：`C:/ProgramData/anaconda3/python.exe`（3.12.15，numpy 2.4.6 / Pillow 12.3.0 / mpl 3.11.2）。
- 评测链**未跑过**：本机 4GB 显存不足以加载 3B 模型；集群 `g31` 容器已分配但**本机私钥未注册**（阻断项）。
- git：已与 `origin/main` 同步，最新提交含 `ours/` 与索引更新。

## 八、代码改动边界（三色区）

课程代码**可以改**，不必为了"不动原件"去外包一层脚本——那样既低效又难维护。按 README 的禁止条款划三区：

| 区 | 范围 | 规则 |
| --- | --- | --- |
| 🔴 禁改 | `test_data/`（题、图、状态、`excluded-states.txt`、`manifest.json`）；`evaluation/` 的推理与计分逻辑；`evaluation/infer.py` 的 `build_prompt` 提示词；`evaluate.py` 里固定的解码参数与协议字段 | README 明文「统一评测代码及提示词，不得修改其逻辑」，改了成绩无效。`test_data` 有 SHA-256 校验，改一个字节评测入口就报错 |
| 🟡 可改需记录 | `generators/`（Sokoban/Maze 生成器）、`evaluation/scripts/analyze_outputs.py` | README 明确允许改生成器、甚至换语言重写，**前提是 Sokoban/Maze 完整状态排重仍然有效**。改了什么、为什么，必须写进本节并同步 `journal/` |
| 🟢 自由 | 我方新增的训练代码、数据脚本、分析脚本、实验配置、`_ABOUT.md` | 无限制 |

判断口诀：**改完还能用官方 `evaluate.py` 跑出可比的分数吗？** 能就改；不能就说明碰到了红区。

### 已执行的黄区改动（2026-11-29，commit `0ae4ef5`）

| 文件 | 改了什么 | 为什么 |
| --- | --- | --- |
| `generators/maze/DataGen.java`、`StateGen.java` | `new FileWriter(path)` → `Files.newBufferedWriter(path, UTF_8)` | 原代码用平台默认字符集写 JSON。中文 Windows 默认 GBK，导致 `data.json` 与状态文件非 UTF-8，`state_guard` 与训练链路都读不了。Linux 行为不变，只是把隐式依赖变成显式保证 |
| `generators/maze/generate.sh` | ① `find \| xargs` → `find -exec ... +`；② 改为 `cd $ROOT` 后用 `realpath -m --relative-to` 传 ASCII 相对路径；③ classpath 分隔符按平台取 `;` / `:` | ① MSYS 的 xargs 会触发 `arg_max` 断言崩溃；② Windows JVM 不按 UTF-8 解码命令行路径，项目路径含中文会乱码 |

排重逻辑（`stateKey` / `isExcluded` / `excluded-states.txt`）**一行未动**，改后 `state_guard` 仍报 `overlap 0`。

### 其他维护约定
- 我方新建子目录，必须在本文件 §三/§六 补行，并在该子目录内建 `_ABOUT.md`。
- 改动黄区/红区边界时，本表跟着改，不留"文档说没改、代码其实改了"的情况。
