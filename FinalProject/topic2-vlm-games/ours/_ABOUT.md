# ours —— 我方新增代码（数据 / 训练 / 分析）

> 上级索引：`../_ABOUT.md`（选题二工作目录）
> 属**仓库内**（进 git）。这里只放可复现的代码与配置，不放数据、权重、实验记录。

## 一、这个目录是什么

课程仓库里原本没有训练与数据转换代码（README：不提供训练代码或教程）。本目录是补齐的那一层：
把 `generators/` 的产物变成可训的数据、给出训练与合并的执行脚本、把评测输出切成可分析的报表。

红线：**不改评测**。这里所有脚本只读 `evaluation/`，不写它——提示词、计分规则一律调用官方实现，
保证训练输入与测试输入字节一致、分数与 `evaluate.py` 一致。

## 二、内部构成

| 路径 | 作用 |
| --- | --- |
| `data/build_dataset.py` | 生成器 `data.json` → ms-swift `messages` jsonl；按**棋盘**切验证集；提示词直接调用 `evaluation.infer.build_prompt` |
| `data/make_cvset.py` | R09：用**模拟器**（不用 solver）生成候选验证数据——`SimTraj`（6–12 步逐步投影，遇非法即停）与 `PickOption`（maze 5 选 1 / sokoban 8 选 1，逐项裁定），并回放 800 条官方模板题；按棋盘整块切 val |
| `train/sft_lora.sh` | ms-swift LoRA SFT。冻结 ViT、gradient checkpointing、按 `eval_loss` 选 ckpt（只用域内验证集，符合要求） |
| `train/merge_lora.sh` | `swift export --merge_lora true` 合并为完整 HF 权重，并断言产物里没有残留 `adapter_config.json` |
| `analysis/report_run.py` | 读 `outputs/<run>/games/*.jsonl`，按 game / qa_type / qa_level 切片，多 run 并列给 Δ；计分调用 `evaluation.answers` |
| `analysis/eval_val.py` | R09 私有验证评测：同一 ms-swift `VllmEngine`（温度 0 / 4096）跑 `val_gt.jsonl`；SimTraj 给逐步精确率与答案一致率，PickOption 调官方 `answer_details` 计分并查 label 合法率 |
| `patches/planning-mc-choice.patch` | 集群上对 `synth/tasks/planning.py` 的补丁：把 sokoban 最优步数题改成八选一，与测试的 `number_label` 契约对齐。附原因与验证方法 |

## 三、数据契约

`build_dataset.py --target` 有两种助手侧内容：

| 取值 | 助手输出 | 用途 |
| --- | --- | --- |
| `cot`（默认） | 生成器的 `analysis` + 末行 `{"answer": "..."}` | 与测试提示词"请逐步推理，最后给一行 JSON"对齐 |
| `answer` | 只有末行 `{"answer": "..."}` | 消融：CoT 到底有没有用 |

用户侧内容 = `"<image>\n" + question + 官方补充指令`，由 `build_prompt` 生成，不手抄。
验证集按 `state`（棋盘）整块切出，图片不会跨 split——这是"域内验证集"合法的前提。

## 四、命令

```bash
# 1) 造数据（CPU，本机即可）
python generators/sokoban/main.py --boards 1000 --output my-data/train-sokoban
bash  generators/maze/generate.sh  my-data/train-maze 200 200 200
python generators/state_guard.py my-data/train-sokoban/data.json   # overlap 必须为 0

# 2) 转训练格式（CoT 与直答各一份）
python ours/data/build_dataset.py --data sokoban=my-data/train-sokoban \
    --data maze=my-data/train-maze --out my-data/sft/cot    --target cot
python ours/data/build_dataset.py --data sokoban=my-data/train-sokoban \
    --data maze=my-data/train-maze --out my-data/sft/answer --target answer

# 3) 训练 / 合并（GPU 节点）
DATA=my-data/sft/cot OUT=outputs/sft-cot bash ours/train/sft_lora.sh
CKPT=outputs/sft-cot/<run>/checkpoint-N OUT=outputs/merged-cot bash ours/train/merge_lora.sh

# 4) 评测（官方入口）+ 切片报表
python evaluate.py --model outputs/merged-cot --run-name sft-cot
python ours/analysis/report_run.py outputs/baseline outputs/sft-cot
```

## 五、状态与待办

- **R09 CV-Set**：`data/make_cvset.py` 已产出 `my-data/cvset/`（P1 2951/249、P2 5161/439、val_gt 382）；
  `analysis/eval_val.py` 的 `simtraj`/`pickoption` 已实跑（p1c val：SimTraj item_acc 43.75%，负例 0%）。
  R09 已按止损停止，P2 数据未用于训练；集群侧对应 `~/working_dir/ours_cv/`。
- **探针**：`data/make_probe.py` 产 `my-data/probe/probe_gt.jsonl`（460 条 cell_wall + move_legal）；`eval_val.py --tasks probe`
  支持 `--val-file` 与 `probe` 计分。结果：base3 76.96% / p1c 69.57%，但模型自打 Walls 表 119–120/120 正确（见 `journal/R09 §12`）。
- `build_dataset.py` 已在本机跑通（6984 训练 / 599 验证，两版）。
- `report_run.py` 已用合成结果自测（全对 / 全错 / 一半三组，切片数字符合预期）。
- `sft_lora.sh` / `merge_lora.sh` **未在集群验证**：ms-swift 4.5.3 的参数名以 `swift sft --help` 为准，
  若报未知参数，改脚本而不是改数据。
- 未做：多机 / 多卡 `--deepspeed`（LoRA 3B 单卡 24 GB 够用，暂不需要）。
