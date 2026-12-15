#!/usr/bin/env python3
"""Score the private R09 validation split (SimTraj + PickOption).

Runs greedy single-turn inference with the same ms-swift VllmEngine settings as
the official evaluator (temperature 0, max_new_tokens 4096) and reports:

* SimTraj    -- item accuracy (all steps + final answer exact), trace-exact
                rate, answer accuracy, and mean prefix step accuracy.
* PickOption -- label accuracy via the official evaluation/answers.py scorer,
                plus legal-label rate and final-line JSON rate.
* probe      -- yes/no accuracy of the R09 diagnostic probe (cell_wall /
                move_legal), split by game, kind and gold answer.

Usage (from the dataset dir on a GPU node):

  python eval_val.py --data-dir ~/working_dir/ours_cv/data \
      --model ~/working_dir/ours_cv/merged/p1 \
      --eval-dir ~/working_dir/examples/evaluation \
      --tasks simtraj --out ~/working_dir/ours_cv/eval/p1_val.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

STEP_RE = re.compile(
    r"^\[Step\s+(\d+)\]\s+(up|down|left|right)\s*:\s*"
    r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\s*->\s*"
    r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\s*(.*)$",
    re.IGNORECASE,
)
PUSH_RE = re.compile(
    r"pushes\s+box\s+to\s*\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", re.IGNORECASE
)


def parse_steps(text: str) -> list[dict]:
    steps = []
    for line in text.splitlines():
        m = STEP_RE.match(line.strip())
        if not m:
            continue
        step = int(m.group(1))
        direction = m.group(2).lower()
        frm = [int(m.group(3)), int(m.group(4))]
        to = [int(m.group(5)), int(m.group(6))]
        tail = m.group(7)
        if re.search(r"HITS\s+WALL", tail, re.IGNORECASE):
            status = "wall"
        elif re.search(r"BOX\s+BLOCKED", tail, re.IGNORECASE):
            status = "boxblocked"
        elif PUSH_RE.search(tail):
            status = "push"
        else:
            status = "ok"
        rec = {"step": step, "dir": direction, "from": frm, "to": to, "status": status}
        if status == "push":
            pm = PUSH_RE.search(tail)
            rec["box_to"] = [int(pm.group(1)), int(pm.group(2))]
        steps.append(rec)
    return steps


def step_tuple(s: dict):
    return (
        int(s["step"]),
        str(s["dir"]).lower(),
        tuple(s["from"]),
        tuple(s["to"]),
        s["status"],
        tuple(s["box_to"]) if s.get("box_to") else None,
    )


def pct(x, n):
    return round(100.0 * x / n, 2) if n else None


def score_simtraj(preds, parse_answer):
    by_game = defaultdict(list)
    records = []
    for p in preds:
        gt = p["gt"]
        parsed = parse_steps(p["response"])
        gold = gt["steps"]
        exact = [step_tuple(s) for s in parsed] == [step_tuple(s) for s in gold]
        k = 0
        while (k < len(gold) and k < len(parsed)
               and step_tuple(parsed[k]) == step_tuple(gold[k])):
            k += 1
        answer = parse_answer(p["response"])["value"]
        ans_ok = str(answer).strip().lower() == str(gt["answer"]).lower()
        rec = {
            "game": gt["game"], "board": gt["board"], "image": gt["image"],
            "task": "simtraj", "answer": gt["answer"], "model_answer": answer,
            "trace_exact": exact, "answer_ok": ans_ok,
            "item_correct": exact and ans_ok,
            "prefix_step_acc": k / len(gold) if gold else 0.0,
            "n_gold_steps": len(gold), "n_parsed_steps": len(parsed),
            "finish_reason": p.get("finish_reason"),
            "response": p["response"],
        }
        records.append(rec)
        by_game[gt["game"]].append(rec)

    def agg(items):
        n = len(items)
        return {
            "n": n,
            "item_acc": pct(sum(r["item_correct"] for r in items), n),
            "trace_exact": pct(sum(r["trace_exact"] for r in items), n),
            "answer_acc": pct(sum(r["answer_ok"] for r in items), n),
            "prefix_step_acc": round(
                100.0 * sum(r["prefix_step_acc"] for r in items) / n, 2
            ) if n else None,
            "truncated": sum(1 for r in items if r.get("finish_reason") == "length"),
        }

    summary = {"overall": agg(records)}
    for game, items in sorted(by_game.items()):
        summary[game] = agg(items)
        summary[game]["positive"] = agg([r for r in items if r["answer"] == "yes"])
        summary[game]["negative"] = agg([r for r in items if r["answer"] == "no"])
    return summary, records


def score_pickoption(preds, answers_mod):
    by_game = defaultdict(list)
    records = []
    for p in preds:
        gt = p["gt"]
        row = {
            "game_name": gt["game"],
            "question_id": gt["question_id"],
            "question": gt["question"],
            "options": gt["options"],
            "answer": gt["answer"],
            "response": p["response"],
            "qa_type": ("State Prediction" if gt["game"] == "maze"
                        else "Strategy Optimization"),
        }
        detail = answers_mod.answer_details(row)
        allowed = (list("ABCDE") if gt["game"] == "maze"
                   else [str(i) for i in range(1, 9)])
        raw = answers_mod.normalize_label(detail["model_answer"])
        legal = raw in allowed
        rec = {
            "game": gt["game"], "board": gt["board"], "image": gt["image"],
            "task": "pickoption", "answer": gt["answer"],
            "model_answer": detail["model_answer"],
            "correct": detail["correct"], "legal_label": legal,
            "final_line_json": detail["final_line_json"],
            "finish_reason": p.get("finish_reason"),
            "response": p["response"],
        }
        records.append(rec)
        by_game[gt["game"]].append(rec)

    def agg(items):
        n = len(items)
        return {
            "n": n,
            "acc": pct(sum(r["correct"] for r in items), n),
            "legal_label_rate": pct(sum(r["legal_label"] for r in items), n),
            "final_line_json": pct(sum(r["final_line_json"] for r in items), n),
            "truncated": sum(1 for r in items if r.get("finish_reason") == "length"),
        }

    summary = {"overall": agg(records)}
    for game, items in sorted(by_game.items()):
        summary[game] = agg(items)
    return summary, records



def score_probe(preds, parse_answer):
    records = []
    for p in preds:
        gt = p["gt"]
        answer = parse_answer(p["response"])["value"]
        ok = str(answer).strip().lower() == str(gt["answer"]).lower()
        records.append({
            "game": gt["game"], "board": gt["board"], "image": gt["image"],
            "task": "probe", "kind": gt.get("kind", ""), "answer": gt["answer"],
            "model_answer": answer, "correct": ok,
            "finish_reason": p.get("finish_reason"), "response": p["response"],
        })

    def agg(items):
        n = len(items)
        return {"n": n, "acc": pct(sum(r["correct"] for r in items), n),
                "truncated": sum(1 for r in items if r.get("finish_reason") == "length")}

    summary = {"overall": agg(records)}
    summary["by_kind"] = {}
    for kind in sorted(set(r["kind"] for r in records)):
        sub = [r for r in records if r["kind"] == kind]
        summary["by_kind"][kind] = agg(sub)
        summary["by_kind"][kind]["by_game"] = {}
        for game in sorted(set(r["game"] for r in sub)):
            gsub = [r for r in sub if r["game"] == game]
            entry = agg(gsub)
            for ans in ("yes", "no"):
                entry["gold_" + ans] = agg([r for r in gsub if r["answer"] == ans])
            summary["by_kind"][kind]["by_game"][game] = entry
    return summary, records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, required=True,
                        help="path to the official evaluation/ directory")
    parser.add_argument("--tasks", nargs="+", default=["simtraj", "pickoption"])
    parser.add_argument("--val-file", type=Path, default=None,
                        help="override val_gt.jsonl (relative image paths still "
                             "resolve against --data-dir)")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=4096)
    args = parser.parse_args()

    sys.path.insert(0, str(args.eval_dir.resolve()))
    import answers as A  # official answer parser / scorer

    val_file = args.val_file or (args.data_dir / "val_gt.jsonl")
    items = [json.loads(l) for l in val_file.open(encoding="utf-8") if l.strip()]
    items = [it for it in items if it["task"] in args.tasks]
    if not items:
        raise SystemExit("no validation items for the requested tasks")

    from swift.infer_engine import InferRequest, RequestConfig, VllmEngine

    config = json.loads((args.model / "config.json").read_text(encoding="utf-8"))
    arch = (config.get("architectures") or [None])[0]
    model_type = "qwen2_5_vl" if arch == "Qwen2_5_VLForConditionalGeneration" else None
    engine = VllmEngine(
        str(args.model),
        model_type=model_type,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        limit_mm_per_prompt={"image": 1},
        seed=0,
        max_num_seqs=args.batch_size,
    )
    request_config = RequestConfig(
        max_tokens=args.max_tokens, temperature=0.0, top_p=1.0, top_k=-1,
        presence_penalty=0.0, repetition_penalty=1.0, seed=0, stream=False,
    )
    effective = engine._prepare_generation_config(request_config)
    engine._add_stop_words(effective, request_config)

    preds = []
    for start in range(0, len(items), args.batch_size):
        batch = items[start:start + args.batch_size]
        requests = [
            InferRequest(
                messages=[{"role": "user", "content": it["prompt"]}],
                images=[str((args.data_dir / it["image"]).resolve())],
                chat_template_kwargs={"enable_thinking": False},
            )
            for it in batch
        ]
        responses = engine.infer(requests, request_config, use_tqdm=True)
        for it, resp in zip(batch, responses):
            choice = resp.choices[0]
            preds.append({
                "gt": it, "response": choice.message.content,
                "finish_reason": choice.finish_reason,
            })

    summary = {"model": str(args.model), "tasks": args.tasks,
               "data_dir": str(args.data_dir)}
    all_records = []
    for task in args.tasks:
        sub = [p for p in preds if p["gt"]["task"] == task]
        if task == "simtraj":
            summ, recs = score_simtraj(sub, A.parse_answer)
        elif task == "pickoption":
            summ, recs = score_pickoption(sub, A)
        elif task == "probe":
            summ, recs = score_probe(sub, A.parse_answer)
        else:
            continue
        summary[task] = summ
        all_records.extend(recs)

    text = json.dumps(summary, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        pred_path = args.out.with_suffix(".preds.jsonl")
        with pred_path.open("w", encoding="utf-8") as handle:
            for rec in all_records:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
