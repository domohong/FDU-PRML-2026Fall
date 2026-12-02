#!/usr/bin/env python3
"""Score one or more evaluation runs and print a comparison table.

The official evaluator already writes per-run summaries.  This script exists for
the part the official output does not do: slicing accuracy by ``qa_type`` /
``qa_level`` / ``plot_level``, counting format compliance, and putting several
runs side by side so a base-vs-tuned delta is readable at a glance.

Scoring calls the official ``evaluation/answers.py`` helpers, so a number here
matches ``evaluate.py`` exactly.  Nothing is written except the optional
``--json`` dump.

Usage (from FinalProject/topic2-vlm-games):

  python ours/analysis/report_run.py outputs/baseline outputs/sft-cot
  python ours/analysis/report_run.py outputs/* --json outputs/compare.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve()
TOPIC_DIR = HERE.parents[2]
sys.path.insert(0, str(TOPIC_DIR / "evaluation"))

from answers import answer_details  # noqa: E402  (official scoring rules)


def load_run(run: Path) -> list[dict]:
    rows: list[dict] = []
    for path in sorted((run / "games").glob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"no per-game jsonl under {run}/games")
    return rows


def summarize(rows: list[dict]) -> dict:
    total = len(rows)
    scored = [answer_details(row) for row in rows]
    correct = sum(1 for d in scored if d["correct"])
    relaxed = sum(1 for d in scored if d["relaxed_correct"])

    def bucket(key: str) -> dict:
        groups: dict[str, list] = defaultdict(list)
        for row, detail in zip(rows, scored):
            groups[str(row.get(key))].append(detail["correct"])
        return {k: {"n": len(v), "acc": sum(v) / len(v)} for k, v in sorted(groups.items())}

    return {
        "run": str(rows[0].get("_run", "")),
        "n": total,
        "acc": correct / total,
        "relaxed_acc": relaxed / total,
        "missing": sum(1 for d in scored if d["answer_form"] == "missing") / total,
        "final_json": sum(1 for d in scored if d["final_line_json"]) / total,
        "by_game": bucket("game_name"),
        "by_qa_type": bucket("qa_type"),
        "by_qa_level": bucket("qa_level"),
        "pred_labels": Counter(d["model_answer"] for d in scored).most_common(6),
    }


def fmt(pct: float | None) -> str:
    return "-" if pct is None else f"{pct * 100:.1f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    summaries = []
    for run in args.runs:
        summary = summarize(load_run(run))
        summary["run"] = run.name
        summaries.append(summary)

    header = "| slice | n | " + " | ".join(s["run"] for s in summaries) + " | Δ vs first |"
    print(header)
    print("| --- | --- | " + " | ".join("---" for _ in summaries) + " | --- |")

    def line(label: str, n: int, values: list[float | None]) -> None:
        delta = "-"
        if len(values) > 1 and values[0] is not None and values[-1] is not None:
            delta = f"{(values[-1] - values[0]) * 100:+.1f}"
        cells = " | ".join(fmt(v) for v in values)
        print(f"| {label} | {n} | {cells} | {delta} |")

    total_n = summaries[0]["n"]
    line("**overall**", total_n, [s["acc"] for s in summaries])
    line("relaxed", total_n, [s["relaxed_acc"] for s in summaries])
    line("final-line JSON", total_n, [s["final_json"] for s in summaries])
    line("missing answer", total_n, [s["missing"] for s in summaries])
    print()

    for key in ("by_game", "by_qa_type", "by_qa_level"):
        slices = sorted({k for s in summaries for k in s[key]})
        for name in slices:
            n = summaries[0][key].get(name, {}).get("n", 0)
            values = [s[key].get(name, {}).get("acc") for s in summaries]
            line(f"{key[3:]}:{name}", n, values)
        print()

    for s in summaries:
        print(f"{s['run']}: top predicted labels {s['pred_labels']}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"written: {args.json}")


if __name__ == "__main__":
    main()
