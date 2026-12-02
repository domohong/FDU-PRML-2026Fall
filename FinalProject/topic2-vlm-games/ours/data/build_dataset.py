#!/usr/bin/env python3
"""Build ms-swift SFT data from the course generators' output.

The generator writes ``data.json`` + ``images/`` + ``states/``.  Each row is one
question about one board.  This script turns those rows into ms-swift's
``messages`` format and carves a validation split at the *board* level, so no
board (and therefore no image) appears on both sides of the split.

Prompts are produced by the official ``evaluation/infer.py:build_prompt``, so
training input is byte-identical to test-time input.  Only the assistant side
differs by ``--target``:

  cot     generator analysis + one final ``{"answer": ...}`` line (default)
  answer  the final ``{"answer": ...}`` line only

Usage (from FinalProject/topic2-vlm-games):

  python ours/data/build_dataset.py \
      --data sokoban=my-data/train-sokoban \
      --data maze=my-data/train-maze \
      --out my-data/sft/cot --target cot --val-boards 60
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve()
TOPIC_DIR = HERE.parents[2]  # .../topic2-vlm-games
sys.path.insert(0, str(TOPIC_DIR / "evaluation"))

import infer  # noqa: E402  (official prompt builder; do not reimplement)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def target_text(row: dict, style: str) -> str:
    answer = json.dumps({"answer": str(row["answer"])}, ensure_ascii=False)
    if style == "answer":
        return answer
    analysis = str(row.get("analysis") or "").strip()
    return f"{analysis}\n{answer}" if analysis else answer


def record(row: dict, data_dir: Path, style: str) -> dict:
    return {
        "messages": [
            {"role": "user", "content": infer.build_prompt(row, "qwen-json")},
            {"role": "assistant", "content": target_text(row, style)},
        ],
        "images": [str((data_dir / row["image"]).resolve())],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", action="append", required=True,
                        help="game=directory, repeatable")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--target", choices=("cot", "answer"), default="cot")
    parser.add_argument("--val-boards", type=int, default=60,
                        help="boards held out per game for validation")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    train_rows: list[dict] = []
    val_rows: list[dict] = []
    manifest = {"target_style": args.target, "seed": args.seed,
                "val_boards_per_game": args.val_boards, "games": {}}

    for spec in args.data:
        game, _, raw = spec.partition("=")
        data_dir = (TOPIC_DIR / raw).resolve() if not Path(raw).is_absolute() else Path(raw)
        data_file = data_dir / "data.json"
        rows = json.loads(data_file.read_text(encoding="utf-8"))

        boards = sorted({row["state"] for row in rows})
        rng.shuffle(boards)
        val_boards = set(boards[: args.val_boards])
        if not val_boards:
            raise SystemExit(f"{game}: cannot hold out validation boards")

        n_train = n_val = 0
        for row in rows:
            into = val_rows if row["state"] in val_boards else train_rows
            into.append(record(row, data_dir, args.target))
            n_train += row["state"] not in val_boards
            n_val += row["state"] in val_boards

        manifest["games"][game] = {
            "source": str(data_dir),
            "data_json_sha256": sha256(data_file),
            "boards": len(boards),
            "val_boards": len(val_boards),
            "questions": len(rows),
            "train_questions": n_train,
            "val_questions": n_val,
            "qa_type": dict(Counter(r["qa_type"] for r in rows)),
            "qa_level": dict(Counter(r["qa_level"] for r in rows)),
            "plot_level": dict(Counter(r["plot_level"] for r in rows)),
        }

    rng.shuffle(train_rows)
    for name, items in (("train", train_rows), ("val", val_rows)):
        path = args.out / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for item in items:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    manifest["totals"] = {"train": len(train_rows), "val": len(val_rows)}
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest["totals"] | {"out": str(args.out),
                                           "games": list(manifest["games"])},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
