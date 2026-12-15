#!/usr/bin/env python3
"""Build the 0-GPU-hour diagnostic probe (R09 follow-up).

Decomposes the SimTraj failure ("model labels walls as ok") into two
single-step abilities evaluated on the same validation boards as R09:

* cell_wall  -- "Is cell (r, c) a wall?"                 (pure single-cell read)
* move_legal -- "Player is at (r, c); is moving D legal?" (local legality with
                the position GIVEN, so no state tracking is needed)

Each board contributes one yes and one no item per kind where possible.  The
output JSONL mirrors the layout of cvset/val_gt.jsonl so eval_val.py can score
it with ``--tasks probe``.

Usage (from FinalProject/topic2-vlm-games):

  python ours/data/make_probe.py --out my-data/probe/probe_gt.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
TOPIC_DIR = HERE.parents[2]  # .../topic2-vlm-games
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(TOPIC_DIR / "evaluation"))

import infer  # noqa: E402  (official prompt builder)
from make_cvset import (  # noqa: E402
    MAZE_RULES,
    SOKOBAN_INTRO,
    cap,
    load_boards,
    sok_try,
)

DIRS = ["up", "down", "left", "right"]


def maze_items(bstate: dict, rng: random.Random) -> list[dict]:
    state = bstate["state"]
    grid = state["maze"]
    rows, cols = len(grid), len(grid[0])
    pr, pc = state["playerPosition"]
    out: list[dict] = []

    walls = [(r, c) for r in range(rows) for c in range(cols) if grid[r][c] == 1]
    frees = [(r, c) for r in range(rows) for c in range(cols) if grid[r][c] == 0]
    for answer, pool in (("yes", walls), ("no", frees)):
        if not pool:
            continue
        r, c = rng.choice(pool)
        q = (f"{MAZE_RULES}\n\n**Question:** Look at the maze. Using (row, col) "
             f"coordinates, is the cell at ({r}, {c}) a blue obstacle block "
             "(a wall) that the player cannot enter? Answer yes or no.")
        out.append({"kind": "cell_wall", "answer": answer, "question": q,
                    "goal": {"row": r, "col": c}})

    legal, illegal = [], []
    for d in DIRS:
        dr, dc = {"up": (-1, 0), "down": (1, 0),
                  "left": (0, -1), "right": (0, 1)}[d]
        nr, nc = pr + dr, pc + dc
        ok = 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != 1
        (legal if ok else illegal).append(d)
    for answer, pool in (("yes", legal), ("no", illegal)):
        if not pool:
            continue
        d = rng.choice(pool)
        q = (f"{MAZE_RULES}\n\n**Question:** Suppose the player is currently at "
             f"({pr}, {pc}). Is it legal for the player to move {cap(d)}? "
             "Answer yes or no.")
        out.append({"kind": "move_legal", "answer": answer, "question": q,
                    "goal": {"row": pr, "col": pc, "dir": d}})
    return out


def sokoban_items(bstate: dict, rng: random.Random) -> list[dict]:
    state = bstate["state"]
    grid = state["grid"]
    h, w = len(grid), len(grid[0])
    px, py = state["player"]["x"], state["player"]["y"]
    boxes = {(b["x"], b["y"]) for b in state["boxes"]}
    out: list[dict] = []

    walls = [(y, x) for y in range(h) for x in range(w) if grid[y][x] == 1]
    frees = [(y, x) for y in range(h) for x in range(w) if grid[y][x] == 0]
    for answer, pool in (("yes", walls), ("no", frees)):
        if not pool:
            continue
        r, c = rng.choice(pool)
        q = (f"{SOKOBAN_INTRO}\n\n**Question:** Look at the puzzle. Using "
             f"(row, col) coordinates, is the cell at ({r}, {c}) a wall "
             "(a brown tile)? Answer yes or no.")
        out.append({"kind": "cell_wall", "answer": answer, "question": q,
                    "goal": {"row": r, "col": c}})

    legal, illegal = [], []
    for d in DIRS:
        status, _, _, _ = sok_try(grid, px, py, boxes, d)
        (legal if status in ("ok", "push") else illegal).append(d)
    for answer, pool in (("yes", legal), ("no", illegal)):
        if not pool:
            continue
        d = rng.choice(pool)
        q = (f"{SOKOBAN_INTRO}\n\n**Question:** Suppose the player is currently "
             f"at ({py}, {px}). Is it legal for the player to move {cap(d)}? "
             "(A move is legal if the target cell is not a wall and any box in "
             "front of the player can be pushed onto a free cell.) "
             "Answer yes or no.")
        out.append({"kind": "move_legal", "answer": answer, "question": q,
                    "goal": {"row": py, "col": px, "dir": d}})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=TOPIC_DIR / "my-data/probe/probe_gt.jsonl")
    parser.add_argument("--seed", type=int, default=20261215)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    manifest = json.loads(
        (TOPIC_DIR / "my-data/cvset/manifest.json").read_text(encoding="utf-8"))
    val_boards = manifest["val_boards"]

    rows = []
    for game, subdir in (("maze", "train-maze"), ("sokoban", "train-sokoban")):
        boards = {b["board"]: b for b in load_boards(TOPIC_DIR / "my-data" / subdir, game)}
        for name in val_boards[game]:
            bstate = boards[name]
            items = maze_items(bstate, rng) if game == "maze" else sokoban_items(bstate, rng)
            for it in items:
                sample = {"game_name": game, "question_id": 0,
                          "qa_type": "State Prediction", "qa_level": "Easy",
                          "question": it["question"], "answer": it["answer"]}
                rows.append({
                    "task": "probe", "kind": it["kind"], "game": game,
                    "board": name, "image": bstate["image"],
                    "answer": it["answer"], "options": [],
                    "question": it["question"], "question_id": 0,
                    "goal": it["goal"], "prompt": infer.build_prompt(sample, "qwen-json"),
                    "source": "probe",
                })
    rng.shuffle(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    from collections import Counter
    print("rows", len(rows), Counter((r["game"], r["kind"], r["answer"]) for r in rows))


if __name__ == "__main__":
    main()
