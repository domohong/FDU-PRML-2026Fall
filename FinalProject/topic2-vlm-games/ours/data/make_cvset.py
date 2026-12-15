#!/usr/bin/env python3
"""Build the R09 candidate-verification SFT set (SimTraj + PickOption + replay).

Two task families, each verified by a simulator instead of a solver:

* SimTraj    -- follow a 6-12 move sequence on the board, print the new
                position after every move, and stop at the first illegal move.
* PickOption -- 5 (maze) or 8 (sokoban) candidate move sequences.  Say for
                each option why it fails (or accepts) and output the label of
                the one that is valid.

Replay rows are sampled from the earlier official-template SFT set so the
already-learned question types are not overwritten.

Boards come from ``my-data/train-sokoban`` and ``my-data/train-maze``.  The
validation split is carved by board (60 per game), so no board image appears on
both sides.  Prompts on the user side go through the official
``evaluation/infer.py:build_prompt``; the answer label contract is checked with
``evaluation/answers.py:answer_spec``.

Usage (from FinalProject/topic2-vlm-games):

  python ours/data/make_cvset.py --out my-data/cvset
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

HERE = Path(__file__).resolve()
TOPIC_DIR = HERE.parents[2]  # .../topic2-vlm-games
sys.path.insert(0, str(TOPIC_DIR / "evaluation"))

import answers as A  # noqa: E402  (official answer contract)
import infer  # noqa: E402  (official prompt builder)

# Maze coordinates are (row, col); Sokoban coordinates are (x, y) = (col, row).
MDIR = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
SDIR = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
REV = {"up": "down", "down": "up", "left": "right", "right": "left"}

MAZE_RULES = (
    "**Rules:**\n"
    "1. This is a maze mini-game.The player needs to navigate around obstacles "
    "to reach the destination and achieve victory.\n"
    "2. The red circle represents the player, the green block is the goal and "
    "the blue blocks are obstacles.\n"
    "3. The player can only move within the white blocks.\n"
    "4. The coordinates are given in the format (row, col), where row represents "
    "the vertical position and col represents the horizontal position."
)
SOKOBAN_INTRO = (
    "This is a Sokoban puzzle where cartoon person is player, green X is target, "
    "brown box with X is box to push, brown tiles are walls, and light brown "
    "areas are movable spaces.The coordinates (x, y) in this puzzle represent "
    "the matrix format."
)


def cap(direction: str) -> str:
    return direction.capitalize()


def pos_str(p) -> str:
    return f"({p[0]}, {p[1]})"


def sok_disp(p) -> list[int]:
    """Sokoban display convention: (row, col) = (y, x), same as the official tests.

    Internally the state and the simulator use (x, y); the official question
    text and analysis show state (x=6, y=5) as "(5, 6)" and Up decreases the
    first component.
    """
    return [int(p[1]), int(p[0])]


# --------------------------------------------------------------------------
# maze simulator: coordinates (row, col)
# --------------------------------------------------------------------------

def maze_cell_ok(state: dict, r: int, c: int) -> bool:
    grid = state["maze"]
    return 0 <= r < len(grid) and 0 <= c < len(grid[0]) and grid[r][c] != 1


def maze_sim(state: dict, dirs: list[str]):
    """Simulate moves; stop at the first wall hit.  Returns (steps, all_ok)."""
    r, c = state["playerPosition"]
    steps = []
    for i, d in enumerate(dirs):
        dr, dc = MDIR[d]
        nr, nc = r + dr, c + dc
        if not maze_cell_ok(state, nr, nc):
            steps.append({"step": i + 1, "dir": d, "from": [r, c],
                          "to": [nr, nc], "status": "wall"})
            return steps, False
        steps.append({"step": i + 1, "dir": d, "from": [r, c],
                      "to": [nr, nc], "status": "ok"})
        r, c = nr, nc
    return steps, True


def maze_shortest_path(state: dict, rng: random.Random) -> list[str]:
    start = tuple(state["playerPosition"])
    goal = tuple(state["endPosition"])
    queue = deque([start])
    parent: dict[tuple[int, int], tuple[tuple[int, int], str] | None] = {start: None}
    while queue:
        cur = queue.popleft()
        if cur == goal:
            break
        moves = list(MDIR.items())
        rng.shuffle(moves)
        for d, (dr, dc) in moves:
            nxt = (cur[0] + dr, cur[1] + dc)
            if nxt not in parent and maze_cell_ok(state, *nxt):
                parent[nxt] = (cur, d)
                queue.append(nxt)
    if goal not in parent:
        raise ValueError("maze goal unreachable")
    path: list[str] = []
    cur = goal
    while parent[cur] is not None:
        prev, d = parent[cur]
        path.append(d)
        cur = prev
    return path[::-1]


def maze_legal_choice(state: dict, r: int, c: int, prev: str | None,
                      rng: random.Random) -> str:
    options = [d for d, (dr, dc) in MDIR.items() if maze_cell_ok(state, r + dr, c + dc)]
    if not options:
        raise ValueError("maze walk stuck")
    if prev and len(options) > 1:
        non_reverse = [d for d in options if d != REV[prev]]
        if non_reverse:
            options = non_reverse
    return rng.choice(options)


def maze_random_walk(state: dict, rng: random.Random, length: int) -> list[str]:
    r, c = state["playerPosition"]
    prev, dirs = None, []
    for _ in range(length):
        d = maze_legal_choice(state, r, c, prev, rng)
        dr, dc = MDIR[d]
        r, c = r + dr, c + dc
        dirs.append(d)
        prev = d
    return dirs


def maze_walk_to_wall(state: dict, rng: random.Random, crash: int,
                      total_len: int) -> list[str]:
    """Walk up to ``crash - 1`` legal steps, then hit a wall, then filler moves."""
    r, c = state["playerPosition"]
    prev, dirs = None, []
    for _ in range(max(0, crash - 1)):
        d = maze_legal_choice(state, r, c, prev, rng)
        dr, dc = MDIR[d]
        r, c = r + dr, c + dc
        dirs.append(d)
        prev = d
    bad = [d for d, (dr, dc) in MDIR.items() if not maze_cell_ok(state, r + dr, c + dc)]
    guard = 0
    while not bad and guard < 50:  # open cell without an adjacent wall
        guard += 1
        d = maze_legal_choice(state, r, c, prev, rng)
        dr, dc = MDIR[d]
        r, c = r + dr, c + dc
        dirs.append(d)
        prev = d
        bad = [x for x, (dr, dc) in MDIR.items() if not maze_cell_ok(state, r + dr, c + dc)]
    if not bad:
        raise ValueError("no wall adjacent")
    dirs.append(rng.choice(bad))
    while len(dirs) < total_len:
        dirs.append(rng.choice(list(MDIR)))
    return dirs[:max(total_len, len(dirs))]


# --------------------------------------------------------------------------
# sokoban simulator: coordinates (x, y) = (col, row)
# --------------------------------------------------------------------------

def sok_try(grid, x: int, y: int, boxes: set[tuple[int, int]], d: str):
    dx, dy = SDIR[d]
    nx, ny = x + dx, y + dy
    if not (0 <= nx < len(grid[0]) and 0 <= ny < len(grid)) or grid[ny][nx] == 1:
        return "wall", nx, ny, None
    if (nx, ny) in boxes:
        bx, by = nx + dx, ny + dy
        if (not (0 <= bx < len(grid[0]) and 0 <= by < len(grid)) or grid[by][bx] == 1
                or (bx, by) in boxes):
            return "boxblocked", nx, ny, None
        return "push", nx, ny, (bx, by)
    return "ok", nx, ny, None


def sokoban_steps(state: dict, dirs: list[str]):
    """Full Sokoban rules (boxes are pushed).  Returns (steps, all_ok)."""
    grid = state["grid"]
    x, y = state["player"]["x"], state["player"]["y"]
    boxes = {(b["x"], b["y"]) for b in state["boxes"]}
    steps = []
    for i, d in enumerate(dirs):
        status, nx, ny, box_to = sok_try(grid, x, y, boxes, d)
        if status in ("wall", "boxblocked"):
            steps.append({"step": i + 1, "dir": d, "from": [x, y],
                          "to": [nx, ny], "status": status})
            return steps, False
        step = {"step": i + 1, "dir": d, "from": [x, y], "to": [nx, ny], "status": status}
        if status == "push":
            boxes.remove((nx, ny))
            boxes.add(box_to)
            step["box_to"] = list(box_to)
        steps.append(step)
        x, y = nx, ny
    return steps, True


def sokoban_walk_sim(state: dict, dirs: list[str]):
    """Walk with boxes treated as walls (the q6 question semantics).

    Returns (status, step_number, pos) where status is ``ok``/``wall``/``box``.
    """
    grid = state["grid"]
    boxes = {(b["x"], b["y"]) for b in state["boxes"]}
    x, y = state["player"]["x"], state["player"]["y"]
    for i, d in enumerate(dirs):
        dx, dy = SDIR[d]
        nx, ny = x + dx, y + dy
        if not (0 <= nx < len(grid[0]) and 0 <= ny < len(grid)) or grid[ny][nx] == 1:
            return "wall", i + 1, (nx, ny)
        if (nx, ny) in boxes:
            return "box", i + 1, (nx, ny)
        x, y = nx, ny
    return "ok", len(dirs), (x, y)


def sokoban_bfs_walk(state: dict, rng: random.Random):
    """BFS with boxes as walls; returns (dist, parent) from the player's cell."""
    grid = state["grid"]
    boxes = {(b["x"], b["y"]) for b in state["boxes"]}
    start = (state["player"]["x"], state["player"]["y"])
    dist = {start: 0}
    parent: dict[tuple[int, int], tuple[tuple[int, int], str] | None] = {start: None}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        moves = list(SDIR.items())
        rng.shuffle(moves)
        for d, (dx, dy) in moves:
            nxt = (cur[0] + dx, cur[1] + dy)
            if (0 <= nxt[0] < len(grid[0]) and 0 <= nxt[1] < len(grid)
                    and grid[nxt[1]][nxt[0]] != 1 and nxt not in boxes
                    and nxt not in dist):
                dist[nxt] = dist[cur] + 1
                parent[nxt] = (cur, d)
                queue.append(nxt)
    return dist, parent


def reconstruct_walk(parent, start, goal) -> list[str]:
    path: list[str] = []
    cur = goal
    while parent[cur] is not None:
        prev, d = parent[cur]
        path.append(d)
        cur = prev
    return path[::-1]


def sokoban_walk_choice(state: dict, x: int, y: int, prev: str | None,
                        rng: random.Random) -> str:
    grid = state["grid"]
    boxes = {(b["x"], b["y"]) for b in state["boxes"]}
    legal = []
    for d, (dx, dy) in SDIR.items():
        nx, ny = x + dx, y + dy
        if (0 <= nx < len(grid[0]) and 0 <= ny < len(grid)
                and grid[ny][nx] != 1 and (nx, ny) not in boxes):
            legal.append(d)
    if not legal:
        raise ValueError("sokoban walk stuck")
    if prev and len(legal) > 1:
        non_reverse = [d for d in legal if d != REV[prev]]
        if non_reverse:
            legal = non_reverse
    return rng.choice(legal)


def sokoban_walk_random(state: dict, rng: random.Random, length: int,
                        start: tuple[int, int] | None = None) -> list[str]:
    x, y = start if start else (state["player"]["x"], state["player"]["y"])
    prev, dirs = None, []
    for _ in range(length):
        d = sokoban_walk_choice(state, x, y, prev, rng)
        dx, dy = SDIR[d]
        x, y = x + dx, y + dy
        dirs.append(d)
        prev = d
    return dirs


def sokoban_walk_to_crash(state: dict, rng: random.Random, kind: str,
                          crash: int, total_len: int):
    """Walk legally (boxes as walls), then bump a box or a wall; filler after."""
    grid = state["grid"]
    boxes = {(b["x"], b["y"]) for b in state["boxes"]}
    x, y = state["player"]["x"], state["player"]["y"]
    prev, dirs = None, []
    for _ in range(max(0, crash - 1)):
        try:
            d = sokoban_walk_choice(state, x, y, prev, rng)
        except ValueError:
            return None
        dx, dy = SDIR[d]
        x, y = x + dx, y + dy
        dirs.append(d)
        prev = d

    def bad_dirs():
        out = []
        for d, (dx, dy) in SDIR.items():
            nx, ny = x + dx, y + dy
            wall = (not (0 <= nx < len(grid[0]) and 0 <= ny < len(grid))
                    or grid[ny][nx] == 1)
            if kind == "wall" and wall:
                out.append(d)
            elif kind == "box" and not wall and (nx, ny) in boxes:
                out.append(d)
        return out

    bad = bad_dirs()
    guard = 0
    while not bad and guard < 12:
        guard += 1
        try:
            d = sokoban_walk_choice(state, x, y, prev, rng)
        except ValueError:
            return None
        dx, dy = SDIR[d]
        x, y = x + dx, y + dy
        dirs.append(d)
        prev = d
        bad = bad_dirs()
    if not bad:
        return None
    dirs.append(rng.choice(bad))
    target_len = max(total_len, len(dirs))
    while len(dirs) < target_len:
        dirs.append(rng.choice(list(SDIR)))
    return dirs


# --------------------------------------------------------------------------
# task builders: each returns (sample, gt, target)
# --------------------------------------------------------------------------

def simtraj_sample(game: str, question: str, answer: str) -> dict:
    return {"game_name": game, "question_id": 10, "qa_type": "State Prediction",
            "qa_level": "Medium", "question": question, "answer": answer}


def format_maze_simtraj(steps: list[dict], answer: str) -> str:
    lines = []
    for s in steps:
        head = f"[Step {s['step']}] {s['dir']}: {pos_str(s['from'])} -> {pos_str(s['to'])}"
        lines.append(head + (" ok" if s["status"] == "ok"
                             else " HITS WALL, invalid, stop"))
    lines.append(json.dumps({"answer": answer}, ensure_ascii=False))
    return "\n".join(lines)


def format_sokoban_simtraj(steps: list[dict], answer: str) -> str:
    lines = []
    for s in steps:
        head = (f"[Step {s['step']}] {s['dir']}: {pos_str(sok_disp(s['from']))}"
                f" -> {pos_str(sok_disp(s['to']))}")
        if s["status"] == "ok":
            lines.append(head + " ok")
        elif s["status"] == "push":
            lines.append(head + f" ok, pushes box to {pos_str(sok_disp(s['box_to']))}")
        elif s["status"] == "wall":
            lines.append(head + " HITS WALL, invalid, stop")
        else:
            lines.append(head + " BOX BLOCKED, invalid, stop")
    lines.append(json.dumps({"answer": answer}, ensure_ascii=False))
    return "\n".join(lines)


def display_sokoban_steps(steps: list[dict]) -> list[dict]:
    out = []
    for s in steps:
        rec = dict(s)
        rec["from"] = sok_disp(s["from"])
        rec["to"] = sok_disp(s["to"])
        if s.get("box_to"):
            rec["box_to"] = sok_disp(s["box_to"])
        out.append(rec)
    return out


def build_maze_simtraj(bstate: dict, rng: random.Random, positive: bool):
    state = bstate["state"]
    length = rng.randint(6, 12)
    if positive:
        dirs = maze_random_walk(state, rng, length)
    else:
        crash = rng.randint(1, length - 1)
        dirs = maze_walk_to_wall(state, rng, crash, length)
    steps, all_ok = maze_sim(state, dirs)
    if positive != all_ok:
        raise AssertionError(f"simtraj sign mismatch: positive={positive} all_ok={all_ok}")
    answer = "yes" if all_ok else "no"
    question = (
        f"{MAZE_RULES}\n\n**Question:** Starting at the player's position, apply this "
        f"sequence of moves one by one:\n{', '.join(dirs)}\nAfter each move, report the "
        "player's new position. If a move would leave the white area or enter a blue "
        "block, report that step as invalid and stop immediately."
    )
    sample = simtraj_sample("maze", question, answer)
    target = format_maze_simtraj(steps, answer)
    gt = {"task": "simtraj", "game": "maze", "board": bstate["board"],
          "image": bstate["image"], "answer": answer, "steps": steps,
          "positive": positive, "question": question}
    return sample, gt, target


def build_sokoban_simtraj(bstate: dict, rng: random.Random, positive: bool):
    state = bstate["state"]
    length = rng.randint(6, 12)
    if positive:
        dirs = []
        # grow one move at a time so a random walk never dead-ends into an illegal move
        for _ in range(length):
            choice = None
            for _try in range(40):
                probe = dirs + [rng.choice(list(SDIR))]
                steps, ok = sokoban_steps(state, probe)
                if ok:
                    choice = probe[-1]
                    break
            if choice is None:
                raise ValueError("sokoban board cannot extend a positive walk")
            dirs.append(choice)
    else:
        dirs = None
        crashes = list(range(1, length))
        rng.shuffle(crashes)  # uniform crash position; only degenerate boards fall back
        for crash in crashes:
            for _try in range(4):
                candidate = sokoban_walk_illegal(state, rng, crash, length)
                if candidate:
                    dirs = candidate
                    break
            if dirs:
                break
        if dirs is None:
            raise ValueError("sokoban board cannot build a negative walk")
    steps, all_ok = sokoban_steps(state, dirs)
    if positive != all_ok:
        raise AssertionError(f"sokoban simtraj sign mismatch: positive={positive}")
    answer = "yes" if all_ok else "no"
    sx, sy = state["player"]["x"], state["player"]["y"]
    question = (
        f"{SOKOBAN_INTRO}The player starts at position {pos_str([sy, sx])}. Apply this "
        "sequence of moves one by one:\n"
        f"{' → '.join(cap(d) for d in dirs)}\nAfter each move, report the player's new "
        "position. If a move would hit a wall or push a box that cannot move, report "
        "that step as invalid and stop immediately."
    )
    sample = simtraj_sample("sokoban", question, answer)
    target = format_sokoban_simtraj(steps, answer)
    gt = {"task": "simtraj", "game": "sokoban", "board": bstate["board"],
          "image": bstate["image"], "answer": answer,
          "steps": display_sokoban_steps(steps),
          "positive": positive, "question": question}
    return sample, gt, target


def sokoban_walk_illegal(state: dict, rng: random.Random, crash: int,
                         total_len: int):
    """Legal prefix under full Sokoban rules, then one illegal move + filler."""
    grid = state["grid"]
    x, y = state["player"]["x"], state["player"]["y"]
    boxes = {(b["x"], b["y"]) for b in state["boxes"]}
    prev, dirs = None, []
    for _ in range(max(0, crash - 1)):
        legal = []
        for d in SDIR:
            status, nx, ny, _ = sok_try(grid, x, y, boxes, d)
            if status in ("ok", "push"):
                legal.append((d, status, nx, ny))
        if not legal:
            return None
        if prev and len(legal) > 1:
            nr = [it for it in legal if it[0] != REV[prev]]
            if nr:
                legal = nr
        d, status, nx, ny = rng.choice(legal)
        if status == "push":
            dx, dy = SDIR[d]
            boxes.remove((nx, ny))
            boxes.add((nx + dx, ny + dy))
        x, y = nx, ny
        dirs.append(d)
        prev = d
    bad = [d for d in SDIR if sok_try(grid, x, y, boxes, d)[0] in ("wall", "boxblocked")]
    if not bad:
        # extend until an illegal move is available
        for _ in range(12):
            legal = []
            for d in SDIR:
                status, nx, ny, _ = sok_try(grid, x, y, boxes, d)
                if status in ("ok", "push"):
                    legal.append((d, status, nx, ny))
            if not legal:
                return None
            d, status, nx, ny = rng.choice(legal)
            if status == "push":
                dx, dy = SDIR[d]
                boxes.remove((nx, ny))
                boxes.add((nx + dx, ny + dy))
            x, y = nx, ny
            dirs.append(d)
            bad = [z for z in SDIR if sok_try(grid, x, y, boxes, z)[0] in ("wall", "boxblocked")]
            if bad:
                break
    if not bad:
        return None
    dirs.append(rng.choice(bad))
    while len(dirs) < total_len:
        dirs.append(rng.choice(list(SDIR)))
    return dirs


def build_maze_pickoption(bstate: dict, rng: random.Random):
    state = bstate["state"]
    goal = tuple(state["endPosition"])
    correct = maze_shortest_path(state, rng)
    dlen = len(correct)
    options = [correct]
    seen = {tuple(correct)}
    crash_steps = [1, 2, 3, 4, 5, 6, 7, 8]
    crash_weights = [47, 25, 15, 6, 3, 3, 1, 1]
    guard = 0
    while len(options) < 5:
        guard += 1
        if guard > 400:
            raise AssertionError("cannot build maze distractors")
        crash = rng.choices(crash_steps, weights=crash_weights)[0]
        length = max(crash, dlen + rng.randint(-2, 2))
        seq = maze_walk_to_wall(state, rng, crash, length)
        if tuple(seq) in seen:
            continue
        steps, all_ok = maze_sim(state, seq)
        if all_ok:  # maintain that every distractor crashes on a wall
            continue
        seen.add(tuple(seq))
        options.append(seq)

    order = list(range(5))
    rng.shuffle(order)
    labels = "ABCDE"
    answer_label = labels[order.index(0)]
    option_texts, verdicts = [], []
    for pos, idx in enumerate(order):
        seq = options[idx]
        lab = labels[pos]
        option_texts.append(f"{lab}. {', '.join(seq)}")
        steps, all_ok = maze_sim(state, seq)
        if not all_ok:
            verdicts.append(f"{lab}: step {steps[-1]['step']} hits the wall -> reject")
        elif tuple(steps[-1]["to"]) == goal:
            verdicts.append(f"{lab}: all {len(seq)} moves are legal, reaches the goal "
                            f"{pos_str(goal)} -> accept")
        else:
            verdicts.append(f"{lab}: all {len(seq)} moves are legal, ends at "
                            f"{pos_str(steps[-1]['to'])}, not the goal -> reject")
    option_block = "\n".join(option_texts)
    question = (
        f"{MAZE_RULES}\n\n**Question:** Which sequence of movements will allow the "
        f"player to reach the destination?\n\n**Options:**\n{option_block}"
    )
    sample = {"game_name": "maze", "question_id": 3, "qa_type": "State Prediction",
              "qa_level": "Medium", "question": question,
              "options": option_texts, "answer": answer_label}
    target = "\n".join(verdicts + [json.dumps({"answer": answer_label}, ensure_ascii=False)])
    gt = {"task": "pickoption", "game": "maze", "board": bstate["board"],
          "image": bstate["image"], "answer": answer_label,
          "options": option_texts, "question": question, "question_id": 3,
          "goal": list(goal)}
    return sample, gt, target


def build_sokoban_pickoption(bstate: dict, rng: random.Random):
    state = bstate["state"]
    grid = state["grid"]
    sx, sy = state["player"]["x"], state["player"]["y"]
    start = (sx, sy)
    dist, parent = sokoban_bfs_walk(state, rng)
    by_dist: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for cell, d in dist.items():
        if 2 <= d <= 9:
            by_dist[d].append(cell)
    weights = {2: 1, 3: 2, 4: 3, 5: 3, 6: 2, 7: 2, 8: 1, 9: 1}
    ks = [k for k in weights if by_dist.get(k)]
    if not ks:
        raise ValueError("sokoban board has no reachable goal in 2..9 steps")
    k = rng.choices(ks, weights=[weights[x] for x in ks])[0]
    goal = rng.choice(by_dist[k])
    correct = reconstruct_walk(parent, start, goal)

    def accepted(seq):
        status, _, p = sokoban_walk_sim(state, seq)
        return status == "ok" and p == goal

    options = [correct]
    seen = {tuple(correct)}
    guard = 0
    while len(options) < 8:
        guard += 1
        if guard > 800:
            raise ValueError("cannot build sokoban distractors")
        kind = rng.choices(["legal", "box", "wall"], weights=[70, 22, 8])[0]
        length = max(1, min(12, len(correct) + rng.choice([-1, 0, 0, 0, 0, 1])))
        if kind == "legal":
            try:
                seq = sokoban_walk_random(state, rng, length, start)
            except ValueError:
                continue
        else:
            crash = rng.randint(1, min(length, 4))
            seq = sokoban_walk_to_crash(state, rng, kind, crash, length)
            if seq is None:
                continue
        if tuple(seq) in seen:
            continue
        if accepted(seq):
            continue  # would create a second valid option
        seen.add(tuple(seq))
        options.append(seq)

    order = list(range(8))
    rng.shuffle(order)
    answer_index = order.index(0) + 1
    option_lines, option_texts, verdicts = [], [], []
    for pos, idx in enumerate(order):
        seq = options[idx]
        text = " → ".join(cap(d) for d in seq)
        option_lines.append(f"[{pos + 1}] {text}")
        option_texts.append(text)
        status, kstep, p = sokoban_walk_sim(state, seq)
        if status == "wall":
            verdicts.append(f"[{pos + 1}] step {kstep} hits the wall -> reject")
        elif status == "box":
            verdicts.append(f"[{pos + 1}] step {kstep} hits a box -> reject")
        elif p == goal:
            verdicts.append(f"[{pos + 1}] all {len(seq)} moves are legal, reaches the "
                            f"goal {pos_str(sok_disp(goal))} -> accept")
        else:
            verdicts.append(f"[{pos + 1}] all {len(seq)} moves are legal, ends at "
                            f"{pos_str(sok_disp(p))}, not the goal -> reject")
    question = (
        f"{SOKOBAN_INTRO}Treat the boxes as walls,What is the shortest sequence of "
        f"moves for human to move himself from position {pos_str([sy, sx])} to "
        f"position {pos_str(sok_disp(goal))}?\n\nOptions:\n" + "\n".join(option_lines)
    )
    sample = {"game_name": "sokoban", "question_id": 6, "qa_type": "Strategy Optimization",
              "qa_level": "Hard", "question": question,
              "options": option_texts, "answer": str(answer_index)}
    target = "\n".join(verdicts + [json.dumps({"answer": str(answer_index)}, ensure_ascii=False)])
    gt = {"task": "pickoption", "game": "sokoban", "board": bstate["board"],
          "image": bstate["image"], "answer": str(answer_index),
          "options": option_texts, "question": question, "question_id": 6,
          "goal": list(sok_disp(goal))}
    return sample, gt, target


# --------------------------------------------------------------------------
# loading / assembly
# --------------------------------------------------------------------------

def load_boards(data_dir: Path, game: str) -> list[dict]:
    rows = json.loads((data_dir / "data.json").read_text(encoding="utf-8"))
    boards: dict[str, dict] = {}
    for row in rows:
        state_rel = row["state"]
        if state_rel in boards:
            continue
        state = json.loads((data_dir / state_rel).read_text(encoding="utf-8"))
        boards[state_rel] = {
            "board": Path(state_rel).stem,
            "state": state,
            "image": f"images/{game}/{Path(row['image']).name}",
        }
    return [boards[k] for k in sorted(boards)]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_task_family(build_fn, boards: list[dict], rng: random.Random,
                      target_counts: dict[int, int], positive_flags=None):
    """Round-robin over shuffled boards until each board reaches its count."""
    pool = [b for b in boards if b["board"] not in target_counts.get("skip", set())]
    order = list(pool)
    rng.shuffle(order)
    produced = []
    total = sum(v for k, v in target_counts.items() if isinstance(k, int))
    idx = attempts = 0
    while len(produced) < total:
        bstate = order[idx % len(order)]
        idx += 1
        attempts += 1
        if attempts > total * 40:
            raise RuntimeError("too many rejected boards while building a task family")
        try:
            if positive_flags is None:
                out = build_fn(bstate, rng)
            else:
                positive = positive_flags[len(produced) % len(positive_flags)]
                out = build_fn(bstate, rng, positive)
        except ValueError:
            continue  # board cannot host this sample; try the next board
        produced.append((out, bstate))
    return produced


def to_swift_row(sample: dict, target: str, image_rel: str) -> dict:
    user = infer.build_prompt(sample, "qwen-json")
    return {"messages": [{"role": "user", "content": user},
                         {"role": "assistant", "content": target}],
            "images": [image_rel]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sokoban", type=Path,
                        default=TOPIC_DIR / "my-data/train-sokoban")
    parser.add_argument("--maze", type=Path,
                        default=TOPIC_DIR / "my-data/train-maze")
    parser.add_argument("--replay", type=Path,
                        default=TOPIC_DIR / "my-data/sft/cot/train.jsonl")
    parser.add_argument("--out", type=Path, default=TOPIC_DIR / "my-data/cvset")
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--val-boards", type=int, default=60)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    boards = {"maze": load_boards(args.maze, "maze"),
              "sokoban": load_boards(args.sokoban, "sokoban")}
    val_boards: dict[str, set[str]] = {}
    for game, blist in boards.items():
        ids = sorted(b["board"] for b in blist)
        rng.shuffle(ids)
        val_boards[game] = set(ids[: args.val_boards])
    print(json.dumps({g: len(boards[g]) for g in boards}) + " val boards " +
          json.dumps({g: len(v) for g, v in val_boards.items()}))

    # Image directory: copy the board PNGs once, referred to by relative path.
    for game, src in (("sokoban", args.sokoban / "images"),
                      ("maze", args.maze / "images")):
        dst = out / "images" / game
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)

    # ---- SimTraj: 1200 per game, half positive / half negative ----------
    simtraj_all = []
    for game, fn, count in (("maze", build_maze_simtraj, 1200),
                            ("sokoban", build_sokoban_simtraj, 1200)):
        flags = [True, False] * (count // 2)
        rng.shuffle(flags)
        items = build_task_family(fn, boards[game], rng, {0: count}, positive_flags=flags)
        for (sample, gt, target), bstate in items:
            assert gt["game"] == game and gt["board"] == bstate["board"]
            simtraj_all.append((sample, gt, target, bstate))

    # ---- PickOption: 1200 per game -------------------------------------
    pick_all = []
    for game, fn, count in (("maze", build_maze_pickoption, 1200),
                            ("sokoban", build_sokoban_pickoption, 1200)):
        items = build_task_family(fn, boards[game], rng, {0: count})
        for (sample, gt, target), bstate in items:
            pick_all.append((sample, gt, target, bstate))

    # ---- Replay: 800 rows sampled from the earlier official-template SFT --
    replay_rows = []
    with args.replay.open(encoding="utf-8") as handle:
        raw = [json.loads(line) for line in handle if line.strip()]
    rng.shuffle(raw)
    # image basename -> (game, board) lookup
    img_map = {}
    for game in ("maze", "sokoban"):
        for b in boards[game]:
            img_map[Path(b["image"]).name] = (game, b["board"])
    replay_n = 800
    for row in raw:
        if len(replay_rows) >= replay_n:
            break
        img_name = str(row["images"][0]).replace("\\", "/").split("/")[-1]
        game, board_id = img_map[img_name]
        rel = f"images/{game}/{img_name}"
        replay_rows.append((row, game, board_id, rel))

    # ---- Validate every record before writing ---------------------------
    modes = Counter()
    target_chars = []
    all_out = []  # (split_source, row_dict, gt_or_none)
    for source, items in (("simtraj", simtraj_all), ("pickoption", pick_all)):
        for sample, gt, target, bstate in items:
            spec = A.answer_spec(sample)
            modes[(source, sample["game_name"], spec.mode)] += 1
            assert spec.mode == ("free_form" if source == "simtraj"
                                 else ("letter_label" if sample["game_name"] == "maze"
                                       else "number_label"))
            swift = to_swift_row(sample, target, bstate["image"])
            assert (out / bstate["image"]).is_file(), bstate["image"]
            # last line must be valid JSON with the reference answer
            last = target.strip().splitlines()[-1]
            assert json.loads(last) == {"answer": str(sample["answer"])}
            if source == "simtraj":
                steps = gt["steps"]
                if gt["positive"]:
                    assert gt["answer"] == "yes" and all(s["status"] in ("ok", "push") for s in steps)
                else:
                    assert gt["answer"] == "no" and steps[-1]["status"] in ("wall", "boxblocked")
                    assert all(s["status"] in ("ok", "push") for s in steps[:-1])
            else:
                n_accept = target.count("-> accept")
                assert n_accept == 1, target
                assert f"answer\": \"{sample['answer']}" in last
            target_chars.append(len(target))
            gt_full = dict(gt)
            gt_full["prompt"] = swift["messages"][0]["content"]
            gt_full["source"] = source
            split = ("val" if gt["board"] in val_boards[gt["game"]] else "train")
            all_out.append((split, swift, gt_full))

    for row, game, board_id, rel in replay_rows:
        swift = {"messages": row["messages"], "images": [rel]}
        assert (out / rel).is_file()
        split = "val" if board_id in val_boards[game] else "train"
        all_out.append((split, swift, None))

    rng.shuffle(all_out)

    def write_jsonl(path: Path, rows: list[dict]):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for r in rows:
                handle.write(json.dumps(r, ensure_ascii=False) + "\n")

    p1_train = [r for s, r, g in all_out if s == "train" and not (g and g["task"] == "pickoption")]
    p1_val = [r for s, r, g in all_out if s == "val" and not (g and g["task"] == "pickoption")]
    p2_train = [r for s, r, g in all_out if s == "train"]
    p2_val = [r for s, r, g in all_out if s == "val"]
    write_jsonl(out / "P1" / "train.jsonl", p1_train)
    write_jsonl(out / "P1" / "val.jsonl", p1_val)
    write_jsonl(out / "P2" / "train.jsonl", p2_train)
    write_jsonl(out / "P2" / "val.jsonl", p2_val)
    write_jsonl(out / "val_gt.jsonl", [g for s, r, g in all_out if g is not None and s == "val"])

    def breakdown(rows):
        c = Counter()
        for r in rows:
            gm = "sokoban" if "Sokoban" in r["messages"][0]["content"] else "maze"
            c[gm] += 1
        return dict(c)

    manifest = {
        "seed": args.seed,
        "val_boards_per_game": args.val_boards,
        "val_boards": {g: sorted(v) for g, v in val_boards.items()},
        "boards_total": {g: len(b) for g, b in boards.items()},
        "P1": {"train": len(p1_train), "val": len(p1_val),
               "train_by_game": breakdown(p1_train), "val_by_game": breakdown(p1_val)},
        "P2": {"train": len(p2_train), "val": len(p2_val),
               "train_by_game": breakdown(p2_train), "val_by_game": breakdown(p2_val)},
        "answer_modes": {f"{a}/{b}/{c}": n for (a, b, c), n in sorted(modes.items())},
        "target_chars": {"mean": sum(target_chars) / len(target_chars),
                         "max": max(target_chars),
                         "over_1400": sum(1 for x in target_chars if x > 1400)},
        "simtraj_positive_negative": {
            "positive": sum(1 for g in (x[2] for x in all_out) if g and g["task"] == "simtraj" and g["positive"]),
            "negative": sum(1 for g in (x[2] for x in all_out) if g and g["task"] == "simtraj" and not g["positive"]),
        },
        "files": {},
    }
    for rel in ("P1/train.jsonl", "P1/val.jsonl", "P2/train.jsonl", "P2/val.jsonl",
                "val_gt.jsonl"):
        manifest["files"][rel] = {"lines": sum(1 for _ in (out / rel).open(encoding="utf-8")),
                                  "sha256": sha256(out / rel)}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    print(json.dumps(manifest["P1"]), json.dumps(manifest["P2"]))
    print(json.dumps(manifest["answer_modes"]), json.dumps(manifest["target_chars"]))
    print("val_gt:", manifest["files"]["val_gt.jsonl"])


if __name__ == "__main__":
    main()
