#!/usr/bin/env python3
"""Reuse v2's cached GLM-5.4 instruction rewording on regenerated SFT rows ($0, no API calls).

v2 reworded 3,621/4,468 train instructions with `z-ai/glm-5.4` ($1.07, `phoneref enrich`).
SFT v3 keeps every v2 task (same seed-42 ids, states and intent) and only changes the
trajectory mechanics, so the v2 wording still describes each task. This script carries
it over from any v2 file whose user turns hold the reworded text (v2 `train-mix.jsonl`
Halo rows or `enriched_sft.jsonl`).

Rows are matched on (initial screen, `done` summary): both depend only on the task, not
on the trajectory, and v3 left them unchanged for v2 categories. Keys shared by several
v2 tasks are the same task (same start screen and outcome, e.g. one Settings toggle), so
any of their wordings fits. Rows with no match (v2 curation dropped them, or they are
new v3 categories) keep their generated instruction.

Usage:
    python scripts/apply_cached_rewording.py --v2 v2_data/train-mix.jsonl \
        --sft data/v3_build_check/gen/train_sft.jsonl --out data/v3_build_check/gen/train_sft.reworded.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

TASK_PREFIX = "Task: "
_ENTITY_NUM_RE = re.compile(r"\b\d{3,}\b")
_QUOTED_RE = re.compile(r"'([^']{2,})'|\"([^\"]{2,})\"")


def _done_summary(messages: list[dict[str, Any]]) -> str:
    for m in reversed(messages):
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("name") == "done":
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    args = json.loads(args)
                return str(args.get("summary", ""))
    return ""


def _split_user(content: str) -> tuple[str, str]:
    """`Task: <instruction>\\n\\n<screen>` -> (instruction, screen)."""
    if not content.startswith(TASK_PREFIX):
        raise ValueError("user turn does not start with 'Task: '")
    head, _, screen = content.partition("\n\n")
    return head[len(TASK_PREFIX):], screen


def _key(messages: list[dict[str, Any]]) -> tuple[str, str] | None:
    if len(messages) < 2 or not str(messages[1].get("content") or "").startswith(TASK_PREFIX):
        return None
    _, screen = _split_user(str(messages[1]["content"]))
    return screen, _done_summary(messages)


def load_v2_wording(path: Path) -> dict[tuple[str, str], list[str]]:
    out: dict[tuple[str, str], list[str]] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            k = _key(row["messages"])
            if k is not None:
                text = _split_user(str(row["messages"][1]["content"]))[0]
                bucket = out.setdefault(k, [])
                if text not in bucket:
                    bucket.append(text)
    return out


def _pick_candidate(old: str, candidates: list[str]) -> str | None:
    if len(candidates) == 1:
        nums = _ENTITY_NUM_RE.findall(old)
        cand = candidates[0]
        if any(n not in cand for n in nums):
            return None
        return cand
    nums = _ENTITY_NUM_RE.findall(old)
    quoted = [a or b for a, b in _QUOTED_RE.findall(old)]
    # Prefer exact entity-number + quoted match; never cross-match conflicting numbers.
    valid = [c for c in candidates if all(n in c for n in nums)]
    if not valid:
        return None
    for c in valid:
        if quoted and all(q in c for q in quoted):
            return c
    return valid[0]


def apply(
    rows: list[dict[str, Any]], wording: dict[tuple[str, str], list[str]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stats: Counter[str] = Counter()
    out = []
    for row in rows:
        k = _key(row["messages"])
        cands = wording.get(k) if k is not None else None
        old, screen = _split_user(str(row["messages"][1]["content"])) if k is not None else ("", "")
        new = _pick_candidate(old, cands) if cands else None
        if new is None:
            stats["unmatched"] += 1
            out.append(row)
            continue
        stats["matched"] += 1
        if new == old:
            stats["matched_same_text"] += 1
            out.append(row)
            continue
        stats["reworded"] += 1
        msgs = [dict(m) for m in row["messages"]]
        msgs[1]["content"] = f"{TASK_PREFIX}{new}\n\n{screen}"
        meta = dict(row.get("metadata") or {})
        meta["original_instruction"] = old
        meta["instruction_source"] = "v2-cached-glm-5.4"
        out.append({**row, "instruction": new, "messages": msgs, "metadata": meta})
    return out, {"rows": len(rows), **dict(sorted(stats.items()))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--v2", type=Path, required=True, help="v2 rows with reworded user turns")
    ap.add_argument("--sft", type=Path, required=True, help="`phoneref generate` train_sft.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    wording = load_v2_wording(a.v2)
    with a.sft.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    out, stats = apply(rows, wording)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats["v2_keys"] = len(wording)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
