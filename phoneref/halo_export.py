"""Turn `phoneref generate` SFT rows into Halo SFT JSONL (Inkling-2-Mini).

Each output row keeps only what Halo renders:
``{"messages": [...], "tools": [...], "reasoning_effort": "none"}``
(recipe: ``conversation_field: messages``, ``tools_field: tools``,
``reasoning_effort_field: reasoning_effort``). Tool-call ``arguments`` stay as
JSON text; Halo parses them into mappings before rendering, as Inkling's
template requires.

Curation is deterministic (seeded) and light:
- at most ``max_per_instruction`` rows per (instruction, ask_policy), so an
  ask / don't-ask pair sharing one instruction is always kept;
- at most ``max_category_frac`` of the kept rows per category;
- optional stratified ``limit`` (e.g. the 500-row first SFT run).

Writes ``<out>/train.jsonl`` (+ ``eval.jsonl`` if given) and ``manifest.json``
with counts and SHA-256 hashes so a run can name the exact data it used.
Stdlib-only.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Iterable

from phoneref.chat import REASONING_EFFORT

__all__ = ["curate", "to_halo_row", "export_halo"]


def _load(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def to_halo_row(row: dict[str, Any], reasoning_effort: str = REASONING_EFFORT) -> dict[str, Any]:
    msgs = row["messages"]
    if not msgs or msgs[-1].get("role") != "assistant":
        raise ValueError(f"{row.get('task_id')}: conversation must end on an assistant turn")
    return {"messages": msgs, "tools": row["tools"], "reasoning_effort": reasoning_effort}


def _stratified(rows: list[dict[str, Any]], n: int, rng: random.Random) -> list[dict[str, Any]]:
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    total = len(rows)
    picked: list[dict[str, Any]] = []
    # proportional share per category, largest remainders fill the rest
    shares = {c: n * len(v) / total for c, v in by_cat.items()}
    base = {c: min(len(by_cat[c]), int(s)) for c, s in shares.items()}
    left = n - sum(base.values())
    for c in sorted(shares, key=lambda c: (shares[c] - int(shares[c])), reverse=True):
        if left <= 0:
            break
        if base[c] < len(by_cat[c]):
            base[c] += 1
            left -= 1
    for c in sorted(by_cat):
        picked.extend(rng.sample(by_cat[c], base[c]))
    return picked


def curate(
    rows: list[dict[str, Any]],
    *,
    seed: int = 42,
    max_per_instruction: int = 2,
    max_category_frac: float = 0.10,
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    order = sorted(rows, key=lambda r: r["task_id"])
    rng.shuffle(order)

    seen: Counter[tuple[str, str]] = Counter()
    deduped = []
    for r in order:
        if not r.get("grade_passed", True):
            continue
        key = (r["instruction"], str(r.get("ask_policy")))
        if seen[key] >= max_per_instruction:
            continue
        seen[key] += 1
        deduped.append(r)

    cap = max(1, math.floor(max_category_frac * len(deduped)))
    per_cat: Counter[str] = Counter()
    capped = []
    for r in deduped:
        if per_cat[r["category"]] >= cap:
            continue
        per_cat[r["category"]] += 1
        capped.append(r)

    final = _stratified(capped, limit, rng) if limit and limit < len(capped) else capped
    rng.shuffle(final)
    stats = {
        "input_rows": len(rows),
        "after_dedupe": len(deduped),
        "category_cap": cap,
        "after_category_cap": len(capped),
        "output_rows": len(final),
        "categories": dict(sorted(Counter(r["category"] for r in final).items())),
        "ask_policy": dict(sorted(Counter(str(r.get("ask_policy")) for r in final).items())),
    }
    return final, stats


def _write(path: Path, rows: Iterable[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            line = json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
            fh.write(line)
            h.update(line.encode("utf-8"))
    return h.hexdigest()


def export_halo(
    train_path: Path,
    out_dir: Path,
    *,
    eval_path: Path | None = None,
    seed: int = 42,
    max_per_instruction: int = 2,
    max_category_frac: float = 0.10,
    limit: int | None = None,
    reasoning_effort: str = REASONING_EFFORT,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, stats = curate(
        _load(train_path),
        seed=seed,
        max_per_instruction=max_per_instruction,
        max_category_frac=max_category_frac,
        limit=limit,
    )
    manifest: dict[str, Any] = {
        "source": str(train_path),
        "seed": seed,
        "max_per_instruction": max_per_instruction,
        "max_category_frac": max_category_frac,
        "limit": limit,
        "reasoning_effort": reasoning_effort,
        "train": stats,
        "train_sha256": _write(out_dir / "train.jsonl", (to_halo_row(r, reasoning_effort) for r in rows)),
    }
    if eval_path is not None:
        ev = sorted(_load(eval_path), key=lambda r: r["task_id"])
        manifest["eval_rows"] = len(ev)
        manifest["eval_sha256"] = _write(out_dir / "eval.jsonl", (to_halo_row(r, reasoning_effort) for r in ev))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
