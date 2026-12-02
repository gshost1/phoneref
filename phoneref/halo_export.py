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
The cap and the limit move whole instruction groups, so a contrast pair is kept or dropped together.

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


def _groups(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Rows sharing an instruction travel together (keeps ask / don't-ask contrast pairs intact)."""
    by_instr: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_instr.setdefault(r["instruction"], []).append(r)
    return list(by_instr.values())


def _stratified(groups: list[list[dict[str, Any]]], n: int, rng: random.Random) -> list[dict[str, Any]]:
    """Take ~n rows, proportional per category, drawing whole instruction groups."""
    by_cat: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    for g in groups:
        by_cat[g[0]["category"]].append(g)
    total = sum(len(g) for g in groups)
    sizes = {c: sum(len(g) for g in gs) for c, gs in by_cat.items()}
    shares = {c: n * sizes[c] / total for c in by_cat}
    quotas = {c: int(shares[c]) for c in by_cat}
    for c in sorted(by_cat, key=lambda c: (shares[c] - quotas[c], c), reverse=True)[: n - sum(quotas.values())]:
        quotas[c] += 1  # largest remainders, so quotas sum to exactly n
    picked: list[dict[str, Any]] = []
    for c in sorted(by_cat):
        quota = quotas[c]
        pool = list(by_cat[c])
        rng.shuffle(pool)
        taken = 0
        for g in pool:
            if taken >= quota:
                break
            if taken + len(g) > quota and taken > 0:
                continue
            picked.extend(g)
            taken += len(g)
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
    capped: list[dict[str, Any]] = []
    kept_groups: list[list[dict[str, Any]]] = []
    for g in _groups(deduped):
        cat = g[0]["category"]
        if per_cat[cat] + len(g) > cap:
            continue
        per_cat[cat] += len(g)
        capped.extend(g)
        kept_groups.append(g)

    final = _stratified(kept_groups, limit, rng) if limit and limit < len(capped) else list(capped)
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
    extra_rows: Path | None = None,
) -> dict[str, Any]:
    """`extra_rows`: ready Halo rows (e.g. the Glaive general slice) mixed into train after curation, seeded."""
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
    }
    train_rows = [to_halo_row(r, reasoning_effort) for r in rows]
    if extra_rows is not None:
        extra = _load(extra_rows)
        for r in extra:
            if set(r) != {"messages", "tools", "reasoning_effort"} or r["reasoning_effort"] != reasoning_effort:
                raise ValueError(f"{extra_rows}: extra rows must be Halo rows with reasoning_effort={reasoning_effort!r}")
        manifest["extra_rows"] = {"path": str(extra_rows), "count": len(extra),
                                  "sha256": hashlib.sha256(extra_rows.read_bytes()).hexdigest()}
        train_rows += extra
        random.Random(seed + 1).shuffle(train_rows)
    manifest["train_rows_total"] = len(train_rows)
    manifest["train_sha256"] = _write(out_dir / "train.jsonl", train_rows)
    if eval_path is not None:
        ev = sorted(_load(eval_path), key=lambda r: r["task_id"])
        manifest["eval_rows"] = len(ev)
        manifest["eval_sha256"] = _write(out_dir / "eval.jsonl", (to_halo_row(r, reasoning_effort) for r in ev))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
