#!/usr/bin/env python3
"""Tool-use statistics for PhoneRef SFT data (v2 vs v3 audit), stdlib only, $0.

Reads either Halo rows (`train-mix.jsonl`: messages/tools/reasoning_effort) or
`phoneref generate` rows (`train_sft.jsonl`, which also carry category, ask_policy and
grade_summary). PhoneRef rows are told apart from the Glaive slice by their system prompt.

Reported for PhoneRef rows:
- `type` calls: clear=True %, submit=True %, the (clear, submit) quadrants, share whose
  target is a search field (SearchField or Spotlight TextField "Search") and submit=True
  among those, and share immediately preceded by a `tap` on the same ref (tap->type);
- `done` calls: preceded by a verify `snapshot` %, honest "not installed" give-ups;
  with grade summaries, verify % among rows that changed state (executed mutations);
- steps per row (assistant tool calls): mean / p95 / max.

Usage:
    python scripts/sft_data_stats.py data/v3_build_check/halo/train-mix.jsonl [--manifest .../manifest.json]
    python scripts/sft_data_stats.py data/v3_build_check/gen/train_sft.jsonl --json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from phoneref.chat import SYSTEM_PROMPT  # noqa: E402

_LINE = re.compile(r"^(@e\d+) (\w+) \"((?:[^\"\\]|\\.)*)\"", re.MULTILINE)
_CHANGED = re.compile(r"changed_domains=\[([^\]]*)\]")


def _calls(messages: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any], str]]:
    """(tool, args, latest screen text before the call) for every assistant tool call."""
    out = []
    screen = ""
    for m in messages:
        if m.get("role") == "user" and not screen:
            screen = str(m.get("content") or "")
        if m.get("role") == "tool":
            content = str(m.get("content") or "")
            if _LINE.search(content):
                screen = content
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args) if args.strip() else {}
            out.append((str(fn.get("name", "")), args, screen))
    return out


def _kind_label(screen: str, ref: str) -> tuple[str, str]:
    for m in _LINE.finditer(screen):
        if m.group(1) == ref:
            return m.group(2), m.group(3)
    return "", ""


def _pct(n: int, d: int) -> float:
    return round(100.0 * n / d, 2) if d else 0.0


def stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    phoneref = [r for r in rows if r["messages"] and r["messages"][0].get("content") == SYSTEM_PROMPT]
    glaive = len(rows) - len(phoneref)
    types = clear = submit = search = search_submit = tap_type = 0
    quads: Counter[str] = Counter()
    dones = done_snap = giveup = 0
    mut_rows = mut_verified = 0
    steps: list[int] = []
    for r in phoneref:
        calls = _calls(r["messages"])
        steps.append(len(calls))
        for i, (tool, args, screen) in enumerate(calls):
            if tool == "type":
                types += 1
                c, s = bool(args.get("clear")), bool(args.get("submit"))
                clear += c
                submit += s
                quads[f"clear={c},submit={s}"] += 1
                kind, label = _kind_label(screen, str(args.get("ref", "")))
                if kind == "SearchField" or (kind == "TextField" and label == "Search"):
                    search += 1
                    search_submit += s
                if i and calls[i - 1][0] == "tap" and calls[i - 1][1].get("ref") == args.get("ref"):
                    tap_type += 1
            elif tool == "done":
                dones += 1
                if i and calls[i - 1][0] == "snapshot":
                    done_snap += 1
                if "not installed" in str(args.get("summary", "")).lower():
                    giveup += 1
        gs = str((r.get("metadata") or {}).get("grade_summary", ""))
        m = _CHANGED.search(gs)
        if m and m.group(1).strip():
            mut_rows += 1
            if len(calls) >= 2 and calls[-1][0] == "done" and calls[-2][0] == "snapshot":
                mut_verified += 1
    steps_sorted = sorted(steps)
    out: dict[str, Any] = {
        "rows_total": len(rows),
        "rows_phoneref": len(phoneref),
        "rows_other": glaive,
        "type_calls": types,
        "type_clear_true_pct": _pct(clear, types),
        "type_submit_true_pct": _pct(submit, types),
        "type_quadrants": dict(sorted(quads.items())),
        "type_on_search_fields": search,
        "search_type_submit_true_pct": _pct(search_submit, search),
        "tap_then_type_same_ref_pct": _pct(tap_type, types),
        "done_calls": dones,
        "done_after_snapshot_pct": _pct(done_snap, dones),
        "honest_giveup_rows": giveup,
        "honest_giveup_pct": _pct(giveup, len(phoneref)),
        "steps_mean": round(statistics.mean(steps), 2) if steps else 0,
        "steps_p95": steps_sorted[int(0.95 * (len(steps_sorted) - 1))] if steps else 0,
        "steps_max": max(steps) if steps else 0,
    }
    if any("category" in r for r in phoneref):
        out["categories"] = dict(sorted(Counter(r.get("category", "?") for r in phoneref).items()))
        pol = Counter(str(r.get("ask_policy")) for r in phoneref)
        out["ask_policy_required_pct"] = _pct(pol.get("required", 0), len(phoneref))
    if mut_rows:
        out["executed_mutation_rows"] = mut_rows
        out["executed_mutation_verify_snapshot_pct"] = _pct(mut_verified, mut_rows)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data", type=Path)
    ap.add_argument("--manifest", type=Path, help="export-halo manifest.json: adds curated categories/ask policy")
    ap.add_argument("--json", action="store_true", help="print JSON only")
    a = ap.parse_args(argv)
    with a.data.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    out = stats(rows)
    if a.manifest:
        man = json.loads(a.manifest.read_text(encoding="utf-8"))
        cur = man.get("train", {})
        out["curated_categories"] = cur.get("categories", {})
        pol = cur.get("ask_policy", {})
        n = sum(pol.values())
        out["curated_ask_policy_required_pct"] = _pct(pol.get("required", 0), n)
    print(json.dumps(out, indent=None if a.json else 2, sort_keys=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
