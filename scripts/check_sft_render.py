#!/usr/bin/env python3
"""Render Halo SFT rows through Inkling-2-Mini's real chat template + tokenizer (CPU only).

Catches, before any GPU time:
- rows the template refuses (it raises on JSON-text tool arguments, so we parse
  them into mappings first, as Halo's `resolve_template_conversation` does);
- rows longer than the recipe's `max_length` (Halo drops them silently);
- assistant turns that get no loss (empty generation mask);
- train/serve drift: every inference prefix must render as an exact prefix of
  the training row, with the same tools and reasoning_effort;
- the `<|message_model|>` marker the recipe's `assistant_message_template` names.

Usage (needs transformers; tokenizer files only, no weights):
    uv run --with 'transformers>=4.56' --with jinja2 python scripts/check_sft_render.py \
        --data data/halo/train.jsonl --tokenizer thinkingmachines/Inkling-2-Mini --max-length 8192
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from typing import Any

MARKER = "<|message_model|>"


def parse_args_inplace(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        m = {k: v for k, v in m.items() if v is not None}
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = dict(tc["function"])
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"]) if fn["arguments"].strip() else {}
                calls.append({**tc, "function": fn})
            m["tool_calls"] = calls
        out.append(m)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tokenizer", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--parity-rows", type=int, default=50, help="rows to run the prefix-parity check on")
    ap.add_argument("--show", action="store_true", help="print the first rendered row")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    rows = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
    lengths, asst_frac, failures = [], [], []
    over = 0
    for i, row in enumerate(rows):
        msgs = parse_args_inplace(row["messages"])
        kw = {"tools": row.get("tools"), "reasoning_effort": row.get("reasoning_effort")}
        try:
            text = tok.apply_chat_template(msgs, tokenize=False, **kw)
            enc = tok.apply_chat_template(
                msgs, tokenize=True, return_dict=True, return_assistant_tokens_mask=True, **kw
            )
        except Exception as exc:  # noqa: BLE001
            failures.append(f"row {i}: render failed: {exc}")
            continue
        if i == 0 and args.show:
            print(text[:6000])
            print("…")
        ids, mask = enc["input_ids"], enc["assistant_masks"]
        lengths.append(len(ids))
        over += len(ids) > args.max_length
        n_asst = sum(mask)
        asst_frac.append(n_asst / max(1, len(ids)))
        if n_asst == 0:
            failures.append(f"row {i}: no assistant tokens in generation mask")
            continue
        n_turns = sum(1 for m in msgs if m["role"] == "assistant")
        if text.count(MARKER) < n_turns:
            failures.append(f"row {i}: {MARKER} appears {text.count(MARKER)}x for {n_turns} assistant turns")
        trained = tok.decode([t for t, k in zip(ids, mask) if k])
        for m in msgs:
            for tc in m.get("tool_calls") or []:
                if tc["function"]["name"] not in trained:
                    failures.append(f"row {i}: call {tc['function']['name']} not inside trained tokens")
        if i < args.parity_rows:
            for k, m in enumerate(msgs):
                if m["role"] != "assistant":
                    continue
                prefix = tok.apply_chat_template(msgs[:k], tokenize=False, **kw)
                if not text.startswith(prefix):
                    failures.append(f"row {i}: inference prefix before turn {k} is not a prefix of the training render")
                    break
                if not text[len(prefix):].startswith(MARKER):
                    failures.append(f"row {i}: assistant turn {k} does not open with {MARKER}")
                    break

    report = {
        "rows": len(rows),
        "rendered": len(lengths),
        "failures": len(failures),
        "tokens_median": statistics.median(lengths) if lengths else 0,
        "tokens_p99": sorted(lengths)[int(0.99 * (len(lengths) - 1))] if lengths else 0,
        "tokens_max": max(lengths) if lengths else 0,
        "tokens_total": sum(lengths),
        "over_max_length": over,
        "assistant_token_frac_median": round(statistics.median(asst_frac), 4) if asst_frac else 0,
    }
    print(json.dumps(report, indent=2))
    for f in failures[:20]:
        print("FAIL", f, file=sys.stderr)
    return 1 if failures or over else 0


if __name__ == "__main__":
    raise SystemExit(main())
