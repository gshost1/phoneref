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

Qwen3.5 (`--tokenizer Qwen/Qwen3.5-4B`, picked automatically from the name):
- renders through Halo's `qwen3.5-native.jinja` (`--chat-template`) or the tokenizer's own template, thinking off
  (the serve prompt is `add_generation_prompt=True, enable_thinking=False`, which ends in an empty think block);
- rebuilds Halo's completion mask (`assistant_message_template` marker through the first `<|im_end|>`, both included)
  because the Qwen template has no `{% generation %}` tags;
- every `<think>` block in a training render must be empty, every tool call must sit inside a trained span, and every
  inference prefix (generation prompt, thinking off) must be an exact prefix of the training render.

Usage (needs transformers; tokenizer files only, no weights):
    uv run --with 'transformers>=4.56' --with jinja2 python scripts/check_sft_render.py \
        --data data/halo/train.jsonl --tokenizer thinkingmachines/Inkling-2-Mini --max-length 8192
    uv run --with 'transformers>=4.56' --with jinja2 python scripts/check_sft_render.py \
        --data data/halo/train-mix.jsonl --tokenizer Qwen/Qwen3.5-4B --max-length 8192 --parity-rows -1
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from typing import Any

MARKER = "<|message_model|>"
QWEN_MARKER = "<|im_start|>assistant\n"  # recipe `assistant_message_template` for Qwen3.5
QWEN_EOS = "<|im_end|>"
QWEN_EMPTY_THINK = "<think>\n\n</think>\n\n"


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


def qwen_kwargs(chat_template: str | None) -> dict[str, Any]:
    return {"chat_template": chat_template} if chat_template else {}


def qwen_render(tok, row: dict[str, Any], msgs: list[dict[str, Any]], chat_template: str | None) -> str:
    """Training render: what Halo feeds the tokenizer (no reasoning_effort, no enable_thinking)."""
    return tok.apply_chat_template(msgs, tools=row.get("tools"), tokenize=False, **qwen_kwargs(chat_template))


def qwen_serve_prefix(tok, row: dict[str, Any], msgs: list[dict[str, Any]], chat_template: str | None) -> str:
    """Serve prompt for the next assistant turn: generation prompt with thinking off."""
    return tok.apply_chat_template(
        msgs,
        tools=row.get("tools"),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
        **qwen_kwargs(chat_template),
    )


def qwen_completion_spans(text: str, marker: str = QWEN_MARKER, eos: str = QWEN_EOS) -> list[tuple[int, int]]:
    """Halo's span policy for packed rows (halo/data/completion_spans.py): marker included, through the first
    terminator after it, terminator included. Character offsets into `text`."""
    spans, pos = [], 0
    while True:
        start = text.find(marker, pos)
        if start < 0:
            return spans
        end = text.find(eos, start + len(marker))
        if end < 0:
            spans.append((start, len(text)))
            return spans
        spans.append((start, end + len(eos)))
        pos = end + len(eos)


def qwen_check_row(
    tok, row: dict[str, Any], chat_template: str | None, parity: bool
) -> tuple[list[str], dict[str, Any]]:
    """Failures for one row plus stats: token count, trained-token count."""
    failures: list[str] = []
    msgs = parse_args_inplace(row["messages"])
    try:
        text = qwen_render(tok, row, msgs, chat_template)
    except Exception as exc:  # noqa: BLE001
        return [f"render failed: {exc}"], {"tokens": 0, "trained": 0}
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    spans = qwen_completion_spans(text)
    trained = sum(any(a <= o0 and o1 <= b for a, b in spans) for o0, o1 in offsets)
    n_asst = sum(1 for m in msgs if m["role"] == "assistant")
    if len(spans) != n_asst:
        failures.append(f"{len(spans)} completion spans for {n_asst} assistant turns")
    if trained == 0:
        failures.append("0 trained tokens")
    # Thinking disabled cleanly: every think block is the empty one, nothing leaked into content.
    n_open, n_close = text.count("<think>"), text.count("</think>")
    if n_open != n_close or text.count(QWEN_EMPTY_THINK) != n_open:
        failures.append(f"non-empty or unbalanced think block ({n_open} open, {n_close} close, "
                        f"{text.count(QWEN_EMPTY_THINK)} empty)")
    for m in msgs:
        if m.get("reasoning_content"):
            failures.append("row carries reasoning_content")
    # Every tool call (and its closing tag) inside a trained span.
    n_calls = sum(len(m.get("tool_calls") or []) for m in msgs)
    # The system block's format example also contains <tool_call>; scan only past it (it closes at the first <|im_end|>).
    pos, seen = text.find(QWEN_EOS) + len(QWEN_EOS), 0
    while True:
        a = text.find("<tool_call>", pos)
        if a < 0:
            break
        end = text.find("</tool_call>", a)
        if end < 0:
            failures.append("unclosed <tool_call> block")
            break
        b = end + len("</tool_call>")
        seen += 1
        if not any(s0 <= a and b <= s1 for s0, s1 in spans):
            failures.append(f"tool call #{seen} outside the trained mask")
        pos = b
    if seen != n_calls:
        failures.append(f"{seen} <tool_call> blocks rendered for {n_calls} source tool calls")
    if parity:
        for k, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            prefix = qwen_serve_prefix(tok, row, msgs[:k], chat_template)
            if not text.startswith(prefix):
                failures.append(f"serve prefix before turn {k} is not a prefix of the training render")
                break
            # The turn the model must produce starts exactly after the generation prompt.
            span_start = next((a for a, _ in spans if text.startswith(QWEN_MARKER, a) and a == len(prefix) - len(QWEN_MARKER) - len(QWEN_EMPTY_THINK)), None)
            if span_start is None:
                failures.append(f"assistant turn {k}: trained span does not start at the serve generation prompt")
                break
    return failures, {"tokens": len(ids), "trained": trained}


def qwen_main(args, tok, rows: list[dict[str, Any]]) -> int:
    chat_template = None
    if args.chat_template:
        chat_template = open(args.chat_template, encoding="utf-8").read()
    failures: list[str] = []
    lengths, trained_frac = [], []
    over = 0
    zero_trained = 0
    for i, row in enumerate(rows):
        parity = args.parity_rows < 0 or i < args.parity_rows
        fails, st = qwen_check_row(tok, row, chat_template, parity)
        failures += [f"row {i}: {f}" for f in fails]
        if not st["tokens"]:
            continue
        lengths.append(st["tokens"])
        over += st["tokens"] > args.max_length
        zero_trained += st["trained"] == 0
        trained_frac.append(st["trained"] / st["tokens"])
        if i == 0 and args.show:
            print(qwen_render(tok, row, parse_args_inplace(row["messages"]), chat_template)[:6000])
            print("…")
    # Halo's template must be the tokenizer's own (byte-identical renders), so serve stacks that load the
    # tokenizer's template get the same prompt.
    template_mismatch = 0
    if chat_template:
        for i, row in enumerate(rows[: args.compare_rows]):
            msgs = parse_args_inplace(row["messages"])
            if qwen_render(tok, row, msgs, chat_template) != qwen_render(tok, row, msgs, None) or qwen_serve_prefix(
                tok, row, msgs[:2], chat_template
            ) != qwen_serve_prefix(tok, row, msgs[:2], None):
                template_mismatch += 1
                failures.append(f"row {i}: --chat-template render differs from the tokenizer's own template")
    report = {
        "family": "qwen3.5",
        "rows": len(rows),
        "rendered": len(lengths),
        "failures": len(failures),
        "rows_with_failures": len({f.split(":")[0] for f in failures}),
        "zero_trained_rows": zero_trained,
        "parity_rows_checked": len(rows) if args.parity_rows < 0 else min(args.parity_rows, len(rows)),
        "template_mismatch_rows": template_mismatch,
        "tokens_median": statistics.median(lengths) if lengths else 0,
        "tokens_p99": sorted(lengths)[int(0.99 * (len(lengths) - 1))] if lengths else 0,
        "tokens_max": max(lengths) if lengths else 0,
        "tokens_total": sum(lengths),
        "over_max_length": over,
        "assistant_token_frac_median": round(statistics.median(trained_frac), 4) if trained_frac else 0,
    }
    print(json.dumps(report, indent=2))
    for f in failures[:20]:
        print("FAIL", f, file=sys.stderr)
    return 1 if failures or over else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tokenizer", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--parity-rows", type=int, default=50,
                    help="rows to run the prefix-parity check on (-1 = all; Qwen3.5 only)")
    ap.add_argument("--chat-template", default=None,
                    help="Qwen3.5 only: jinja file to render with (e.g. Halo's jinja-templates/qwen3/qwen3.5-native.jinja); "
                         "default is the tokenizer's own template")
    ap.add_argument("--compare-rows", type=int, default=200,
                    help="Qwen3.5 only: rows on which --chat-template must equal the tokenizer's template")
    ap.add_argument("--show", action="store_true", help="print the first rendered row")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    rows = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
    if "qwen" in args.tokenizer.lower():
        return qwen_main(args, tok, rows)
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
