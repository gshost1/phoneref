#!/usr/bin/env python3
"""Teacher-forced fidelity replay of the real-iPhone traces (data/real_ios/traces/) against a model endpoint.

For every recorded step the model gets the exact prompt phoneref uses at inference time: the system prompt, the
task plus the first recorded screen, and the *recorded* history (gold tool calls, with the recorded screens as
tool results). Its next tool call is compared with the recorded action. One request per step, no simulator.

    python3 scripts/replay_real_ios_traces.py --traces data/real_ios/traces \\
        --base-url http://127.0.0.1:8000/v1 --model phoneref-4b --out real_ios.json --concurrency 8

Per step the scorecard records three checks, all False when the tool name differs:
  tool_match    same tool name
  target_match  same @eN ref, or a ref pointing at an element with the same role and label (tap/type only)
  args_match    same type.text (case/space-insensitive) plus clear/submit, open_app.app, swipe.direction
                (done/ask_user free text and snapshot filters are never compared)
step_match = tool AND target AND args. step_match_strict requires the exact ref instead of a same-label element.
`None` means "not applicable for this gold action" and is left out of that check's denominator.

Parse/validation failures (no tool call, bad args) count as a miss. Transport failures (HTTP 5xx/429 after retries,
timeouts) are the endpoint's fault, not the model's: those steps are listed under `transport_errors`, excluded from
every accuracy denominator, and the trace is not counted as fully matching.
Exit code 0 normally, 1 when more than 20% of steps hit transport errors (endpoint down/flaky), 2 on bad input.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Sequence

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from phoneref.chat import OpenAICompatPolicy, parse_extra_body, parse_tool_call_response, post_json  # noqa: E402
from phoneref.runner import PolicyTransportError, StepRecord  # noqa: E402

DEFAULT_TRACES = REPO / "data" / "real_ios" / "traces"
DEFAULT_MAX_TOKENS = 0  # live inference sends no max_tokens; 0 keeps replay identical
_ELEMENT_RE = re.compile(r'^(@e\d+)\s+(\S+)\s*(?:"((?:[^"\\]|\\.)*)")?')

Client = Callable[[dict[str, Any]], dict[str, Any]]


# ------------------------------------------------------------------ loading

def load_traces(trace_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """trace id -> recorded step rows sorted by step. Rows without a screen or an action are ignored."""
    out: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(Path(trace_dir).glob("*.jsonl")):
        rows = []
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row.get("before_elements"), list) and row.get("action"):
                rows.append(row)
        if rows:
            out[p.stem] = sorted(rows, key=lambda r: r.get("step", 0))
    return out


def parse_elements(lines: Sequence[str]) -> dict[str, tuple[str, str]]:
    """`@e5 Button "Dark" selected @(1,2)` -> {"@e5": ("Button", "Dark")}."""
    out: dict[str, tuple[str, str]] = {}
    for line in lines:
        m = _ELEMENT_RE.match(line.strip())
        if m:
            out[m.group(1)] = (m.group(2), m.group(3) or "")
    return out


def build_request_body(trace: Sequence[dict[str, Any]], index: int, model: str, *, temperature: float = 0.0,
                       max_tokens: int = DEFAULT_MAX_TOKENS, reasoning_effort: str | None = None,
                       extra_body: dict[str, Any] | None = None) -> dict[str, Any]:
    """Request for step `index` with the recorded steps 0..index-1 as history (the same format as live inference).

    The screen shown after recorded step j is the recorded `before_elements` of step j+1, i.e. what the model
    would have been shown at step j+1. (Live, `ask_user` returns USER_REPLY/WAITING_FOR_USER instead of a screen;
    the 3 recorded ask_user steps keep the screen, a small prompt difference for later steps of those traces.)
    """
    history = [
        StepRecord(step=j + 1, tool=trace[j]["action"], arguments=dict(trace[j].get("args") or {}),
                   observation="\n".join(trace[j + 1]["before_elements"]))
        for j in range(index)
    ]
    first = SimpleNamespace(text="\n".join(trace[0]["before_elements"]))
    policy = OpenAICompatPolicy("http://unused/v1", model, temperature=temperature,
                                reasoning_effort=reasoning_effort, extra_body=extra_body)
    body = policy.build_request_body(str(trace[0].get("task", "")), first, history)  # type: ignore[arg-type]
    if max_tokens:
        body["max_tokens"] = max_tokens
    return body


# ------------------------------------------------------------------ scoring

def _norm_text(value: Any) -> str:
    return " ".join(str(value).split()).casefold()


def score_step(gold_tool: str, gold_args: dict[str, Any], pred_tool: str, pred_args: dict[str, Any],
               screen_lines: Sequence[str]) -> dict[str, Any]:
    """Compare one predicted call with the recorded one. See the module docstring for the semantics."""
    elements = parse_elements(screen_lines)
    tool_ok = gold_tool == pred_tool

    target: bool | None = None
    target_strict: bool | None = None
    gold_ref = gold_args.get("ref")
    if gold_ref:
        target_strict = tool_ok and pred_args.get("ref") == gold_ref
        gold_el, pred_el = elements.get(str(gold_ref)), elements.get(str(pred_args.get("ref")))
        target = bool(tool_ok and (target_strict or (gold_el is not None and gold_el == pred_el)))

    args: bool | None = None
    if gold_tool == "type":
        args = tool_ok and _norm_text(gold_args.get("text", "")) == _norm_text(pred_args.get("text", "")) \
            and bool(gold_args.get("clear", False)) == bool(pred_args.get("clear", False)) \
            and bool(gold_args.get("submit", False)) == bool(pred_args.get("submit", False))
    elif gold_tool == "open_app":
        args = tool_ok and _norm_text(gold_args.get("app", "")) == _norm_text(pred_args.get("app", ""))
    elif gold_tool == "swipe":
        args = tool_ok and _norm_text(gold_args.get("direction", "")) == _norm_text(pred_args.get("direction", ""))

    step = tool_ok and target is not False and args is not False
    strict = tool_ok and target_strict is not False and args is not False
    return {"tool_match": tool_ok, "target_match": target, "args_match": args,
            "step_match": step, "step_match_strict": strict}


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile, q in [0, 100]."""
    xs = sorted(values)
    if not xs:
        return None
    k = (len(xs) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def _rate(rows: Sequence[dict[str, Any]], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return (sum(1 for v in vals if v) / len(vals)) if vals else None


def summarize(rows: Sequence[dict[str, Any]], wall: float) -> dict[str, Any]:
    """Aggregate per-step rows into the scorecard (everything except config and the rows themselves)."""
    n = len(rows)
    per_trace: dict[str, list[dict[str, Any]]] = {}
    per_tool: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        per_trace.setdefault(r["trace"], []).append(r)
        per_tool.setdefault(r["gold"][0], []).append(r)
    lat = [r["latency_s"] for r in rows if r.get("latency_s") is not None]
    comp = sum(r.get("completion_tokens") or 0 for r in rows)
    prompt = sum(r.get("prompt_tokens") or 0 for r in rows)
    decode = [r["completion_tokens"] / r["latency_s"] for r in rows
              if r.get("completion_tokens") and r.get("latency_s")]
    return {
        "traces": len(per_trace),
        "steps": n,
        "tool_accuracy": _rate(rows, "tool_match"),
        "target_accuracy": _rate(rows, "target_match"),
        "args_accuracy": _rate(rows, "args_match"),
        "step_accuracy": _rate(rows, "step_match"),
        "step_accuracy_strict": _rate(rows, "step_match_strict"),
        "traces_all_steps_match": sum(all(x["step_match"] is True for x in v) for v in per_trace.values()),
        "errors": sum(1 for r in rows if r.get("error")),
        "transport_errors": sum(1 for r in rows if r.get("transport_error")),
        "per_tool": {t: {"steps": len(v), "tool_accuracy": _rate(v, "tool_match"),
                         "step_accuracy": _rate(v, "step_match")} for t, v in sorted(per_tool.items())},
        "per_trace": {t: {"steps": len(v), "step_matches": sum(1 for x in v if x["step_match"] is True),
                          "all_match": all(x["step_match"] is True for x in v)} for t, v in sorted(per_trace.items())},
        "latency_s": {"p50": percentile(lat, 50), "p95": percentile(lat, 95),
                      "mean": (sum(lat) / len(lat)) if lat else None},
        "tokens": {"prompt": prompt, "completion": comp,
                   "completion_tok_s_per_request_p50": percentile(decode, 50),
                   "aggregate_completion_tok_s": (comp / wall) if wall > 0 else None},
        "wall_s": wall,
    }


# ------------------------------------------------------------------- replay

def make_http_client(base_url: str, *, api_key_env: str = "OPENAI_API_KEY", timeout: float = 120.0,
                     retries: int = 2) -> Client:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    key = os.environ.get(api_key_env, "") if api_key_env else ""
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return lambda body: post_json(url, body, headers, timeout=timeout, retries=retries)


def replay_step(client: Client, trace_id: str, trace: Sequence[dict[str, Any]], index: int, model: str,
                **body_kwargs: Any) -> dict[str, Any]:
    gold = trace[index]
    gold_args = dict(gold.get("args") or {})
    row: dict[str, Any] = {"trace": trace_id, "step": index + 1, "gold": [gold["action"], gold_args]}
    body = build_request_body(trace, index, model, **body_kwargs)
    t0 = time.perf_counter()
    try:
        payload = client(body)
        row["latency_s"] = time.perf_counter() - t0
        usage = payload.get("usage") or {}
        row["prompt_tokens"] = usage.get("prompt_tokens")
        row["completion_tokens"] = usage.get("completion_tokens")
        tool, args = parse_tool_call_response(payload)
    except Exception as exc:  # noqa: BLE001 - a failed step is data, not a crash
        row.setdefault("latency_s", time.perf_counter() - t0)
        row["error"] = f"{type(exc).__name__}: {exc}"[:300]
        if isinstance(exc, PolicyTransportError):  # endpoint failure, not a model mistake: unscored
            row["transport_error"] = True
            row.update(tool_match=None, target_match=None, args_match=None, step_match=None, step_match_strict=None)
            return row
        row.update(tool_match=False, target_match=False if gold_args.get("ref") else None,
                   args_match=False if gold["action"] in ("type", "open_app", "swipe") else None,
                   step_match=False, step_match_strict=False)
        return row
    row["pred"] = [tool, args]
    row.update(score_step(gold["action"], gold_args, tool, args, gold["before_elements"]))
    return row


def run_replay(client: Client, model: str, traces: dict[str, list[dict[str, Any]]], *, concurrency: int = 4,
               limit: int = 0, **body_kwargs: Any) -> dict[str, Any]:
    """Replay every step of every trace (first `limit` steps if set). `client(body) -> chat completion payload`."""
    items = [(tid, i) for tid, rows in traces.items() for i in range(len(rows))]
    if limit:
        items = items[:limit]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        rows = list(pool.map(lambda it: replay_step(client, it[0], traces[it[0]], it[1], model, **body_kwargs), items))
    card = summarize(rows, time.perf_counter() - t0)
    card["model"] = model
    card["rows"] = rows
    return card


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--traces", "--traces-dir", dest="traces", default=str(DEFAULT_TRACES),
                    help="directory of <trace>.jsonl files (default data/real_ios/traces)")
    ap.add_argument("--base-url", default=os.environ.get("BASE_URL"), help="OpenAI-compatible .../v1 (default $BASE_URL)")
    ap.add_argument("--model", default=os.environ.get("MODEL"), help="served model name (default $MODEL)")
    ap.add_argument("--out", required=True, help="scorecard JSON path")
    ap.add_argument("--concurrency", "--workers", dest="concurrency", type=int, default=4, help="parallel requests")
    ap.add_argument("--limit", type=int, default=0, help="only the first N steps (smoke runs)")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="0 = do not send max_tokens")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--extra-body", default=None, help="JSON object merged into every request")
    args = ap.parse_args(argv)
    if not args.base_url or not args.model:
        print("--base-url and --model are required (or set BASE_URL and MODEL)", file=sys.stderr)
        return 2
    traces = load_traces(Path(args.traces))
    if not traces:
        print(f"no traces found in {args.traces}", file=sys.stderr)
        return 2
    try:
        extra = parse_extra_body(args.extra_body)
    except ValueError as exc:
        print(f"bad --extra-body: {exc}", file=sys.stderr)
        return 2
    client = make_http_client(args.base_url, api_key_env=args.api_key_env, timeout=args.timeout)
    card = run_replay(client, args.model, traces, concurrency=args.concurrency, limit=args.limit,
                      temperature=args.temperature, max_tokens=args.max_tokens,
                      reasoning_effort=args.reasoning_effort, extra_body=extra)
    card["base_url"] = args.base_url
    card["concurrency"] = args.concurrency
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(card, indent=1) + "\n", encoding="utf-8")

    def pct(v: float | None) -> str:
        return "n/a" if v is None else f"{100 * v:.1f}%"

    lat = card["latency_s"]
    print(f"real-iOS replay: {card['traces']} traces / {card['steps']} steps  step={pct(card['step_accuracy'])} "
          f"(strict {pct(card['step_accuracy_strict'])})  tool={pct(card['tool_accuracy'])} "
          f"target={pct(card['target_accuracy'])} args={pct(card['args_accuracy'])}  "
          f"traces_all_match={card['traces_all_steps_match']}/{card['traces']}  errors={card['errors']} "
          f"(transport {card['transport_errors']})  "
          f"latency p50={lat['p50']} p95={lat['p95']}  -> {out}")
    return 1 if card["steps"] and card["transport_errors"] > 0.2 * card["steps"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
