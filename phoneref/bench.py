"""Regression benchmarks against any OpenAI-compatible endpoint: BFCL (function calling) and IFEval.

They check that phone-agent SFT did not break general tool calling or instruction following.
Both talk to the same endpoints as the phoneref eval (our transformers+PEFT server, OpenRouter, vLLM).

BFCL: the single-call AST categories (simple, multiple, irrelevance) from the pinned BFCL v3 dataset, scored with
a compact re-implementation of BFCL's AST checker (name match, required params, each value in the accepted
list, string normalisation as in BFCL). It is close to, not identical to, the official checker, so compare our
own runs with each other (base vs SFT), not with the public leaderboard.

IFEval: all 541 prompts (or a stride subsample), responses generated here, scored by lm-eval's IFEval code in a
separate process (`scripts/score_ifeval.py`, run with `uv`) so phoneref itself stays stdlib-only.

Every result file has a top-level ``score`` so `phoneref eval --bfcl/--ifeval` picks it up.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Callable
import urllib.request

from phoneref.chat import (has_inkling_markers, inkling_tool_calls, merge_extra_body, parse_extra_body,
                           parse_raw_inkling_call, post_json)

BFCL_REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
BFCL_REV = "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"
BFCL_CATEGORIES = ("simple", "multiple", "irrelevance")
IFEVAL_REPO = "google/IFEval"
IFEVAL_REV = "966cd89545d6b6acfd7638bc708b98261ca58e84"
LM_EVAL_SPEC = "lm-eval[ifeval]==0.4.13"


# ----------------------------------------------------------------------------------------------- client

class Client:
    """Minimal chat-completions client with retries; returns (message, finish_reason)."""

    def __init__(self, base_url: str, model: str, *, api_key_env: str = "OPENAI_API_KEY",
                 reasoning_effort: str | None = None, extra_body: dict[str, Any] | None = None,
                 timeout: float = 180.0, retries: int = 4) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.reasoning_effort = reasoning_effort
        self.extra_body = merge_extra_body({}, dict(extra_body or {}))  # validate early
        self.timeout = timeout
        self.retries = retries

    def chat(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None,
             max_tokens: int = 1024) -> tuple[dict[str, Any], str]:
        body: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0.0,
                                "max_tokens": max_tokens}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if self.reasoning_effort:
            body["chat_template_kwargs"] = {"reasoning_effort": self.reasoning_effort}
        body = merge_extra_body(body, self.extra_body)
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.api_key_env, "") if self.api_key_env else ""
        if key:
            headers["Authorization"] = f"Bearer {key}"
        payload = post_json(f"{self.base_url}/chat/completions", body, headers, timeout=self.timeout,
                            retries=self.retries)
        choice = (payload.get("choices") or [{}])[0]
        return choice.get("message") or {}, str(choice.get("finish_reason") or "")


def _fetch(repo: str, rev: str, path: str, cache: Path) -> Path:
    dest = cache / repo.replace("/", "__") / rev[:12] / path
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
        with urllib.request.urlopen(url, timeout=120) as resp:  # noqa: S310
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(resp.read())
            tmp.replace(dest)
    return dest


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _stride(rows: list[Any], n: int | None) -> list[Any]:
    """Deterministic, spread-out subsample (rows are grouped by topic, so the first n would be biased)."""
    if n is None or n >= len(rows):
        return rows
    return [rows[i * len(rows) // n] for i in range(n)]


def _map(fn: Callable[[Any], dict[str, Any]], items: list[Any], workers: int) -> list[dict[str, Any]]:
    if workers <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


# ------------------------------------------------------------------------------------------------- BFCL

_TYPE_MAP = {"dict": "object", "float": "number", "tuple": "array", "any": None}


def _openai_schema(node: Any) -> Any:
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            if k == "type" and isinstance(v, str):
                mapped = _TYPE_MAP.get(v, v)
                if mapped is not None:
                    out[k] = mapped
            else:
                out[k] = _openai_schema(v)
        return out
    if isinstance(node, list):
        return [_openai_schema(x) for x in node]
    return node


def bfcl_tools(functions: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """BFCL function docs -> OpenAI tools. Dots are not allowed in tool names, so they become `_` (as BFCL's
    own OpenAI handler does); the returned map turns a called name back into the BFCL name."""
    tools, back = [], {}
    for f in functions:
        safe = base = re.sub(r"[^a-zA-Z0-9_-]", "_", f["name"])
        n = 1
        while safe in back and back[safe] != f["name"]:
            n += 1
            safe = f"{base}_{n}"
        back[safe] = f["name"]
        back.setdefault(f["name"], f["name"])
        tools.append({"type": "function", "function": {
            "name": safe, "description": f.get("description", ""),
            "parameters": _openai_schema(f.get("parameters") or {"type": "dict", "properties": {}})}})
    return tools, back


def extract_calls(msg: dict[str, Any], names: set[str]) -> list[tuple[str, dict[str, Any]]]:
    """Tool calls from a chat message: `tool_calls` first, else a raw Inkling call left in `content`."""
    calls = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        raw = fn.get("arguments", "{}")
        try:
            args = json.loads(raw) if isinstance(raw, str) and raw.strip() else (raw if isinstance(raw, dict) else {})
        except ValueError:
            args = {"__unparseable__": raw}
        calls.append((str(fn.get("name", "")).strip(), args if isinstance(args, dict) else {}))
    content = str(msg.get("content") or "")
    if not calls and has_inkling_markers(content):
        # Raw Inkling output: every tool segment is a call, offered or not, parseable or not.
        calls = [(n, a if isinstance(a, dict) else {"__unparseable__": a}) for n, a in inkling_tool_calls(content)]
    elif not calls:
        raw_call = parse_raw_inkling_call(content, names)
        if raw_call:
            calls.append(raw_call)
    return calls


def _norm_str(s: str) -> str:
    return re.sub(r"[ ,./\-_*^]", "", s).lower().replace("'", '"')


def _eq(got: Any, want: Any, typ: str = "") -> bool:
    if isinstance(want, str):
        return isinstance(got, str) and _norm_str(got) == _norm_str(want)
    if isinstance(want, bool) or isinstance(got, bool):
        return type(got) is type(want) and got == want
    if isinstance(want, (int, float)):
        if not isinstance(got, (int, float)):
            return False
        if isinstance(got, float) and typ == "integer":
            return False  # BFCL: an int is fine for a float param, a float is not fine for an integer param
        return float(got) == float(want)
    if isinstance(want, list):
        return isinstance(got, list) and len(got) == len(want) and all(_eq(g, w) for g, w in zip(got, want))
    if isinstance(want, dict):
        return _dict_ok(got, want)
    return got == want


def _dict_ok(got: Any, want: dict[str, list[Any]], props: dict[str, Any] | None = None) -> bool:
    """`want` maps each key to its list of accepted values; "" in the list means the key may be omitted."""
    if not isinstance(got, dict) or any(k not in want for k in got):
        return False
    for k, accepted in want.items():
        accepted = accepted if isinstance(accepted, list) else [accepted]
        if k not in got:
            if "" not in accepted:
                return False
        elif not any(_eq(got[k], a, str(((props or {}).get(k) or {}).get("type", ""))) for a in accepted if a != ""):
            return False
    return True


def bfcl_check(calls: list[tuple[str, dict[str, Any]]], ground_truth: list[dict[str, Any]] | None,
               back: dict[str, str], functions: list[dict[str, Any]] | None = None) -> tuple[bool, str]:
    if not ground_truth:  # irrelevance: none of the offered functions fits, so any call is wrong
        return (not calls, "called a function" if calls else "")
    if len(calls) != 1:
        return (False, f"expected 1 call, got {len(calls)}")
    name, args = calls[0]
    want_name, want_args = next(iter(ground_truth[0].items()))
    if back.get(name, name) != want_name:
        return (False, f"wrong function {name!r}")
    props = next(((f.get("parameters") or {}).get("properties") or {}
                  for f in functions or [] if f.get("name") == want_name), {})
    if not _dict_ok(args, want_args, props):
        return (False, f"arguments {json.dumps(args, sort_keys=True)[:200]}")
    return (True, "")


def run_bfcl(client: Client, *, cache: Path, categories: tuple[str, ...] = BFCL_CATEGORIES,
             limit: int | None = None, workers: int = 4) -> dict[str, Any]:
    items = []
    for cat in categories:
        rows = _jsonl(_fetch(BFCL_REPO, BFCL_REV, f"BFCL_v3_{cat}.json", cache))
        answers = {}
        if cat != "irrelevance":
            answers = {r["id"]: r["ground_truth"]
                       for r in _jsonl(_fetch(BFCL_REPO, BFCL_REV, f"possible_answer/BFCL_v3_{cat}.json", cache))}
        items += [(cat, r, answers.get(r["id"])) for r in _stride(rows, limit)]

    def one(item: tuple[str, dict[str, Any], Any]) -> dict[str, Any]:
        cat, row, truth = item
        tools, back = bfcl_tools(row["function"])
        rec: dict[str, Any] = {"id": row["id"], "category": cat}
        try:
            msg, finish = client.chat(list(row["question"][0]), tools=tools, max_tokens=1024)
            calls = extract_calls(msg, set(back))
            ok, why = bfcl_check(calls, truth, back, row["function"])
            if finish == "length" and not calls:
                ok, why = False, "hit max_tokens"
            rec.update(passed=ok, why=why, calls=[[n, a] for n, a in calls],
                       content=str(msg.get("content") or "")[:300])
        except Exception as exc:  # noqa: BLE001  (counted as a failure and reported)
            rec.update(passed=False, error=f"{type(exc).__name__}: {exc}")
        return rec

    results = _map(one, items, workers)
    by_cat = {}
    for cat in categories:
        rs = [r for r in results if r["category"] == cat and "error" not in r]  # request errors are not scored
        by_cat[cat] = {"count": len(rs), "accuracy": round(sum(r["passed"] for r in rs) / max(1, len(rs)), 4)}
    return {
        "benchmark": "bfcl",
        "checker": "phoneref compact AST checker (not the official BFCL scorer)",
        "dataset": f"{BFCL_REPO}@{BFCL_REV}",
        "model": client.model,
        "base_url": client.base_url,
        "limit_per_category": limit,
        # unweighted mean over categories, so irrelevance counts as much as simple
        "score": round(sum(c["accuracy"] for c in by_cat.values()) / max(1, len(by_cat)), 4),
        "by_category": by_cat,
        "errors": sum(1 for r in results if "error" in r),
        "results": results,
    }


# ----------------------------------------------------------------------------------------------- IFEval

def run_ifeval(client: Client, *, cache: Path, limit: int | None = None, workers: int = 4,
               scorer: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = None) -> dict[str, Any]:
    rows = _stride(_jsonl(_fetch(IFEVAL_REPO, IFEVAL_REV, "ifeval_input_data.jsonl", cache)), limit)

    def one(row: dict[str, Any]) -> dict[str, Any]:
        rec = {k: row[k] for k in ("key", "prompt", "instruction_id_list", "kwargs")}
        try:
            msg, finish = client.chat([{"role": "user", "content": row["prompt"]}], max_tokens=1280)
            rec.update(response=str(msg.get("content") or ""), finish_reason=finish)
        except Exception as exc:  # noqa: BLE001
            rec.update(response="", error=f"{type(exc).__name__}: {exc}")
        return rec

    results = _map(one, rows, workers)
    scores = (scorer or score_ifeval_subprocess)([r for r in results if "error" not in r])
    return {
        "benchmark": "ifeval",
        "scorer": LM_EVAL_SPEC,
        "dataset": f"{IFEVAL_REPO}@{IFEVAL_REV}",
        "model": client.model,
        "base_url": client.base_url,
        "limit": limit,
        "score": scores["prompt_level_strict_acc"],
        **scores,
        "errors": sum(1 for r in results if "error" in r),
        "results": results,
    }


def score_ifeval_subprocess(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Score with lm-eval's IFEval code in its own `uv` environment (keeps phoneref stdlib-only)."""
    uv = shutil.which("uv")
    script = Path(__file__).resolve().parents[1] / "scripts" / "score_ifeval.py"
    if uv:
        cmd = [uv, "run", "-q", "--no-project", "--python", "3.12", "--with", LM_EVAL_SPEC, "python", str(script)]
    else:  # e.g. inside a container that already has lm-eval installed
        cmd = [sys.executable, str(script)]
    proc = subprocess.run(cmd, input=json.dumps(results), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"IFEval scoring failed: {proc.stderr[-2000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


# -------------------------------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    import argparse

    from phoneref.chat import REASONING_EFFORT

    ap = argparse.ArgumentParser(prog="phoneref bench", description="BFCL / IFEval regression benchmarks")
    ap.add_argument("which", choices=("bfcl", "ifeval"))
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    ap.add_argument("--model", default=os.environ.get("OPENAI_MODEL", ""))
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--reasoning-effort", default="",
                    help="chat_template_kwargs.reasoning_effort to send (default none sent: our server then uses "
                         f"{REASONING_EFFORT!r}, and hosted APIs would reject the field)")
    ap.add_argument("--extra-body", default="",
                    help='JSON merged into every request, e.g. OpenRouter \'{"reasoning": {"enabled": false}}\'')
    ap.add_argument("--limit", type=_positive, default=None, help="BFCL: per category; IFEval: prompts (stride sample)")
    ap.add_argument("--categories", default=",".join(BFCL_CATEGORIES))
    ap.add_argument("--workers", type=int, default=4, help="parallel requests (use 1 for our single-GPU server)")
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/phoneref/bench"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    client = Client(args.base_url, args.model, api_key_env=args.api_key_env,
                    reasoning_effort=args.reasoning_effort or None,
                    extra_body=parse_extra_body(args.extra_body))
    cache = Path(args.cache)
    if args.which == "bfcl":
        cats = tuple(c.strip() for c in args.categories.split(",") if c.strip())
        report = run_bfcl(client, cache=cache, categories=cats, limit=args.limit, workers=args.workers)
    else:
        report = run_ifeval(client, cache=cache, limit=args.limit, workers=args.workers)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))
    if report["errors"]:
        print(f"WARNING: {report['errors']} request errors (left out of the score); rerun before comparing runs",
              file=sys.stderr)
        return 1
    return 0


def _positive(v: str) -> int:
    n = int(v)
    if n <= 0:
        raise ValueError("--limit must be positive")
    return n


if __name__ == "__main__":
    raise SystemExit(main())
