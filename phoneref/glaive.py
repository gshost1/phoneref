"""General tool-use slice from glaive-function-calling-v2 (Apache-2.0), against forgetting during phone SFT.

Converts Glaive's text format into Halo SFT rows (same shape as `phoneref export-halo`):
``{"messages": [...], "tools": [...], "reasoning_effort": "none"}``

Glaive rows look like::

    system: "SYSTEM: You are a helpful assistant with access to the following functions. Use them if required -\\n{fn}\\n{fn}"
    chat:   "USER: ...\\n\\n\\nASSISTANT: <functioncall> {"name": "f", "arguments": '{"a": 1}'} <|endoftext|>\\n\\n\\n
             FUNCTION RESPONSE: {...}\\n\\n\\nASSISTANT: text <|endoftext|>"

Parsing is strict: a row is dropped (and counted) when a function doc or call does not parse, a call names a
function that is not offered, required arguments are missing, or the turn order is odd.

Decontamination against what we report (`phoneref bench`): every row is dropped that
- uses a function name that also appears in BFCL v3 (any category we fetch), or
- has a user turn equal to, or sharing any word 8-gram with, a BFCL or IFEval prompt.

Sampling is seeded and stratified: tool calls / functions offered but none fits (answer in text) / plain chat.
Stdlib-only; the BFCL/IFEval files come from the pinned revisions in `phoneref.bench`.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any, Iterable

from phoneref.bench import BFCL_REPO, BFCL_REV, IFEVAL_REPO, IFEVAL_REV, _fetch, _jsonl
from phoneref.chat import REASONING_EFFORT

__all__ = ["parse_glaive_row", "BenchIndex", "build_slice"]

GLAIVE_REPO = "glaiveai/glaive-function-calling-v2"
GLAIVE_REV = "e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac"
SYSTEM_PROMPT = "You are a helpful assistant. Call a function only when one of the provided functions fits the request."
DECONTAM_BFCL = ("simple", "multiple", "parallel", "parallel_multiple", "irrelevance", "live_simple", "live_multiple",
                 "live_parallel", "live_parallel_multiple", "live_irrelevance", "live_relevance")
NGRAM = 8
MIX = {"call": 0.6, "no_call": 0.25, "chat": 0.15}
MAX_CHARS = 12000  # ~3k tokens; the render check enforces the real 8192-token limit

_TURN = re.compile(r"(?:^|\n\n+)(USER|ASSISTANT|FUNCTION RESPONSE):", re.S)
_EOT = "<|endoftext|>"


class GlaiveParseError(ValueError):
    pass


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def _grams(text: str, n: int = NGRAM) -> set[str]:
    w = _norm(text).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def _functions(system: str) -> list[dict[str, Any]]:
    if "with no access to external functions" in system:
        return []
    start = system.find("{")
    if start == -1:
        raise GlaiveParseError("system prompt offers functions but has no JSON")
    dec, idx, out = json.JSONDecoder(), start, []
    while idx < len(system):
        while idx < len(system) and system[idx].isspace():
            idx += 1
        if idx >= len(system):
            break
        try:
            obj, idx = dec.raw_decode(system, idx)
        except ValueError as exc:
            raise GlaiveParseError(f"bad function doc: {exc}") from exc
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            raise GlaiveParseError("function doc without a name")
        out.append(obj)
    if not out:
        raise GlaiveParseError("no functions parsed")
    return out


def _call(text: str) -> tuple[str, dict[str, Any]]:
    body = text.split("<functioncall>", 1)[1].replace(_EOT, "").strip()
    m = re.fullmatch(r'\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*(.*)\}', body, re.S)
    if not m:
        raise GlaiveParseError("unparseable functioncall")
    name, raw = m.group(1), m.group(2).strip()
    if raw.startswith("'") and raw.endswith("'"):
        raw = raw[1:-1]
    try:
        args = json.loads(raw) if raw else {}
    except ValueError as exc:
        raise GlaiveParseError(f"bad arguments JSON: {exc}") from exc
    if not isinstance(args, dict):
        raise GlaiveParseError("arguments are not an object")
    return name, args


def parse_glaive_row(row: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """One Glaive row -> (Halo row, kind) with kind in call / no_call / chat. Raises GlaiveParseError."""
    fns = _functions(row.get("system", ""))
    by_name = {f["name"]: f for f in fns}
    chat = row.get("chat", "")
    marks = list(_TURN.finditer(chat))
    if not marks or marks[0].group(1) != "USER":
        raise GlaiveParseError("chat does not start with USER")
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    calls = 0
    pending: str | None = None  # id of the call waiting for its FUNCTION RESPONSE
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(chat)
        text = chat[m.end():end].replace(_EOT, "").strip()
        role = m.group(1)
        if role == "USER":
            if pending:
                raise GlaiveParseError("user turn before the function response")
            if not text:
                raise GlaiveParseError("empty user turn")
            if messages[-1]["role"] == "user":
                raise GlaiveParseError("two user turns in a row")
            messages.append({"role": "user", "content": text})
        elif role == "ASSISTANT":
            if pending:
                raise GlaiveParseError("assistant turn before the function response")
            if "<functioncall>" in text:
                name, args = _call(text)
                fn = by_name.get(name)
                if fn is None:
                    raise GlaiveParseError(f"call to unoffered function {name!r}")
                params = fn.get("parameters") or {}
                required = params.get("required", []) if isinstance(params, dict) else None
                if not isinstance(required, list):
                    raise GlaiveParseError(f"{name}: malformed parameter schema")
                if any(r not in args for r in required):
                    raise GlaiveParseError(f"{name}: missing required arguments")
                calls += 1
                pending = f"call_{calls}"
                tool_calls = [{"id": pending, "type": "function",
                               "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False,
                                                                                  sort_keys=True)}}]
                prev = messages[-1]
                if prev["role"] == "assistant" and not prev.get("tool_calls"):
                    # Glaive often writes "Let me check. <|endoftext|>" and the call as two assistant turns; kept
                    # apart they would teach the model to end its turn before calling. Merge into one turn.
                    prev["tool_calls"] = tool_calls
                else:
                    messages.append({"role": "assistant", "content": "", "tool_calls": tool_calls})
            else:
                if not text:
                    raise GlaiveParseError("empty assistant turn")
                if messages[-1]["role"] == "assistant":
                    raise GlaiveParseError("two assistant text turns in a row")
                messages.append({"role": "assistant", "content": text})
        else:  # FUNCTION RESPONSE
            if not pending:
                raise GlaiveParseError("function response without a call")
            name = messages[-1]["tool_calls"][0]["function"]["name"]
            messages.append({"role": "tool", "tool_call_id": pending, "name": name, "content": text})
            pending = None
    while messages and messages[-1]["role"] != "assistant":
        messages.pop()  # Glaive sometimes ends on a user or tool turn; train only up to the last assistant turn
    if len(messages) < 3:
        raise GlaiveParseError("no assistant turn")
    if messages[-1].get("tool_calls"):
        raise GlaiveParseError("ends on an unanswered call")
    kept_calls = sum(1 for m in messages if m.get("tool_calls"))
    kind = "chat" if not fns else ("call" if kept_calls else "no_call")
    tools = [{"type": "function", "function": {
        "name": f["name"], "description": f.get("description", ""),
        "parameters": f.get("parameters") or {"type": "object", "properties": {}}}} for f in fns]
    return {"messages": messages, "tools": tools, "reasoning_effort": REASONING_EFFORT}, kind


class BenchIndex:
    """BFCL + IFEval prompts and BFCL function names, for decontamination."""

    def __init__(self, prompts: Iterable[str], function_names: Iterable[str]) -> None:
        self.exact = {_norm(p) for p in prompts}
        self.grams: set[str] = set()
        for p in self.exact:
            self.grams |= _grams(p)
        # Raw BFCL names and the names the eval actually offers (`phoneref.bench.bfcl_tools` turns "a.b" into "a_b").
        self.functions = {v for n in function_names for v in (n.lower(), re.sub(r"[^a-z0-9_-]", "_", n.lower()))}

    @classmethod
    def fetch(cls, cache: Path) -> "BenchIndex":
        prompts, names = [], []
        for cat in DECONTAM_BFCL:
            for r in _jsonl(_fetch(BFCL_REPO, BFCL_REV, f"BFCL_v3_{cat}.json", cache)):
                prompts += [m["content"] for turn in r["question"] for m in turn if m.get("role") == "user"]
                names += [f["name"] for f in r.get("function", [])]
        prompts += [r["prompt"] for r in _jsonl(_fetch(IFEVAL_REPO, IFEVAL_REV, "ifeval_input_data.jsonl", cache))]
        return cls(prompts, names)

    def why_contaminated(self, row: dict[str, Any]) -> str:
        for t in row["tools"]:
            if t["function"]["name"].lower() in self.functions:
                return "shared_function_name"
        for m in row["messages"]:
            if m["role"] != "user":
                continue
            if _norm(m["content"]) in self.exact:
                return "exact_prompt"
            if _grams(m["content"]) & self.grams:
                return "ngram_overlap"
        return ""


def build_slice(glaive_rows: list[dict[str, Any]], index: BenchIndex, *, n: int = 400, seed: int = 42,
                mix: dict[str, float] = MIX) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stats: Counter[str] = Counter()
    pools: dict[str, list[dict[str, Any]]] = {k: [] for k in mix}
    for raw in glaive_rows:
        try:
            row, kind = parse_glaive_row(raw)
        except GlaiveParseError:
            stats["drop_parse"] += 1
            continue
        if len(json.dumps(row, ensure_ascii=False)) > MAX_CHARS:
            stats["drop_too_long"] += 1
            continue
        why = index.why_contaminated(row)
        if why:
            stats[f"drop_{why}"] += 1
            continue
        stats[f"clean_{kind}"] += 1
        pools[kind].append(row)
    rng = random.Random(seed)
    quotas = {k: round(n * f) for k, f in mix.items()}
    quotas[max(mix, key=mix.get)] += n - sum(quotas.values())
    picked: list[dict[str, Any]] = []
    for kind in sorted(pools):
        pool = pools[kind]
        rng.shuffle(pool)
        if len(pool) < quotas[kind]:
            raise ValueError(f"only {len(pool)} clean {kind} rows for a quota of {quotas[kind]}")
        picked += pool[:quotas[kind]]
    rng.shuffle(picked)
    return picked, {"input_rows": len(glaive_rows), **dict(sorted(stats.items())), "quotas": quotas,
                    "output_rows": len(picked)}


def main(argv: list[str] | None = None) -> int:
    import argparse
    import os

    ap = argparse.ArgumentParser(prog="phoneref glaive-slice", description=__doc__.splitlines()[0])
    ap.add_argument("--src", default=None, help="glaive-function-calling-v2.json (fetched at the pinned revision if omitted)")
    ap.add_argument("--out", required=True, help="output JSONL of Halo rows")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/phoneref/bench"))
    args = ap.parse_args(argv)
    cache = Path(args.cache)
    src = Path(args.src) if args.src else _fetch(GLAIVE_REPO, GLAIVE_REV, "glaive-function-calling-v2.json", cache)
    rows, stats = build_slice(json.loads(src.read_text(encoding="utf-8")), BenchIndex.fetch(cache),
                              n=args.n, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            line = json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
            fh.write(line)
            h.update(line.encode())
    manifest = {"source": f"{GLAIVE_REPO}@{GLAIVE_REV}", "license": "apache-2.0", "seed": args.seed,
                "decontaminated_against": {"bfcl": f"{BFCL_REPO}@{BFCL_REV}", "bfcl_categories": DECONTAM_BFCL,
                                           "ifeval": f"{IFEVAL_REPO}@{IFEVAL_REV}", "ngram": NGRAM},
                "stats": stats, "sha256": h.hexdigest()}
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
