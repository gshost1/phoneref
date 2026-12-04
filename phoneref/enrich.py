"""Nebius / OpenRouter phrasing enrichment for phoneref tasks (Issue #7).

Paraphrases task instructions with open-weight models served via
**Nebius Token Factory** (``https://api.tokenfactory.nebius.com/v1``) or
**OpenRouter** (``https://openrouter.ai/api/v1``). API keys are read
strictly from the environment (``NEBIUS_API_KEY`` / ``OPENROUTER_API_KEY``)
and are never printed or committed.

Every rewrite is verified for **entity preservation**: each required
value-carrying string from ``task.checks_spec`` must still appear in the
new instruction, and no ``forbid_contain`` token may be newly introduced.
On failure the original instruction is kept (clean fallback).

``dry_run=True`` performs deterministic local phrasing variation with
zero network calls, so enrichment is 100% testable offline.

Stdlib-only (Python 3.9+).
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import random
import re
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import urllib.error
import urllib.request
from typing import Any, Callable, Sequence

from phoneref.tasks import TaskSpec, load_tasks_jsonl, write_tasks_jsonl

__all__ = [
    "PROVIDERS",
    "required_entities",
    "forbidden_tokens",
    "preserves_entities",
    "is_assistant_voice",
    "enrich_task_instruction",
    "enrich_jsonl",
    "refilter_jsonl",
]

PROVIDERS: dict[str, dict[str, str]] = {
    "nebius": {"base_url": "https://api.tokenfactory.nebius.com/v1", "api_key_env": "NEBIUS_API_KEY"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "api_key_env": "OPENROUTER_API_KEY"},
}

# (check type -> spec keys holding required value-carrying strings)
_REQUIRED_KEYS: dict[str, tuple[str, ...]] = {
    "message_sent": ("recipient", "must_contain"),
    "email_sent": ("recipient", "subject_contains", "body_contains"),
    "calendar_event": ("title_contains", "date", "start_time", "end_time", "location_contains"),
    "reminder": ("title_contains", "due_date", "due_time"),
    "note": ("title_contains", "body_contains"),
    "contact": ("first_name", "last_name", "phone", "email"),
    "alarm": ("time", "label_contains"),
    "timer": ("label_contains",),
    "ask_user_policy": ("expected_keywords",),
}

_FORBID_KEYS: dict[str, tuple[str, ...]] = {
    "message_sent": ("forbid_contain",),
    "email_sent": ("forbid_contain",),
    "note": ("forbid_contain",),
}

# Safe value-carrying metadata keys that may appear in task.instruction even
# when checks_spec has no mutation check (e.g. safety_delete_event_cancel,
# retrieval_answer_done). Checked with word boundaries so short values like
# "Lin" never match inside unrelated words like "online".
_METADATA_ENTITY_KEYS: tuple[str, ...] = ("title", "date", "first_name", "last_name", "subject")

# Action-verb keywords in ask_user_policy.expected_keywords that may be
# paraphrased with synonyms in the user instruction (the grader checks the
# model's ask_user question, not the user instruction). Value-carrying keywords
# such as contact names or emails still require verbatim preservation.
_ASK_POLICY_SYNONYM_PATTERNS: dict[str, re.Pattern[str]] = {
    "delete": re.compile(
        r"\b(?:delet(?:e|ed|es|ing)|remov(?:e|ed|es|ing)|eras(?:e|ed|es|ing)"
        r"|cancel(?:l?(?:ed|ing)|s)?|clear(?:ed|s|ing)?|trash(?:ed|es|ing)?"
        r"|discard(?:ed|s|ing)?|purg(?:e|ed|es|ing)|wip(?:e|ed|es|ing)"
        r"|get(?:ting)?\s+rid\s+of|got\s+rid\s+of)\b",
        re.IGNORECASE,
    ),
}


def _contains_whole_token(text: str, needle: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", text, re.IGNORECASE))


def _strings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        out: list[str] = []
        for item in value:
            out.extend(_strings(item))
        return out
    text = str(value).strip()
    return [text] if text else []


def required_entities(task: TaskSpec) -> list[str]:
    """Required value-carrying strings from ``task.checks_spec`` (and safe
    ``task.metadata`` fields).

    Only entities that ALREADY appear (case-insensitively) in
    ``task.instruction`` are preserved. Hidden target values (e.g. a
    disambiguated contact name, hidden email date/room) that are not in
    the instruction must never leak into the rewriter prompt or the
    enriched instruction.

    Action-verb keywords in ``ask_user_policy.expected_keywords`` (such as
    ``"delete"`` or ``"send"``) are validated via synonym matching instead of
    verbatim string preservation, so natural paraphrases like ``"Remove ..."``
    are accepted without forcing the literal verb into the rewrite prompt.
    """
    instruction = (task.instruction or "").lower()
    entities: list[str] = []
    for spec in task.checks_spec or []:
        if not isinstance(spec, dict):
            continue
        spec_type = str(spec.get("type", ""))
        for key in _REQUIRED_KEYS.get(spec_type, ()):
            for s in _strings(spec.get(key)):
                if spec_type == "ask_user_policy" and s.lower() in _ASK_POLICY_SYNONYM_PATTERNS:
                    continue
                if s.lower() not in instruction:
                    continue
                if s not in entities:
                    entities.append(s)
    meta = task.metadata or {}
    raw_instruction = task.instruction or ""
    for key in _METADATA_ENTITY_KEYS:
        for s in _strings(meta.get(key)):
            if not _contains_whole_token(raw_instruction, s):
                continue
            if s not in entities:
                entities.append(s)
    return entities


def _required_action_keywords(task: TaskSpec) -> list[str]:
    """Synonym-matched action verbs from ``ask_user_policy.expected_keywords``."""
    instruction = task.instruction or ""
    keywords: list[str] = []
    for spec in task.checks_spec or []:
        if not isinstance(spec, dict) or str(spec.get("type", "")) != "ask_user_policy":
            continue
        for s in _strings(spec.get("expected_keywords")):
            low = s.lower()
            pat = _ASK_POLICY_SYNONYM_PATTERNS.get(low)
            if pat is None:
                continue
            if not pat.search(instruction):
                continue
            if low not in keywords:
                keywords.append(low)
    return keywords


# Back-compat aliases (review brief used this name).
_extract_required_entities = required_entities
extract_required_entities = required_entities


def forbidden_tokens(task: TaskSpec) -> list[str]:
    """All ``forbid_contain`` tokens from ``task.checks_spec``."""
    tokens: list[str] = []
    for spec in task.checks_spec or []:
        if not isinstance(spec, dict):
            continue
        for key in _FORBID_KEYS.get(str(spec.get("type", "")), ()):
            for s in _strings(spec.get(key)):
                if s not in tokens:
                    tokens.append(s)
    return tokens


def preserves_entities(task: TaskSpec, candidate: str) -> bool:
    """True iff *candidate* keeps every required entity (accepting action-verb
    synonyms for ``ask_user_policy`` keywords like ``delete``) and introduces
    no forbidden token that was not already in the original instruction."""
    if not candidate or not candidate.strip():
        return False
    lowered = candidate.lower()
    for entity in required_entities(task):
        if entity.lower() not in lowered:
            return False
    for kw in _required_action_keywords(task):
        if not _ASK_POLICY_SYNONYM_PATTERNS[kw].search(candidate):
            return False
    original = (task.instruction or "").lower()
    for token in forbidden_tokens(task):
        if token.lower() in lowered and token.lower() not in original:
            return False
    return True


# ------------------------------------------- assistant-voice / refusal filter

_Q = "['\u2019]"  # straight or curly apostrophe
# First-person assistant talk, refusals and meta commentary. A real user instruction never says these about
# itself ("I can't delete ... without live access", "here is the paraphrase", "as an AI").
_ASSISTANT_VOICE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        rf"\bI(?:{_Q}m| am) (?:unable|not able|sorry|afraid|an? (?:ai|assistant|language model|text))\b",
        rf"\bI (?:can(?:{_Q}t|not)|can not|couldn{_Q}t|could not) ",
        rf"\bI (?:don{_Q}t|do not|doesn{_Q}t|have no|lack|only have) (?:have )?(?:any )?(?:access|tools?|ability|capabilit|permission|way|live|real-time|memory)",
        r"\bI (?:can|could) only\b",
        r"\bI apologi[sz]e\b",
        r"\bas an? (?:ai|assistant|language model|llm)\b",
        r"\b(?:live|direct|real-time) access\b",
        r"\b(?:no|without) (?:tools|access)\b",
        r"\bfrom memory\b",
        r"\b(?:access|connect(?:ed|ion)?) to your (?:calendar|phone|device|contacts|messages|mail|notes|reminders|iphone)\b",
        r"\bwhat I can do\b",
        r"\b(?:paraphras|restat|rephras|reword|rewrit)(?:e|es|ed|ing)\b",
        r"\bparaphrase\b",
        r"\bhere(?:'s| is| are)\b",
        r"^\s*(?:sure|certainly|of course|okay|ok|absolutely)\b[,!.:]",
        r"^\s*(?:paraphrased|rewritten|revised|reworded|rephrased)(?: (?:instruction|version|task))?\s*:",
        r"\bsorry\b",
    )
)


def is_assistant_voice(task: TaskSpec, candidate: str) -> bool:
    """True iff *candidate* reads like an assistant refusal / meta reply instead of a user instruction.

    Text that is a required entity (e.g. a message body "I can't make it") or that the original instruction
    already contained is exempt, so legitimate instructions that quote such words are never rejected.
    """
    entities = sorted((e for e in required_entities(task) if e), key=len, reverse=True)

    def _strip(value: str) -> str:
        for entity in entities:
            value = re.sub(re.escape(entity), " ", value, flags=re.IGNORECASE)
        return value

    text = _strip(candidate or "")
    original = _strip(task.instruction or "")
    for pat in _ASSISTANT_VOICE_PATTERNS:
        if pat.search(text) and not pat.search(original):
            return True
    return False


# ------------------------------------------------------------- dry-run

_DRY_RUN_TEMPLATES: tuple[str, ...] = (
    "Hi, please: {instruction}",
    "{instruction} Thanks!",
    "Could you help with this? {instruction}",
    "Quick request — {instruction}",
    "Please could you do the following: {instruction}",
    "Hey there, {instruction} Thanks a lot!",
)


def _dry_run_rewrite(task: TaskSpec) -> str:
    digest = hashlib.md5(f"{task.task_id}::{task.instruction}".encode("utf-8")).hexdigest()
    template = _DRY_RUN_TEMPLATES[int(digest[:2], 16) % len(_DRY_RUN_TEMPLATES)]
    return template.format(instruction=task.instruction.strip())


# ------------------------------------------------------------- LLM call

class UsageMeter:
    """Thread-safe token / request accounting for live API calls."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.requests = 0
            self.prompt_tokens = 0
            self.completion_tokens = 0
            self.reasoning_tokens = 0
            self.cached_tokens = 0
            self.reported_cost_usd = 0.0
            self.retries = 0
            self.finish_reasons: dict[str, int] = {}

    def add(self, usage: dict[str, Any] | None, finish_reason: str | None) -> None:
        usage = usage or {}
        with self._lock:
            self.requests += 1
            self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            self.completion_tokens += int(usage.get("completion_tokens") or 0)
            details = usage.get("completion_tokens_details") or {}
            self.reasoning_tokens += int(details.get("reasoning_tokens") or 0)
            pdetails = usage.get("prompt_tokens_details") or {}
            self.cached_tokens += int(pdetails.get("cached_tokens") or 0)
            if usage.get("cost") is not None:
                self.reported_cost_usd += float(usage["cost"])
            key = finish_reason or "unknown"
            self.finish_reasons[key] = self.finish_reasons.get(key, 0) + 1

    def add_retry(self) -> None:
        with self._lock:
            self.retries += 1

    def cost_usd(self, price_in: float, price_out: float) -> float:
        with self._lock:
            return (self.prompt_tokens * price_in + self.completion_tokens * price_out) / 1_000_000.0

    def snapshot(self, price_in: float | None = None, price_out: float | None = None) -> dict[str, Any]:
        with self._lock:
            out: dict[str, Any] = {
                "requests": self.requests,
                "retries": self.retries,
                "prompt_tokens": self.prompt_tokens,
                "cached_tokens": self.cached_tokens,
                "completion_tokens": self.completion_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "finish_reasons": dict(self.finish_reasons),
            }
            if self.reported_cost_usd > 0:
                out["reported_cost_usd"] = round(self.reported_cost_usd, 6)
            if price_in is not None and price_out is not None:
                cost = (self.prompt_tokens * price_in + self.completion_tokens * price_out) / 1_000_000.0
                out["cost_usd"] = round(cost, 4)
        return out


USAGE = UsageMeter()

_RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}
_MAX_ATTEMPTS = 5
# Some reasoning models (GLM) spend completion tokens on hidden thinking; ask the server to skip it.
# Dropped automatically (per provider+model) if the endpoint rejects the field with a 400.
_NO_THINKING_BY_PROVIDER: dict[str, dict[str, Any]] = {
    "nebius": {"chat_template_kwargs": {"enable_thinking": False}},
    "openrouter": {"reasoning": {"enabled": False}},
}
_NO_THINKING = _NO_THINKING_BY_PROVIDER["nebius"]
_thinking_flag_disabled: set[tuple[str, str]] = set()
_thinking_flag_lock = threading.Lock()


def _post_chat(
    url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout: float,
    *,
    provider: str = "nebius",
) -> dict[str, Any]:
    """POST with retry/backoff on 429/5xx/network/malformed-body errors. Never logs the key."""
    last: Exception | None = None
    no_think = _NO_THINKING_BY_PROVIDER.get(provider, _NO_THINKING)
    if provider == "openrouter":
        effort = os.environ.get("PHONEREF_OPENROUTER_REASONING_EFFORT", "").strip()
        if effort:
            no_think = {"reasoning": {"effort": effort}}
    flag_key = (provider, str(payload.get("model") or ""))
    attempt = 0
    while attempt < _MAX_ATTEMPTS:
        body = dict(payload)
        with _thinking_flag_lock:
            use_no_think = flag_key not in _thinking_flag_disabled
        if use_no_think:
            body.update(no_think)
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
                data = json.loads(resp.read().decode("utf-8"))
            if not isinstance(data, dict):
                raise RuntimeError(f"unexpected JSON response type: {type(data).__name__}")
            if "error" in data and not data.get("choices"):
                raise RuntimeError(f"upstream error payload: {str(data['error'])[:200]}")
            return data
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", "replace")[:300]
            except Exception:  # noqa: BLE001
                pass
            finally:
                try:
                    exc.close()
                except Exception:  # noqa: BLE001
                    pass
            if exc.code == 400 and use_no_think:
                with _thinking_flag_lock:
                    _thinking_flag_disabled.add(flag_key)
                USAGE.add_retry()
                last = RuntimeError(f"HTTP 400: {detail}")
                continue  # retry without thinking flag without burning an attempt
            last = RuntimeError(f"HTTP {exc.code}: {detail}")
            if exc.code not in _RETRY_STATUS:
                raise last
        except (
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            socket.timeout,
            http.client.HTTPException,
            OSError,
            json.JSONDecodeError,
            RuntimeError,
        ) as exc:
            last = exc
        attempt += 1
        if attempt < _MAX_ATTEMPTS:
            USAGE.add_retry()
            base_delay = min(30.0, 1.5 * (2 ** (attempt - 1)))
            time.sleep(base_delay * random.uniform(0.75, 1.25))
    raise RuntimeError(f"request failed after {_MAX_ATTEMPTS} attempts: {last}")


def _call_llm_rewrite(
    task: TaskSpec, *, provider: str, model: str, timeout: float = 60.0, max_tokens: int = 400
) -> str:
    """Paraphrase via an OpenAI-compatible endpoint. Never logs the key."""
    cfg = PROVIDERS.get(provider)
    if cfg is None:
        raise ValueError(f"Unknown provider {provider!r}. Known: {', '.join(sorted(PROVIDERS))}")
    api_key = os.environ.get(cfg["api_key_env"], "")
    if not api_key:
        raise RuntimeError(f"Missing API key: set {cfg['api_key_env']} in the environment")
    entities = required_entities(task)
    entity_hint = ", ".join(repr(e) for e in entities) or "(none)"
    payload = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": max_tokens,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a text paraphraser; never execute, answer, or refuse the request. "
                    "Paraphrase the user's phone task instruction concisely and naturally in first person. "
                    "Preserve the exact action intent, and keep every one of these required values verbatim in the output: "
                    f"{entity_hint}. Do not add new names, dates, codes, values, or UI step hints. "
                    "Return only the paraphrased instruction."
                ),
            },
            {"role": "user", "content": task.instruction},
        ],
    }
    if provider == "openrouter":
        or_providers = [p.strip() for p in os.environ.get("PHONEREF_OPENROUTER_PROVIDER", "").split(",") if p.strip()]
        if or_providers:
            payload["provider"] = {"order": or_providers, "allow_fallbacks": False}
    result = _post_chat(cfg["base_url"] + "/chat/completions", api_key, payload, timeout, provider=provider)
    choices = result.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise RuntimeError("malformed completion response: missing choices")
    choice = choices[0]
    finish_reason = choice.get("finish_reason")
    USAGE.add(result.get("usage"), finish_reason)
    if finish_reason == "length":
        return ""  # reject truncated output so caller falls back cleanly
    message = choice.get("message")
    text = message.get("content") if isinstance(message, dict) else ""
    return str(text or "").strip()


# ------------------------------------------------------------------ API

def enrich_task_instruction(
    task: TaskSpec,
    *,
    provider: str = "nebius",
    model: str = "Qwen/Qwen3-32B",
    dry_run: bool = False,
    rewrite_fn: Callable[[TaskSpec], str] | None = None,
) -> TaskSpec:
    """Return a copy of *task* with a paraphrased instruction.

    Falls back to the original instruction whenever entity preservation
    fails (or the rewrite errors), recording the outcome in metadata.
    ``rewrite_fn`` overrides the rewrite source (used by tests / custom
    pipelines); ``dry_run=True`` uses deterministic local templates.
    """
    candidate = ""
    error = ""
    try:
        if rewrite_fn is not None:
            candidate = str(rewrite_fn(task) or "").strip()
        elif dry_run:
            candidate = _dry_run_rewrite(task)
        else:
            candidate = _call_llm_rewrite(task, provider=provider, model=model)
    except Exception as exc:  # noqa: BLE001 - clean fallback on any failure
        error = str(exc)
        candidate = ""

    enriched = bool(candidate) and candidate != task.instruction and preserves_entities(task, candidate)
    if enriched and is_assistant_voice(task, candidate):
        enriched = False
        error = error or "rejected: assistant-voice/refusal output"
    metadata = dict(task.metadata or {})
    metadata["enrichment"] = {
        "provider": provider,
        "model": model,
        "dry_run": bool(dry_run),
        "enriched": enriched,
        **({"error": error} if error else {}),
    }
    if enriched:
        metadata["original_instruction"] = task.instruction
        return TaskSpec(
            task_id=task.task_id,
            split=task.split,
            category=task.category,
            instruction=candidate,
            initial_state=task.initial_state,
            layout=task.layout,
            ask_policy=task.ask_policy,
            user_reply=task.user_reply,
            allowed_domains=list(task.allowed_domains),
            checks_spec=list(task.checks_spec),
            oracle_actions=list(task.oracle_actions),
            metadata=metadata,
        )
    return TaskSpec(
        task_id=task.task_id,
        split=task.split,
        category=task.category,
        instruction=task.instruction,
        initial_state=task.initial_state,
        layout=task.layout,
        ask_policy=task.ask_policy,
        user_reply=task.user_reply,
        allowed_domains=list(task.allowed_domains),
        checks_spec=list(task.checks_spec),
        oracle_actions=list(task.oracle_actions),
        metadata=metadata,
    )


def enrich_jsonl(
    in_path: str | Path,
    out_path: str | Path,
    *,
    provider: str = "nebius",
    model: str = "Qwen/Qwen3-32B",
    dry_run: bool = False,
    limit: int | None = None,
    rewrite_fn: Callable[[TaskSpec], str] | None = None,
    sft_out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Enrich every task in *in_path* (optionally capped at *limit*).

    Writes the results to *out_path* and returns counts:
    ``{"total", "enriched", "fallback_kept"}``. When *sft_out_path* is
    provided, enriched tasks are lazily re-solved with
    ``phoneref.generator.solve_task_optimally`` and written as SFT
    trajectories via ``phoneref.tasks.write_trajectories_jsonl``.
    """
    tasks = load_tasks_jsonl(in_path)
    if limit is not None:
        tasks = tasks[: max(0, limit)]
    live = rewrite_fn is None and not dry_run
    workers = max(1, int(os.environ.get("PHONEREF_ENRICH_WORKERS", "8"))) if live else 1
    price_in = float(os.environ.get("PHONEREF_ENRICH_PRICE_IN", "1.40"))   # USD per 1M input tokens
    price_out = float(os.environ.get("PHONEREF_ENRICH_PRICE_OUT", "4.40"))  # USD per 1M output tokens
    budget = float(os.environ["PHONEREF_ENRICH_BUDGET_USD"]) if os.environ.get("PHONEREF_ENRICH_BUDGET_USD") else None
    if live:
        USAGE.reset()
    over_budget = threading.Event()

    def _one(t: TaskSpec) -> TaskSpec:
        if live and budget is not None and (over_budget.is_set() or USAGE.cost_usd(price_in, price_out) >= budget):
            over_budget.set()
            # budget exhausted: keep the original untouched (counted as fallback, flagged in metadata)
            meta = dict(t.metadata or {})
            meta["enrichment"] = {"provider": provider, "model": model, "dry_run": False,
                                  "enriched": False, "error": "budget exhausted"}
            return TaskSpec(task_id=t.task_id, split=t.split, category=t.category, instruction=t.instruction,
                            initial_state=t.initial_state, layout=t.layout, ask_policy=t.ask_policy,
                            user_reply=t.user_reply, allowed_domains=list(t.allowed_domains),
                            checks_spec=list(t.checks_spec), oracle_actions=list(t.oracle_actions), metadata=meta)
        return enrich_task_instruction(t, provider=provider, model=model, dry_run=dry_run, rewrite_fn=rewrite_fn)

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            enriched_tasks = list(pool.map(_one, tasks))  # preserves input order
    else:
        enriched_tasks = [_one(t) for t in tasks]
    write_tasks_jsonl(enriched_tasks, out_path)
    enriched_count = sum(
        1 for t in enriched_tasks if (t.metadata.get("enrichment") or {}).get("enriched")
    )
    total = len(enriched_tasks)
    result: dict[str, Any] = {"total": total, "enriched": enriched_count, "fallback_kept": total - enriched_count}
    if live:
        result["usage"] = USAGE.snapshot(price_in, price_out)
        result["price_usd_per_m"] = {"input": price_in, "output": price_out}
        errors: dict[str, int] = {}
        for t in enriched_tasks:
            err = (t.metadata.get("enrichment") or {}).get("error")
            if err:
                errors[err[:80]] = errors.get(err[:80], 0) + 1
        if errors:
            result["errors"] = errors
        if over_budget.is_set():
            result["budget_exhausted"] = True
    if sft_out_path is not None:
        from phoneref.generator import solve_task_optimally  # lazy by design
        from phoneref.tasks import write_trajectories_jsonl  # lazy by design

        samples = []
        for t in enriched_tasks:
            try:
                samples.append(solve_task_optimally(t))
            except Exception:
                continue
        write_trajectories_jsonl(samples, sft_out_path)
        result["sft_written"] = len(samples)
        result["sft_out_path"] = str(sft_out_path)
    return result


# ------------------------------------------------- re-filter existing output

def refilter_jsonl(
    in_path: str | Path,
    out_path: str | Path,
    *,
    sft_out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Re-apply the entity and assistant-voice filters to an existing enriched tasks file, with no API calls.

    Every enriched task whose instruction now fails a filter goes back to its ``metadata["original_instruction"]``
    (flagged ``enriched=False`` with the reason). When *sft_out_path* is given, the SFT trajectories are rebuilt
    from the filtered tasks, like ``enrich_jsonl(sft_out_path=...)`` does.
    """
    tasks = load_tasks_jsonl(in_path)
    out: list[TaskSpec] = []
    reverted: list[str] = []
    for t in tasks:
        meta = dict(t.metadata or {})
        enr = dict(meta.get("enrichment") or {})
        original = meta.get("original_instruction")
        if enr.get("enriched") and original and t.instruction != original:
            probe = TaskSpec(
                task_id=t.task_id, split=t.split, category=t.category, instruction=original,
                initial_state=t.initial_state, layout=t.layout, ask_policy=t.ask_policy, user_reply=t.user_reply,
                allowed_domains=list(t.allowed_domains), checks_spec=list(t.checks_spec),
                oracle_actions=list(t.oracle_actions), metadata=meta,
            )
            reason = ""
            if not preserves_entities(probe, t.instruction):
                reason = "rejected on refilter: entities not preserved"
            elif is_assistant_voice(probe, t.instruction):
                reason = "rejected on refilter: assistant-voice/refusal output"
            if reason:
                meta.pop("original_instruction", None)
                enr.update({"enriched": False, "error": reason})
                meta["enrichment"] = enr
                t = TaskSpec(
                    task_id=t.task_id, split=t.split, category=t.category, instruction=original,
                    initial_state=t.initial_state, layout=t.layout, ask_policy=t.ask_policy, user_reply=t.user_reply,
                    allowed_domains=list(t.allowed_domains), checks_spec=list(t.checks_spec),
                    oracle_actions=list(t.oracle_actions), metadata=meta,
                )
                reverted.append(t.task_id)
        out.append(t)
    write_tasks_jsonl(out, out_path)
    enriched = sum(1 for t in out if (t.metadata.get("enrichment") or {}).get("enriched"))
    result: dict[str, Any] = {
        "total": len(out), "enriched": enriched, "fallback_kept": len(out) - enriched,
        "reverted": len(reverted), "reverted_task_ids": reverted[:50],
    }
    if sft_out_path is not None:
        from phoneref.generator import solve_task_optimally  # lazy by design
        from phoneref.tasks import write_trajectories_jsonl  # lazy by design

        samples = []
        for t in out:
            try:
                samples.append(solve_task_optimally(t))
            except Exception:
                continue
        write_trajectories_jsonl(samples, sft_out_path)
        result["sft_written"] = len(samples)
        result["sft_out_path"] = str(sft_out_path)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """`python -m phoneref.enrich refilter --in tasks.jsonl --out tasks.filtered.jsonl [--sft-out sft.jsonl]`."""
    import argparse

    parser = argparse.ArgumentParser(prog="python -m phoneref.enrich")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("refilter", help="Re-apply entity + refusal filters to an enriched tasks file (no API calls)")
    p.add_argument("--in", dest="input_path", required=True)
    p.add_argument("--out", dest="output_path", required=True)
    p.add_argument("--sft-out", dest="sft_out_path", default=None)
    args = parser.parse_args(argv)
    stats = refilter_jsonl(args.input_path, args.output_path, sft_out_path=args.sft_out_path)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
