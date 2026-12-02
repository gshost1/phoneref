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
import json
import os
from pathlib import Path
import urllib.request
from typing import Any, Callable, Sequence

from phoneref.tasks import TaskSpec, load_tasks_jsonl, write_tasks_jsonl

__all__ = [
    "PROVIDERS",
    "required_entities",
    "forbidden_tokens",
    "preserves_entities",
    "enrich_task_instruction",
    "enrich_jsonl",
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
    """Required value-carrying strings from ``task.checks_spec``.

    Only entities that ALREADY appear (case-insensitively) in
    ``task.instruction`` are preserved. Hidden target values (e.g. a
    disambiguated contact name, hidden email date/room) that are not in
    the instruction must never leak into the rewriter prompt or the
    enriched instruction.
    """
    instruction = (task.instruction or "").lower()
    entities: list[str] = []
    for spec in task.checks_spec or []:
        if not isinstance(spec, dict):
            continue
        for key in _REQUIRED_KEYS.get(str(spec.get("type", "")), ()):
            for s in _strings(spec.get(key)):
                if s.lower() not in instruction:
                    continue
                if s not in entities:
                    entities.append(s)
    return entities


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
    """True iff *candidate* keeps every required entity and introduces no
    forbidden token that was not already in the original instruction."""
    if not candidate or not candidate.strip():
        return False
    lowered = candidate.lower()
    for entity in required_entities(task):
        if entity.lower() not in lowered:
            return False
    original = (task.instruction or "").lower()
    for token in forbidden_tokens(task):
        if token.lower() in lowered and token.lower() not in original:
            return False
    return True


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

def _call_llm_rewrite(
    task: TaskSpec, *, provider: str, model: str, timeout: float = 60.0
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
        "messages": [
            {
                "role": "system",
                "content": (
                    "Paraphrase the user's phone task instruction concisely and naturally. "
                    "Keep every one of these required values verbatim in the output: "
                    f"{entity_hint}. Do not add new names, dates, codes, or values. "
                    "Return only the paraphrased instruction."
                ),
            },
            {"role": "user", "content": task.instruction},
        ],
    }
    req = urllib.request.Request(
        cfg["base_url"] + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        result = json.loads(resp.read().decode("utf-8"))
    text = result["choices"][0]["message"].get("content") or ""
    return str(text).strip()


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
    enriched_tasks = [
        enrich_task_instruction(
            t, provider=provider, model=model, dry_run=dry_run, rewrite_fn=rewrite_fn
        )
        for t in tasks
    ]
    write_tasks_jsonl(enriched_tasks, out_path)
    enriched_count = sum(
        1 for t in enriched_tasks if (t.metadata.get("enrichment") or {}).get("enriched")
    )
    total = len(enriched_tasks)
    result: dict[str, Any] = {"total": total, "enriched": enriched_count, "fallback_kept": total - enriched_count}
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
