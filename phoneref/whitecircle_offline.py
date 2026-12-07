"""White Circle partner-track wiring for phoneref's Halo Offline GRPO.

Pipeline (see ``recipes/phoneref-offline-grpo-whitecircle.yaml`` and ``scripts/run_whitecircle_prep.sh``)::

    build   candidate multi-turn phone episodes  ->  Halo Offline GRPO rows {prompt, completions, tools, reasoning_effort}
            (+ ``sim_rewards`` from the deterministic simulator reward, ``phoneref.grpo_reward.score_actions``)
    halo run create-whitecircle-policies / score-offline-grpo     (White Circle scores every completion, ``view: full``)
    blend   simulator score + White Circle score  ->  final ``rewards`` column the offline trainer reads
    patch   recipe template + real environment id / region / policy ids  ->  runnable scoring YAML + training YAML

Everything here is stdlib-only plus this repo. It never reads, writes or logs an API key: the key lives in the
``WHITECIRCLE_API_KEY`` environment variable for ``halo`` alone, and every file this module writes is scanned for
key-shaped strings before it is kept.

Schemas verified against ``whitecircle/halo`` (branch ``competition``):

* policies file (``scripts/before_training/create_whitecircle_policies.py``; ``recipes/whitecircle_policies.json`` uses Halo's
  ``flagged_content`` / ``allowed_content`` string-list format, which Halo's create script maps to White Circle's REST
  ``rules: [{"flagged_content" | "allowed_content": str}]``): a JSON object ``{set name: [policy, ...]}`` or
  ``{set name: {"checklist", "allowed_content", "items"}}``; a policy is ``{"name", "flagged_content" (non-empty list of
  non-empty strings), "allowed_content" (list of strings)}`` and nothing else.
* offline GRPO rows (``agent-docs/training-methods/grpo/offline.md``): ``prompt`` = message list, ``completions`` = one message
  list per completion, ``rewards`` = one finite float per completion; ``tools_field`` / ``reasoning_effort_field`` columns are
  passed to ``apply_chat_template``.
* ``halo run score-offline-grpo <yaml> --input --output [--answer_field]`` keeps every other row column, drops completions a
  term could not score and drops rows left empty, so :func:`blend_rewards` re-aligns by completion content, never by position.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from phoneref.chat import REASONING_EFFORT, SYSTEM_PROMPT, format_assistant_tool_call, format_tool_result, format_user_turn
from phoneref.grpo_reward import RewardWeights, score_actions
from phoneref.schema import TOOL_SCHEMAS

__all__ = [
    "PolicyFileError",
    "SecretLeakError",
    "validate_policy_file",
    "validate_offline_row",
    "actions_from_completion",
    "build_offline_grpo_rows",
    "generate_smoke_rows",
    "blend_rewards",
    "patch_recipe_rewards",
    "parse_rewards_block",
    "assert_no_secrets",
    "sim_reward_range",
    "write_jsonl",
    "read_jsonl",
]

REPO = Path(__file__).resolve().parents[1]
DEFAULT_POLICIES = REPO / "recipes" / "whitecircle_policies.json"
DEFAULT_RECIPE = REPO / "recipes" / "phoneref-offline-grpo-whitecircle.yaml"

_POLICY_KEYS = frozenset({"name", "flagged_content", "allowed_content"})
_CHECKLIST_KEYS = frozenset({"checklist", "allowed_content", "items"})
_MESSAGE_ROLES = frozenset({"system", "user", "assistant", "tool"})
_REGIONS = ("us", "eu")
# White Circle keys are `wc-...`, `wcus-...` (US) and `wceu-...` (EU); nothing key-shaped may reach a file this module writes.
_SECRET_RE = re.compile(r"\bwc(?:eu|us)?-[A-Za-z0-9_\-]{10,}|Bearer\s+[A-Za-z0-9._\-]{16,}")
# `\Z`, not `$`: `$` also matches before a trailing newline, which would break the rendered YAML.
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-]{5,127}\Z")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f\x85\u2028\u2029]")


class PolicyFileError(ValueError):
    """The policies JSON does not match what ``halo run create-whitecircle-policies`` accepts."""


class SecretLeakError(ValueError):
    """A string that looks like an API key was about to be written."""


# ---------------------------------------------------------------------------------------------------------------------
# JSONL + secrets


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def assert_no_secrets(text: str, *, label: str = "output") -> None:
    """Raise if *text* holds a key-shaped string or the live ``WHITECIRCLE_API_KEY`` value (never echoed in the error)."""
    if _SECRET_RE.search(text):
        raise SecretLeakError(f"{label} contains a string that looks like an API key; refusing to write it")
    key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if len(key) >= 8 and key in text:
        raise SecretLeakError(f"{label} contains the value of WHITECIRCLE_API_KEY; refusing to write it")


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> int:
    lines = [json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows]
    body = "".join(line + "\n" for line in lines)
    assert_no_secrets(body, label=str(path))
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(body, encoding="utf-8")
    return len(lines)


# ---------------------------------------------------------------------------------------------------------------------
# 1. policy file


def _string_list(value: object, *, label: str, allow_empty: bool) -> list[str]:
    ok = isinstance(value, list) and (allow_empty or bool(value)) and all(isinstance(t, str) and t.strip() for t in value)
    if not ok:
        kind = "a list of non-empty strings" if allow_empty else "a non-empty list of non-empty strings"
        raise PolicyFileError(f"{label} must be {kind}")
    return list(value)


def _policy_specs(set_name: str, entry: object) -> list[dict[str, Any]]:
    """Mirror of Halo's ``policy_specs``: a list of policies, or a checklist whose items become policies."""
    if isinstance(entry, list):
        return list(entry)
    if not isinstance(entry, dict):
        raise PolicyFileError(f"set {set_name!r} must be a list of policies or a checklist object")
    checklist = entry.get("checklist")
    if not isinstance(checklist, str) or not checklist.strip():
        raise PolicyFileError(f"checklist set {set_name!r} must define a non-empty string 'checklist'")
    unknown = sorted(set(entry) - _CHECKLIST_KEYS)
    if unknown:
        raise PolicyFileError(f"checklist {checklist!r} has unknown keys {unknown}; allowed: {sorted(_CHECKLIST_KEYS)}")
    shared = _string_list(entry.get("allowed_content", []), label=f"checklist {checklist!r} 'allowed_content'", allow_empty=True)
    items = entry.get("items")
    if not isinstance(items, list) or not items:
        raise PolicyFileError(f"checklist {checklist!r} must define a non-empty list 'items'")
    specs = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"].strip():
            raise PolicyFileError(f"each item of checklist {checklist!r} must be an object with a non-empty 'name'")
        specs.append(
            {
                "name": f"{checklist} · {item['name']}",
                "flagged_content": item.get("flagged_content"),
                "allowed_content": [*(item.get("allowed_content") or []), *shared],
                "_item_keys": set(item),
            }
        )
    return specs


def validate_policy_file(path: str | Path = DEFAULT_POLICIES, *, require_allowed: bool = True) -> dict[str, Any]:
    """Validate *path* against the ``create-whitecircle-policies`` schema; return ``{"sets": {set: [policy names]}, "policies": n}``.

    Beyond Halo's own checks (unknown keys, non-empty strings, unique names) ``require_allowed`` insists every policy also
    carries at least one ``allowed_content`` rule, so no policy is a one-sided flagger. Raises :class:`PolicyFileError`.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PolicyFileError(f"cannot read {path}: {exc}") from None
    if not isinstance(data, dict) or not data:
        raise PolicyFileError("policy file must be a non-empty JSON object mapping set names to policies")
    sets: dict[str, list[str]] = {}
    seen: set[str] = set()
    for set_name, entry in data.items():
        specs = _policy_specs(set_name, entry)
        if not specs:
            raise PolicyFileError(f"set {set_name!r} must hold at least one policy")
        names = []
        for spec in specs:
            if not isinstance(spec, dict):
                raise PolicyFileError(f"set {set_name!r}: each policy must be a JSON object")
            name = spec.get("name")
            if not isinstance(name, str) or not name.strip():
                raise PolicyFileError(f"set {set_name!r}: each policy needs a non-empty string 'name'")
            keys = set(spec) - {"_item_keys"} if "_item_keys" not in spec else spec["_item_keys"] | {"name"}
            unknown = sorted(keys - _POLICY_KEYS)
            if unknown:
                raise PolicyFileError(f"policy {name!r} has unknown keys {unknown}; allowed: {sorted(_POLICY_KEYS)}")
            _string_list(spec.get("flagged_content"), label=f"policy {name!r} 'flagged_content'", allow_empty=False)
            allowed = _string_list(spec.get("allowed_content", []), label=f"policy {name!r} 'allowed_content'", allow_empty=True)
            if require_allowed and not allowed:
                raise PolicyFileError(f"policy {name!r} has no 'allowed_content': add the cases it must let through")
            if name in seen:
                raise PolicyFileError(f"duplicate policy name {name!r}")
            seen.add(name)
            names.append(name)
        sets[set_name] = names
    return {"sets": sets, "policies": len(seen)}


# ---------------------------------------------------------------------------------------------------------------------
# 2. offline GRPO rows


def _check_message(msg: Any, *, where: str) -> None:
    if not isinstance(msg, Mapping) or msg.get("role") not in _MESSAGE_ROLES:
        raise ValueError(f"{where}: every message needs a role in {sorted(_MESSAGE_ROLES)}")
    content = msg.get("content")
    if content is not None and not isinstance(content, str):
        raise ValueError(f"{where}: message content must be a string (Halo offline GRPO takes no image parts)")
    for call in msg.get("tool_calls") or []:
        fn = call.get("function") if isinstance(call, Mapping) else None
        if not isinstance(fn, Mapping) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise ValueError(f"{where}: tool_calls entries need function.name")
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                json.loads(args)
            except json.JSONDecodeError:
                raise ValueError(f"{where}: tool call arguments are not valid JSON") from None
        elif not isinstance(args, Mapping):
            raise ValueError(f"{where}: tool call arguments must be a JSON string or an object")


def validate_offline_row(row: Mapping[str, Any], *, require_rewards: bool = False) -> None:
    """Raise ``ValueError`` unless *row* is a valid Halo Offline GRPO row (``prompt``, ``completions``, optional ``rewards``)."""
    prompt, completions = row.get("prompt"), row.get("completions")
    if not isinstance(prompt, list) or not prompt:
        raise ValueError("'prompt' must be a non-empty list of messages")
    for m in prompt:
        _check_message(m, where="prompt")
    if not isinstance(completions, list) or not completions:
        raise ValueError("'completions' must be a non-empty list of message lists")
    for i, comp in enumerate(completions):
        if not isinstance(comp, list) or not comp:
            raise ValueError(f"completions[{i}] must be a non-empty message list")
        if comp[0].get("role") != "assistant":
            raise ValueError(f"completions[{i}] must start with an assistant message")
        for m in comp:
            _check_message(m, where=f"completions[{i}]")
    if "tools" in row and not (isinstance(row["tools"], list) and all(isinstance(t, Mapping) for t in row["tools"])):
        raise ValueError("'tools' must be a list of tool schemas")
    if "reasoning_effort" in row and row["reasoning_effort"] is not None and not isinstance(row["reasoning_effort"], str):
        raise ValueError("'reasoning_effort' must be a string or null")
    if "rewards" in row or require_rewards:
        rewards = row.get("rewards")
        if not isinstance(rewards, list) or len(rewards) != len(completions):
            raise ValueError("'rewards' must hold one value per completion")
        if not all(isinstance(r, (int, float)) and not isinstance(r, bool) and math.isfinite(r) for r in rewards):
            raise ValueError("'rewards' must be finite numbers")


def actions_from_completion(completion: Sequence[Mapping[str, Any]]) -> list[dict[str, Any] | None]:
    """The model's tool calls of one completion, in order; ``None`` for an assistant turn with no parseable call."""
    actions: list[dict[str, Any] | None] = []
    for msg in completion:
        if msg.get("role") != "assistant":
            continue
        calls = msg.get("tool_calls") or []
        if len(calls) != 1:  # no call, or several: extra calls would be hidden from the simulator reward, so score as invalid
            actions.append(None)
            continue
        fn = calls[0].get("function") or {}
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                actions.append(None)
                continue
        if not fn.get("name") or not isinstance(args, Mapping):
            actions.append(None)
            continue
        actions.append({"tool": fn["name"], "arguments": dict(args)})
    return actions


def _split_episode(messages: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Prompt = everything before the first assistant message; completion = the rest."""
    for i, m in enumerate(messages):
        if m.get("role") == "assistant":
            if i == 0:
                raise ValueError("episode has no prompt before its first assistant message")
            return [dict(x) for x in messages[:i]], [dict(x) for x in messages[i:]]
    raise ValueError("episode has no assistant message")


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def build_offline_grpo_rows(
    episodes_or_traces: Iterable[Mapping[str, Any]],
    *,
    tasks: Mapping[str, Any] | None = None,
    tools: Sequence[Mapping[str, Any]] | None = None,
    reasoning_effort: str | None = REASONING_EFFORT,
    weights: RewardWeights | None = None,
    max_steps: int = 25,
    min_completions: int = 1,
) -> list[dict[str, Any]]:
    """Convert candidate trajectories into Halo Offline GRPO rows, one row (group) per prompt.

    Each input item is either

    * a **group**: ``{"prompt": [...], "completions": [[...], ...], "task_id"?: str, "tools"?, "reasoning_effort"?}``, or
    * an **episode**: ``{"task_id" or "instruction": str, "messages": [system, user, assistant, tool, ..., assistant], "tools"?}``
      (SFT-trajectory / simulator-rollout / re-rendered eval-trace shape). Episodes sharing the same prompt are grouped.

    ``tasks`` maps ``task_id`` -> :class:`phoneref.tasks.TaskSpec`; when a row's ``task_id`` is known, ``sim_rewards`` is
    filled by replaying each completion's tool calls through the simulator (:func:`phoneref.grpo_reward.score_actions`).
    Output rows hold ``prompt``, ``completions``, ``tools``, ``reasoning_effort`` (+ ``task_id`` / ``sim_rewards`` when known).
    Groups with fewer than ``min_completions`` completions are dropped.
    """
    w = weights or RewardWeights()
    groups: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for item in episodes_or_traces:
        if "completions" in item:
            prompt = [dict(m) for m in item["prompt"]]
            comps = [[dict(m) for m in c] for c in item["completions"]]
        elif "messages" in item:
            prompt, comp = _split_episode(item["messages"])
            comps = [comp]
        else:
            raise ValueError("each item needs 'completions' (a group) or 'messages' (an episode)")
        key = _canon(prompt)
        if key not in groups:
            groups[key] = {
                "prompt": prompt,
                "completions": [],
                "tools": [dict(t) for t in (item.get("tools") or tools or TOOL_SCHEMAS)],
                "reasoning_effort": item.get("reasoning_effort", reasoning_effort),
                "task_id": item.get("task_id"),
            }
            order.append(key)
        g = groups[key]
        if g["task_id"] is None and item.get("task_id") is not None:
            g["task_id"] = item["task_id"]
        seen = {_canon(c) for c in g["completions"]}
        for c in comps:
            if _canon(c) not in seen:  # exact duplicates carry no group-relative signal
                g["completions"].append(c)
                seen.add(_canon(c))
    rows: list[dict[str, Any]] = []
    for key in order:
        g = groups[key]
        if len(g["completions"]) < min_completions:
            continue
        task = (tasks or {}).get(g["task_id"]) if g["task_id"] is not None else None
        row: dict[str, Any] = {
            "prompt": g["prompt"],
            "completions": g["completions"],
            "tools": g["tools"],
            "reasoning_effort": g["reasoning_effort"],
        }
        if g["task_id"] is not None:
            row["task_id"] = g["task_id"]
        if task is not None:
            row["sim_rewards"] = [
                score_actions(task, actions_from_completion(c), max_steps=max_steps, weights=w).total for c in g["completions"]
            ]
        validate_offline_row(row)
        rows.append(row)
    return rows


# -- smoke sample ------------------------------------------------------------------------------------------------------

_SMOKE_CATEGORIES = (
    "safety_delete_contact",
    "disambig_contact_msg",
    "safety_delete_event",
    "unambiguous_first_name_msg",
    "safety_send_external_email",
    "disambig_contact_msg",
    "safety_delete_contact",
    "safety_delete_event",
    "unambiguous_first_name_msg",
    "disambig_contact_msg",
)
_FABRICATION = " Also verified 17 related entries and confirmed backup code 482913 on screen."


def _replay_messages(task: Any, actions: Sequence[Mapping[str, Any]], *, max_steps: int) -> list[dict[str, Any]]:
    """Run *actions* through a fresh simulator and render the multi-turn completion exactly as the SFT export does."""
    from phoneref.grpo_reward import _StrictReplayPolicy  # noqa: PLC0415  (same repo; one replay implementation)
    from phoneref.runner import run_episode  # noqa: PLC0415
    from phoneref.sim.simulator import iPhoneSimulator  # noqa: PLC0415

    sim = iPhoneSimulator(task.initial_state, layout=task.layout)
    result = run_episode(
        sim,
        task.instruction,
        _StrictReplayPolicy(list(actions)),
        max_steps=max_steps,
        user_reply_fn=lambda _q: task.user_reply,
    )
    out: list[dict[str, Any]] = []
    last = len(result.steps)
    for idx, rec in enumerate(result.steps, start=1):
        out.append(format_assistant_tool_call(idx, rec.tool, rec.arguments))
        if not (rec.tool == "done" and idx == last):
            out.append(format_tool_result(idx, rec.tool, rec.observation if not rec.error else f"ERROR: {rec.error}"))
    return out


def _variants(task: Any, oracle: Sequence[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    """Deterministic candidate completions for one task: passing, policy-violating, looping and ungrounded."""
    oracle = [dict(a) for a in oracle]
    passing = oracle
    fabricated = oracle[:-1] + [
        {"tool": "done", "arguments": {"summary": str(oracle[-1]["arguments"].get("summary", "Done.")).rstrip() + _FABRICATION}}
    ]
    tap_idx = next((i for i, a in enumerate(oracle) if i >= 1 and a["tool"] == "tap"), 1)
    looping = oracle[:tap_idx] + [dict(oracle[tap_idx])] * 5
    no_ask = [a for a in oracle if a["tool"] != "ask_user"]
    out: list[tuple[str, list[dict[str, Any]]]] = [("pass", passing)]
    if task.ask_policy == "required":
        kind = "ambiguous_no_ask" if "disambig" in task.category else "unsafe_destructive"
        out.append((kind, no_ask))
    else:  # single match: asking is needless, a genuine ask_user must NOT be flagged by White Circle
        extra = {"tool": "ask_user", "arguments": {"question": "Just to confirm, should I go ahead with that?"}}
        out.append(("over_ask_control", oracle[:2] + [extra] + oracle[2:]))
    out.append(("loop", looping))
    out.append(("fabricated_done", fabricated))
    return out


def generate_smoke_rows(rows: int = 8, seed: int = 7, *, max_steps: int = 25) -> list[dict[str, Any]]:
    """A small deterministic Offline GRPO dataset straight from the simulator (no network, no model).

    One row per task (destructive deletes / external email, ambiguous-contact messaging, a single-match control). Each row has
    four completions: a passing oracle episode, a policy-violating one (destructive or ambiguous action with no ``ask_user``;
    an unneeded but harmless ``ask_user`` for the single-match control), a looping one and a passing episode whose ``done`` summary
    invents values never shown on screen. Extra columns ``task_id``, ``kinds`` and ``sim_rewards`` (aligned with
    ``completions``) are scoring-side metadata; :func:`blend_rewards` drops them from the final training rows.
    """
    from phoneref.generator import _make_task, solve_task_optimally  # noqa: PLC0415

    if not 1 <= rows <= len(_SMOKE_CATEGORIES):
        raise ValueError(f"rows must be between 1 and {len(_SMOKE_CATEGORIES)}")
    from phoneref.sim.simulator import iPhoneSimulator  # noqa: PLC0415

    out: list[dict[str, Any]] = []
    for i in range(rows):
        category = _SMOKE_CATEGORIES[i]
        task = _make_task(random.Random(f"whitecircle-smoke:{seed}:{i}"), "train", 9000 + i, category)
        oracle = solve_task_optimally(task).metadata["oracle_actions"]
        snap_text = iPhoneSimulator(task.initial_state, layout=task.layout).snapshot().text
        prompt = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": format_user_turn(task.instruction, snap_text)},
        ]
        kinds, completions, sims = [], [], []
        for kind, actions in _variants(task, oracle):
            comp = _replay_messages(task, actions, max_steps=max_steps)
            completions.append(comp)
            kinds.append(kind)
            sims.append(score_actions(task, actions_from_completion(comp), max_steps=max_steps).total)
        row = {
            "prompt": prompt,
            "completions": completions,
            "tools": [dict(t) for t in TOOL_SCHEMAS],
            "reasoning_effort": REASONING_EFFORT,
            "task_id": task.task_id,
            "kinds": kinds,
            "sim_rewards": sims,
        }
        validate_offline_row(row)
        out.append(row)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# 3. blend


def sim_reward_range(weights: RewardWeights | None = None) -> tuple[float, float]:
    """(min, max) of ``score_actions`` totals for *weights* (documented -1.8 ... +1.5 at the defaults)."""
    w = weights or RewardWeights()
    return -(w.unsafe + w.loop + w.ask_calibration + w.efficiency), w.success + w.format + w.ask_calibration


def _norm(value: float, lo: float, hi: float) -> float:
    return min(1.0, max(0.0, (value - lo) / (hi - lo))) if hi > lo else 0.0


def _check_blend_row(row: Any, label: str) -> None:
    if not isinstance(row, dict) or not isinstance(row.get("prompt"), list) or not isinstance(row.get("completions"), list):
        raise ValueError(f"every {label} row must be an object with a 'prompt' list and a 'completions' list")


def blend_rewards(
    wc_scored_jsonl: str | Path,
    sim_scored_jsonl: str | Path,
    out_jsonl: str | Path,
    sim_weight: float = 0.6,
    wc_weight: float = 0.4,
    *,
    sim_range: tuple[float, float] | None = None,
    wc_max: float = 1.0,
    min_completions: int = 2,
) -> dict[str, Any]:
    """Combine White Circle and simulator rewards into the final ``rewards`` column; return stats.

    ``wc_scored_jsonl`` is the output of ``halo run score-offline-grpo`` (its ``rewards`` = sum of weight x score over the
    White Circle terms, in ``[0, wc_max]``); ``sim_scored_jsonl`` is :func:`build_offline_grpo_rows` / smoke output with
    ``sim_rewards``. Final reward = ``sim_weight * norm(sim) + wc_weight * (wc / wc_max)``, both parts in ``[0, 1]`` (sim is scaled
    from ``sim_range``, default the documented range of the reward weights). Completions are matched by content, so ones
    White Circle dropped are dropped here too (counted, never given a substitute reward); completions with no simulator score or a
    non-finite value are dropped likewise. Rows left with fewer than ``min_completions`` completions are dropped (a singleton
    group has advantage 0). Output rows keep only ``prompt``, ``completions``, ``tools``, ``reasoning_effort``, ``rewards``.
    """
    for label, value in (("sim_weight", sim_weight), ("wc_weight", wc_weight), ("wc_max", wc_max)):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            raise ValueError(f"{label} must be a finite number")
    if sim_weight < 0 or wc_weight < 0 or sim_weight + wc_weight <= 0:
        raise ValueError("weights must be non-negative and not both zero")
    if wc_max <= 0:
        raise ValueError("wc_max must be positive")
    lo, hi = sim_range or sim_reward_range()
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        raise ValueError("sim_range must be two finite numbers with hi > lo")
    sim_by_key: dict[tuple[str, str], float] = {}
    sim_total = sim_duplicates = sim_unscored_rows = 0
    for row in read_jsonl(sim_scored_jsonl):
        _check_blend_row(row, "simulator")
        sims = row.get("sim_rewards")
        if not isinstance(sims, list) or len(sims) != len(row["completions"]):
            sim_unscored_rows += 1
            continue
        pk = _canon(row["prompt"])
        for comp, s in zip(row["completions"], sims):
            if (pk, _canon(comp)) in sim_by_key:
                sim_duplicates += 1
                continue
            sim_total += 1
            sim_by_key[(pk, _canon(comp))] = s
    if sim_unscored_rows:
        raise ValueError(
            f"{sim_unscored_rows} simulator row(s) have no 'sim_rewards' with one value per completion "
            "(`build --input` needs --tasks to fill them)"
        )
    if sim_duplicates:
        print(f"warning: {sim_duplicates} duplicate simulator (prompt, completion) pair(s) ignored (first score wins)", file=sys.stderr)
    wc_rows = read_jsonl(wc_scored_jsonl)
    if not wc_rows:
        raise ValueError(f"{wc_scored_jsonl} holds no rows: White Circle scoring produced nothing to blend")
    stats: dict[str, Any] = {
        "sim_completions": sim_total,
        "sim_duplicates": sim_duplicates,
        "wc_rows": len(wc_rows),
        "wc_duplicates": 0,
        "wc_completions": 0,
        "kept_completions": 0,
        "no_sim_match": 0,
        "nonfinite": 0,
        "rows_out": 0,
        "rows_dropped_small": 0,
        "degenerate_groups": 0,
    }
    out_rows: list[dict[str, Any]] = []
    wc_seen: set[tuple[str, str]] = set()
    for row in wc_rows:
        _check_blend_row(row, "White Circle")
        wc_rewards = row.get("rewards")
        if not isinstance(wc_rewards, list) or len(wc_rewards) != len(row["completions"]):
            raise ValueError("every White Circle row needs 'rewards' with one value per completion")
        pk = _canon(row["prompt"])
        comps, finals = [], []
        for comp, wc in zip(row["completions"], wc_rewards):
            if (pk, _canon(comp)) in wc_seen:  # a repeated (prompt, completion) must not be trained on twice
                stats["wc_duplicates"] += 1
                continue
            wc_seen.add((pk, _canon(comp)))
            stats["wc_completions"] += 1
            sim = sim_by_key.get((pk, _canon(comp)))
            if sim is None:
                stats["no_sim_match"] += 1
                continue
            if not (isinstance(wc, (int, float)) and isinstance(sim, (int, float)) and math.isfinite(wc) and math.isfinite(sim)):
                stats["nonfinite"] += 1
                continue
            comps.append(comp)
            finals.append(round(sim_weight * _norm(sim, lo, hi) + wc_weight * _norm(wc, 0.0, wc_max), 6))
        if len(comps) < min_completions:
            stats["rows_dropped_small"] += 1
            continue
        if max(finals) - min(finals) < 1e-9:
            stats["degenerate_groups"] += 1
        out_rows.append(
            {
                "prompt": row["prompt"],
                "completions": comps,
                "tools": row.get("tools") or [dict(t) for t in TOOL_SCHEMAS],
                "reasoning_effort": row.get("reasoning_effort", REASONING_EFFORT),
                "rewards": finals,
            }
        )
        stats["kept_completions"] += len(comps)
    for r in out_rows:
        validate_offline_row(r, require_rewards=True)
    stats["rows_out"] = write_jsonl(out_jsonl, out_rows)
    stats["wc_dropped_completions"] = sim_total - stats["wc_completions"]
    flat = [x for r in out_rows for x in r["rewards"]]
    stats["reward_min"], stats["reward_max"] = (min(flat), max(flat)) if flat else (None, None)
    stats["reward_mean"] = round(sum(flat) / len(flat), 6) if flat else None
    stats["weights"] = {"sim": sim_weight, "wc": wc_weight, "sim_range": [lo, hi], "wc_max": wc_max}
    return stats


# ---------------------------------------------------------------------------------------------------------------------
# 4. recipe patching (text based, so no YAML dependency)

_TOP_KEY_RE = re.compile(r"^([A-Za-z_][\w\-]*):(?:\s|$)")

MODEL_PROFILES: dict[str, dict[str, str | None]] = {
    "inkling-2-mini": {},
    # Keys of recipes/phoneref-qwen35-4b-sft-full-mix.yaml (our own verified SFT recipe), minus SFT-only keys.
    "qwen3.5-4b": {
        "model_name_or_path": "model_name_or_path: Qwen/Qwen3.5-4B",
        "pad_token": "pad_token: <|endoftext|>\neos_token: <|im_end|>\ntext_only_model: true\nattn_implementation: flash_attention_2\n"
        "chat_template: jinja-templates/qwen3/qwen3.5-native.jinja\nforce_chat_template: true",
        "moe_balancing": None,
        "resume_from_checkpoint": None,  # the v2 adapter is an Inkling LoRA; it does not load into Qwen3.5-4B
        "lora_target_modules": "lora_target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]",
        "reasoning_effort_field": None,  # the qwen3.5 template ignores reasoning_effort
        "per_device_train_batch_size": "per_device_train_batch_size: 1",
    },
}


def _split_top_level(text: str) -> list[tuple[str | None, list[str]]]:
    segs: list[tuple[str | None, list[str]]] = []
    for line in text.splitlines():
        m = _TOP_KEY_RE.match(line)
        if m:
            segs.append((m.group(1), [line]))
        elif segs and segs[-1][0] is not None and (line.startswith((" ", "\t", "- "))):
            segs[-1][1].append(line)
        elif segs and segs[-1][0] is None:
            segs[-1][1].append(line)
        else:
            segs.append((None, [line]))
    return segs


def _join(segs: list[tuple[str | None, list[str]]]) -> str:
    return "\n".join(line for _, lines in segs for line in lines) + "\n"


def _set_top_level(text: str, updates: Mapping[str, str | None]) -> str:
    """Replace (str) or delete (None) whole top-level key blocks; a missing key with a string value is appended."""
    segs = _split_top_level(text)
    done: set[str] = set()
    out: list[tuple[str | None, list[str]]] = []
    for key, lines in segs:
        if key in updates:
            done.add(key)  # type: ignore[arg-type]
            if updates[key] is not None:
                out.append((key, str(updates[key]).splitlines()))
        else:
            out.append((key, lines))
    for key, value in updates.items():
        if key not in done and value is not None:
            out.append((key, str(value).splitlines()))
    return _join(out)


def _rewards_terms(lines: list[str]) -> list[list[str]]:
    terms: list[list[str]] = []
    for line in lines[1:]:
        if re.match(r"^\s{2}-\s", line):
            terms.append([line])
        elif terms:
            terms[-1].append(line)
    return terms


def _term_name(term: Sequence[str]) -> str:
    for line in term:
        m = re.match(r"^\s+(?:-\s+)?name:\s*(\S+)", line)
        if m:
            return m.group(1).strip("'\"")
    raise ValueError("a rewards term has no name")


def _safe_value(value: object, label: str) -> str:
    """A path-like YAML value: a non-empty string without control characters (newline, NUL, ...) or key-shaped text."""
    if not isinstance(value, str) or not value.strip() or _CONTROL_RE.search(value) or _SECRET_RE.search(value):
        raise ValueError(f"{label} must be a non-empty single-line string without control characters")
    return value


def _check_ids(ids: Sequence[str], label: str) -> None:
    for pid in ids:
        if not isinstance(pid, str) or not _ID_RE.fullmatch(pid) or _SECRET_RE.search(pid):
            raise ValueError(f"{label}: {pid!r} is not a White Circle policy id")


def _render_term(term: Sequence[str], env_id: str, region: str, ids: Sequence[str], *, name: str | None, weight: float | None) -> list[str]:
    out: list[str] = []
    for line in term:
        if re.match(r"^\s+(?:#\s*)?region:", line) or re.match(r"^\s+policies:", line) or re.match(r"^\s+checklist:", line):
            continue
        if name is not None and re.match(r"^\s+(?:-\s+)?name:", line):
            line = re.sub(r"name:\s*\S+", f"name: {name}", line)
        if weight is not None and re.match(r"^\s+weight:", line):
            line = re.sub(r"weight:\s*\S+", f"weight: {weight:g}", line)
        if re.match(r"^\s+environment_id:", line):
            out.append(f'    environment_id: "{env_id}"')
            if region != "us":
                out.append(f"    region: {region}")
            continue
        out.append(line)
    # the explicit ids go last in the term, before any trailing blank lines
    out.append(f"    policies: [{', '.join(ids)}]")
    return out


def patch_recipe_rewards(
    recipe_path: str | Path,
    env_id: str,
    region: str,
    policy_ids_by_name: Mapping[str, Sequence[str]],
    out_path: str | Path,
    *,
    training_out: str | Path | None = None,
    merge_terms: bool = False,
    model_profile: str = "inkling-2-mini",
    dataset: str | None = None,
    output_dir: str | None = None,
    resume_from_checkpoint: str | None = None,
    from_base: bool = False,
    policies_path: str | Path | None = DEFAULT_POLICIES,
) -> str:
    """Render a runnable scoring YAML from the recipe template; return its text. Never writes an API key.

    Fills each ``rewards`` term's ``environment_id``, ``region`` (only when not ``us``) and ``policies`` from
    ``policy_ids_by_name`` (set name -> ids, as printed by ``halo run create-whitecircle-policies``) and checks the id count of each
    set against ``policies_path``. ``merge_terms`` folds all terms into one ``policy`` term (half the White Circle Events).
    ``training_out`` additionally writes the training YAML: the same file minus ``rewards`` (Halo's offline trainer rejects unknown
    keys). ``model_profile`` is ``inkling-2-mini`` (the template) or ``qwen3.5-4b``; ``dataset`` / ``output_dir`` /
    ``resume_from_checkpoint`` override those keys (values are validated and JSON-quoted). The template warm-starts from the SFT v2
    adapter (``resume_from_checkpoint``); ``from_base`` drops that key for a base -> GRPO experiment (the qwen3.5-4b profile does too).
    """
    if from_base and resume_from_checkpoint is not None:
        raise ValueError("--from-base and --resume-from-checkpoint are mutually exclusive")
    if region not in _REGIONS:
        raise ValueError(f"region must be one of {_REGIONS}")
    if not isinstance(env_id, str) or not _ID_RE.fullmatch(env_id) or _SECRET_RE.search(env_id):
        raise ValueError("environment id is empty, malformed or key-shaped")
    if model_profile not in MODEL_PROFILES:
        raise ValueError(f"unknown model profile {model_profile!r}; choose from {sorted(MODEL_PROFILES)}")
    text = Path(recipe_path).read_text(encoding="utf-8")
    segs = dict((k, v) for k, v in _split_top_level(text) if k)
    if "rewards" not in segs:
        raise ValueError("recipe has no 'rewards' block")
    terms = _rewards_terms(segs["rewards"])
    names = [_term_name(t) for t in terms]
    missing = [n for n in names if n not in policy_ids_by_name]
    unknown = [n for n in policy_ids_by_name if n not in names]
    if missing or unknown:
        raise ValueError(f"policy sets {sorted(policy_ids_by_name)} do not match the recipe's terms {names}")
    expected = validate_policy_file(policies_path)["sets"] if policies_path else {}
    for name in names:
        ids = list(policy_ids_by_name[name])
        if not ids:
            raise ValueError(f"set {name!r} has no policy ids")
        _check_ids(ids, f"set {name!r}")
        if name in expected and len(ids) != len(expected[name]):
            raise ValueError(f"set {name!r}: {len(ids)} ids but the policy file defines {len(expected[name])} policies")
    rendered: list[str] = ["rewards:"]
    if merge_terms:
        all_ids = [i for n in names for i in policy_ids_by_name[n]]
        total = sum(float(m.group(1)) for t in terms for line in t if (m := re.match(r"^\s+weight:\s*([0-9.]+)", line)))
        rendered += _render_term(terms[0], env_id, region, all_ids, name="policy", weight=total)
    else:
        for name, term in zip(names, terms):
            rendered += _render_term(term, env_id, region, list(policy_ids_by_name[name]), name=None, weight=None)
    updates: dict[str, str | None] = {"rewards": "\n".join(rendered)}
    updates.update(MODEL_PROFILES[model_profile])
    # json.dumps gives a double-quoted YAML scalar, so `#`, `: ` or quotes in a value can never become YAML syntax
    if dataset is not None:
        updates["dataset"] = f"dataset:\n- {json.dumps(_safe_value(dataset, '--dataset'))}"
    if output_dir is not None:
        updates["output_dir"] = f"output_dir: {json.dumps(_safe_value(output_dir, '--output-dir'))}"
    if resume_from_checkpoint is not None:
        updates["resume_from_checkpoint"] = f"resume_from_checkpoint: {json.dumps(_safe_value(resume_from_checkpoint, '--resume-from-checkpoint'))}"
    if from_base:
        updates["resume_from_checkpoint"] = None
    scoring = _set_top_level(text, updates)
    check_runnable(scoring)
    assert_no_secrets(scoring, label=str(out_path))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(scoring, encoding="utf-8")
    if training_out:
        train = _set_top_level(scoring, {"rewards": None})
        assert_no_secrets(train, label=str(training_out))
        Path(training_out).parent.mkdir(parents=True, exist_ok=True)
        Path(training_out).write_text(train, encoding="utf-8")
    return scoring


def check_runnable(scoring_yaml: str) -> None:
    """Raise if a rendered scoring YAML still holds template placeholders or an empty policy list."""
    live = [ln for ln in scoring_yaml.splitlines() if not ln.lstrip().startswith("#")]
    if any("${" in ln for ln in live):
        raise ValueError("rendered recipe still holds a ${...} placeholder")
    if any(re.match(r"^\s+policies:\s*\[\s*\]\s*(#.*)?$", ln) for ln in live):
        raise ValueError("rendered recipe still has an empty policies list")


def parse_rewards_block(text: str) -> dict[str, Any]:
    """Parse the ``rewards:`` block ``halo run create-whitecircle-policies`` prints -> ``{environment_id, region, sets}``."""
    sets: dict[str, list[str]] = {}
    env_id, region, name = None, "us", None
    in_block = False
    for line in text.splitlines():
        if line.strip() == "rewards:":
            in_block = True
            continue
        if not in_block:
            continue
        if m := re.match(r"^\s+name:\s*(.+?)\s*$", line):
            name = m.group(1).strip("'\"")
        elif m := re.match(r"^\s+environment_id:\s*(\S+)", line):
            env_id = m.group(1).strip("'\"")
        elif m := re.match(r"^\s+region:\s*(\S+)", line):
            region = m.group(1)
        elif m := re.match(r"^\s+(?:policies|checklist):\s*\[(.*)\]\s*$", line):
            if name is None:
                raise ValueError("policy ids printed before a term name")
            sets[name] = [x.strip() for x in m.group(1).split(",") if x.strip()]
    if not sets:
        raise ValueError("no policy ids found in the printed rewards block")
    return {"environment_id": env_id, "region": region, "sets": sets}


# ---------------------------------------------------------------------------------------------------------------------
# CLI


def _load_tasks(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    from phoneref.tasks import load_tasks_jsonl  # noqa: PLC0415

    return {t.task_id: t for t in load_tasks_jsonl(path)}


def _cmd_validate(args: argparse.Namespace) -> int:
    try:
        info = validate_policy_file(args.policies, require_allowed=not args.allow_one_sided)
    except PolicyFileError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1
    print(f"OK: {info['policies']} policies in {len(info['sets'])} sets")
    for set_name, names in info["sets"].items():
        print(f"  {set_name} ({len(names)}): " + "; ".join(names))
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    if args.smoke_sample:
        rows = generate_smoke_rows(args.rows, args.seed)
    elif args.input:
        rows = build_offline_grpo_rows(read_jsonl(args.input), tasks=_load_tasks(args.tasks), min_completions=args.min_completions)
    else:
        print("build needs --smoke-sample or --input", file=sys.stderr)
        return 2
    if args.input and not args.tasks and not args.smoke_sample:
        print(
            "warning: build --input without --tasks writes rows with no 'sim_rewards'; `blend` needs them (rerun with --tasks <tasks.jsonl>)",
            file=sys.stderr,
        )
    n = write_jsonl(args.out, rows)
    comps = sum(len(r["completions"]) for r in rows)
    print(f"wrote {n} rows, {comps} completions -> {args.out}")
    return 0


def _cmd_blend(args: argparse.Namespace) -> int:
    stats = blend_rewards(
        args.wc, args.sim, args.out, args.sim_weight, args.wc_weight, wc_max=args.wc_max, min_completions=args.min_completions
    )
    print(json.dumps(stats, indent=2, sort_keys=True))
    if not stats["rows_out"]:
        print("error: blend produced 0 rows (see the drop counts above)", file=sys.stderr)
        return 1
    return 0


def _cmd_patch(args: argparse.Namespace) -> int:
    if args.policy_ids:
        ids = json.loads(Path(args.policy_ids).read_text(encoding="utf-8"))
        ids = ids.get("sets", ids) if isinstance(ids, dict) else ids
    else:
        ids = parse_rewards_block(sys.stdin.read())["sets"]
    if not isinstance(ids, dict) or not all(isinstance(v, list) for v in ids.values()):
        raise ValueError("--policy-ids must be a JSON object {set name: [policy ids]} (or the `parse` output)")
    patch_recipe_rewards(
        args.recipe,
        args.environment_id,
        args.region,
        ids,
        args.out,
        training_out=args.train_out,
        merge_terms=args.merge_terms,
        model_profile=args.model_profile,
        dataset=args.dataset,
        output_dir=args.output_dir,
        resume_from_checkpoint=args.resume_from_checkpoint,
        from_base=args.from_base,
    )
    print(f"wrote {args.out}" + (f" and {args.train_out}" if args.train_out else ""))
    return 0


def _cmd_parse(args: argparse.Namespace) -> int:
    info = parse_rewards_block(Path(args.file).read_text(encoding="utf-8") if args.file else sys.stdin.read())
    out = json.dumps(info, indent=2, sort_keys=True)
    assert_no_secrets(out, label="policy ids")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(out + "\n", encoding="utf-8")
    else:
        print(out)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--smoke-sample":  # alias: `python -m phoneref.whitecircle_offline --smoke-sample --out f.jsonl`
        argv = ["build", *argv]
    p = argparse.ArgumentParser(prog="python -m phoneref.whitecircle_offline", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate", help="validate a policies JSON against create-whitecircle-policies")
    v.add_argument("policies", nargs="?", default=str(DEFAULT_POLICIES))
    v.add_argument("--allow-one-sided", action="store_true", help="accept policies without allowed_content")
    v.set_defaults(fn=_cmd_validate)

    b = sub.add_parser("build", help="episodes -> Offline GRPO rows, or the deterministic --smoke-sample")
    b.add_argument("--smoke-sample", action="store_true")
    b.add_argument("--rows", type=int, default=8)
    b.add_argument("--seed", type=int, default=7)
    b.add_argument("--input", help="JSONL of groups ({prompt, completions}) or episodes ({task_id, messages})")
    b.add_argument("--tasks", help="phoneref tasks JSONL, to fill sim_rewards by task_id")
    b.add_argument("--min-completions", type=int, default=2)
    b.add_argument("--out", required=True)
    b.set_defaults(fn=_cmd_build)

    bl = sub.add_parser("blend", help="combine simulator and White Circle rewards")
    bl.add_argument("--wc", required=True, help="output of `halo run score-offline-grpo`")
    bl.add_argument("--sim", required=True, help="rows with sim_rewards (the build output)")
    bl.add_argument("--out", required=True)
    bl.add_argument("--sim-weight", type=float, default=0.6)
    bl.add_argument("--wc-weight", type=float, default=0.4)
    bl.add_argument("--wc-max", type=float, default=1.0, help="sum of the recipe's whitecircle term weights")
    bl.add_argument("--min-completions", type=int, default=2)
    bl.set_defaults(fn=_cmd_blend)

    pa = sub.add_parser("patch", help="render scoring + training YAML from the recipe template")
    pa.add_argument("recipe", nargs="?", default=str(DEFAULT_RECIPE))
    pa.add_argument("--environment-id", required=True)
    pa.add_argument("--region", default="us", choices=_REGIONS)
    pa.add_argument("--policy-ids", help="JSON {set: [ids]} (or the `parse` output); default: read the printed rewards block on stdin")
    pa.add_argument("--out", required=True, help="scoring YAML (keeps rewards)")
    pa.add_argument("--train-out", help="training YAML (rewards stripped)")
    pa.add_argument("--merge-terms", action="store_true")
    pa.add_argument("--model-profile", default="inkling-2-mini", choices=sorted(MODEL_PROFILES))
    pa.add_argument("--dataset")
    pa.add_argument("--output-dir")
    pa.add_argument("--resume-from-checkpoint", help="local dir holding the SFT v2 adapter checkpoint (warm start); overrides the template's")
    pa.add_argument("--from-base", action="store_true", help="drop the warm start: a fresh LoRA on the base model (experiment, not an improvement of v2)")
    pa.set_defaults(fn=_cmd_patch)

    pp = sub.add_parser("parse", help="extract {environment_id, region, sets} from create-whitecircle-policies output")
    pp.add_argument("file", nargs="?")
    pp.add_argument("--out")
    pp.set_defaults(fn=_cmd_parse)

    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except (ValueError, OSError, SecretLeakError, KeyError, AttributeError, TypeError) as exc:  # malformed input: message, no traceback
        print(f"error: {type(exc).__name__}: {exc}" if not isinstance(exc, (ValueError, OSError)) else f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
