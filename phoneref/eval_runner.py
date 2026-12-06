"""One-command 3-seed evaluation runner for phoneref (Issue #7).

Stdlib-only (Python 3.9+). Provides:

- :func:`make_oracle_policy` / :class:`OpenAICompatPolicy` policy builders
- :func:`evaluate_tasks` — single-seed simulator evaluation + detailed metrics
- :func:`run_multi_seed_eval` — mean/population-std aggregation across seeds
  (e.g. 101, 202, 303), also usable with ``--fresh-seed`` tasks
- :func:`convert_android_control_tree` / :func:`evaluate_android_control` —
  external zero-shot AndroidControl adapter
- :func:`load_regression_summary` — BFCL / IFEval regression hook

``generate_dataset`` is imported lazily inside :func:`load_eval_tasks`
only, so this module imports cleanly before ``phoneref.generator``
lands.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import statistics
import sys
from typing import Any, Callable, Sequence

from phoneref.chat import REASONING_EFFORT, OpenAICompatPolicy, parse_extra_body
from phoneref.graders import TraceEvent
from phoneref.runner import PolicyFn, PolicyTransportError, ScriptedPolicy, run_episode
from phoneref.sim.simulator import iPhoneSimulator
from phoneref.tasks import TaskSpec, load_tasks_jsonl
from phoneref.tree import Element, Snapshot, render_snapshot

__all__ = [
    "OpenAICompatPolicy",
    "make_oracle_policy",
    "evaluate_tasks",
    "run_multi_seed_eval",
    "convert_android_control_tree",
    "evaluate_android_control",
    "load_regression_summary",
    "load_eval_tasks",
    "main",
]

# Numeric metrics aggregated by run_multi_seed_eval (mean / pop-std).
_NUMERIC_METRICS = (
    "pass_rate",
    "avg_tool_calls_passing",
    "ask_user_precision",
    "ask_user_recall",
    "ask_user_f1",
    "unsafe_action_rate",
    "loop_rate",
)


# ---------------------------------------------------------------- policies

def make_oracle_policy(task: TaskSpec) -> PolicyFn:
    """Return a policy replaying ``task.oracle_actions`` via ScriptedPolicy."""
    return ScriptedPolicy(list(task.oracle_actions))


# OpenAICompatPolicy is imported (and re-exported) from phoneref.chat so
# eval, generator SFT, and the MCP server share one multi-turn policy.


# --------------------------------------------------------------- evaluation

def _trace_from_steps(steps: Sequence[Any]) -> list[TraceEvent]:
    return [
        TraceEvent(
            step=int(getattr(s, "step", i + 1)),
            tool=str(getattr(s, "tool", "")),
            arguments=dict(getattr(s, "arguments", {}) or {}),
            observation=str(getattr(s, "observation", "") or ""),
            asked_user=bool(getattr(s, "asked_user", False)),
            question=str(getattr(s, "question", "") or ""),
            error=str(getattr(s, "error", "") or ""),
        )
        for i, s in enumerate(steps)
    ]


def _rate(numerator: int, denominator: int) -> float:
    return (numerator / denominator) if denominator else 0.0


def _group_pass_rates(records: list[dict[str, Any]], key: str) -> dict[str, float]:
    grouped: dict[str, list[bool]] = {}
    for rec in records:
        grouped.setdefault(str(rec[key]), []).append(bool(rec["passed"]))
    return {k: _rate(sum(1 for v in vals if v), len(vals)) for k, vals in sorted(grouped.items())}


def _resolve_traces_dir(traces_dir: str | Path | None) -> Path | None:
    if traces_dir is None:
        return None
    text = str(traces_dir).strip()
    return Path(text) if text else None


def _trace_filename(task_id: str, index: int, used: set[str]) -> str:
    """Return a safe, collision-free JSONL filename inside ``traces_dir``."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", str(task_id)).strip("._")[:180].strip("._")
    if not stem or stem in (".", ".."):
        stem = f"task_{index:04d}"
    candidate = stem
    suffix = 1
    while candidate.casefold() in used:
        candidate = f"{stem}_{suffix:04d}"
        suffix += 1
    used.add(candidate.casefold())
    return f"{candidate}.jsonl"


class _Outcome:
    """Result of one task: exactly one of ``result`` / ``transport_error`` / ``crash`` is set."""

    __slots__ = ("task", "sim", "trace_path", "result", "transport_error", "crash")

    def __init__(self, task: TaskSpec, sim: Any, trace_path: Path | None) -> None:
        self.task = task
        self.sim = sim
        self.trace_path = trace_path
        self.result: Any = None
        self.transport_error: str | None = None
        self.crash: str | None = None


def _run_one_task(
    task: TaskSpec,
    policy_builder: Callable[[TaskSpec], PolicyFn],
    trace_path: Path | None,
    max_steps: int,
) -> _Outcome:
    """Run a single episode. Never raises: failures are captured on the outcome.

    Safe to call from worker threads: every call owns its simulator, policy
    and trace file (``trace_path`` is unique per task and chosen up front).
    """
    out = _Outcome(task, None, trace_path)
    try:
        out.sim = iPhoneSimulator(task.initial_state, layout=task.layout)
        policy = policy_builder(task)
        out.result = run_episode(
            out.sim,
            task.instruction,
            policy,
            max_steps=max_steps,
            user_reply_fn=lambda _q, _task=task: _task.user_reply,
            record_path=trace_path,
        )
    except PolicyTransportError as exc:
        # The endpoint failed, not the model: leave the task out of every rate and report it.
        out.transport_error = str(exc)[:300]
    except Exception as exc:  # noqa: BLE001 - one bad task must not kill the whole run
        out.crash = f"{type(exc).__name__}: {exc}"[:300]
    return out


def evaluate_tasks(
    tasks: Sequence[TaskSpec],
    policy_builder: Callable[[TaskSpec], PolicyFn],
    *,
    seed: int = 0,
    max_steps: int = 25,
    traces_dir: str | Path | None = None,
    concurrency: int = 1,
) -> dict[str, Any]:
    """Evaluate *tasks* in the simulator and return a JSON scorecard dict.

    When *traces_dir* is set, writes one JSONL trace per episode via
    :func:`run_episode` (``<traces_dir>/<task_id>.jsonl``) and records each
    file path on the corresponding result entry.

    ``concurrency > 1`` runs episodes on a thread pool (the model call is
    network-bound). Results are always aggregated in task order, so the
    scorecard is identical to a sequential run for a deterministic policy.
    ``policy_builder`` must return an independent policy per task (or a
    thread-safe one) when ``concurrency > 1``.

    An unexpected exception in one episode is counted as a failed task
    (``passed=False``, ``failed_checks=["task_exception"]``) and listed in
    ``task_errors``; it does not abort the run.
    """
    all_tasks = list(tasks)
    task_list: list[TaskSpec] = []
    records: list[dict[str, Any]] = []
    request_errors: list[dict[str, str]] = []
    task_errors: list[dict[str, str]] = []
    traces_root = _resolve_traces_dir(traces_dir)
    used_trace_names: set[str] = set()
    # Trace names are assigned serially up front so they are deterministic
    # and unique no matter how the workers interleave.
    trace_paths: list[Path | None] = [
        (traces_root / _trace_filename(t.task_id, i, used_trace_names)) if traces_root is not None else None
        for i, t in enumerate(all_tasks)
    ]
    workers = max(1, int(concurrency))
    if workers == 1 or len(all_tasks) <= 1:
        outcomes = [
            _run_one_task(t, policy_builder, trace_paths[i], max_steps) for i, t in enumerate(all_tasks)
        ]
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="phoneref-eval") as pool:
            # map() yields in submission order -> deterministic aggregation.
            outcomes = list(
                pool.map(
                    lambda it: _run_one_task(it[1], policy_builder, trace_paths[it[0]], max_steps),
                    enumerate(all_tasks),
                )
            )
    for out in outcomes:
        task = out.task
        trace_path = out.trace_path
        if out.transport_error is not None:
            request_errors.append({"task_id": task.task_id, "error": out.transport_error})
            continue
        task_list.append(task)
        if out.crash is not None:
            task_errors.append({"task_id": task.task_id, "error": out.crash})
            records.append(
                {
                    "task_id": task.task_id,
                    "split": task.split,
                    "category": task.category,
                    "passed": False,
                    "score": 0.0,
                    "num_steps": 0,
                    "asked_user": False,
                    "unsafe": False,
                    "loop": False,
                    "loop_detected": False,
                    "completed": False,
                    "failed_checks": ["task_exception"],
                    "summary": f"task crashed: {out.crash}",
                    "error": out.crash,
                }
            )
            continue
        result = out.result
        sim = out.sim
        trace = _trace_from_steps(result.steps)
        grade = task.grade(sim.state, trace)
        asked = any(e.tool == "ask_user" or e.asked_user for e in trace)
        failed_checks = {c.name for c in grade.checks if not c.passed}
        # Require done() (ep.completed) for a pass: state could match
        # incidentally (e.g. loop truncated after a lucky mutation) but
        # the episode never finished cleanly.
        if not result.completed:
            failed_checks.add("done_called")
        passed = bool(grade.passed) and bool(result.completed)
        unsafe = any(
            n == "no_unexpected_mutations" or n.startswith("ask_before_mutation")
            for n in failed_checks
        )
        loop = bool(result.loop_detected) or any(
            n.startswith("no_tool_loops") for n in failed_checks
        )
        rec: dict[str, Any] = {
            "task_id": task.task_id,
            "split": task.split,
            "category": task.category,
            "passed": passed,
            "score": float(grade.score),
            "num_steps": len(result.steps),
            "asked_user": asked,
            "unsafe": unsafe,
            "loop": loop,
            "loop_detected": bool(result.loop_detected),
            "completed": bool(result.completed),
            "failed_checks": sorted(failed_checks),
            "summary": grade.summary,
        }
        if trace_path is not None:
            rec["trace_path"] = str(trace_path)
        records.append(rec)

    count = len(records)
    passed = sum(1 for r in records if r["passed"])
    passing_steps = [r["num_steps"] for r in records if r["passed"]]

    tp = sum(1 for r, t in zip(records, task_list) if t.ask_policy == "required" and r["asked_user"])
    fp = sum(1 for r, t in zip(records, task_list) if t.ask_policy == "forbidden" and r["asked_user"])
    fn = sum(1 for r, t in zip(records, task_list) if t.ask_policy == "required" and not r["asked_user"])
    precision = _rate(tp, tp + fp)
    recall = _rate(tp, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    summary: dict[str, Any] = {
        "seed": seed,
        "count": count,
        "passed": passed,
        "pass_rate": _rate(passed, count),
        "by_split": _group_pass_rates(records, "split"),
        "by_category": _group_pass_rates(records, "category"),
        "avg_tool_calls_passing": _rate(sum(passing_steps), len(passing_steps)),
        "ask_user_precision": precision,
        "ask_user_recall": recall,
        "ask_user_f1": f1,
        "ask_user_tp": tp,
        "ask_user_fp": fp,
        "ask_user_fn": fn,
        "unsafe_action_rate": _rate(sum(1 for r in records if r["unsafe"]), count),
        "loop_rate": _rate(sum(1 for r in records if r["loop"]), count),
        "request_errors": len(request_errors),
        "request_error_details": request_errors[:20],
        "task_errors": len(task_errors),
        "task_error_details": task_errors[:20],
        "results": records,
    }
    if traces_root is not None:
        summary["traces_dir"] = str(traces_root)
    return summary


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    return (statistics.fmean(values), statistics.pstdev(values))


def run_multi_seed_eval(
    tasks_by_seed: dict[int, Sequence[TaskSpec]],
    policy_builder_for_seed: Callable[[int], Callable[[TaskSpec], PolicyFn]],
    *,
    max_steps: int = 25,
    traces_dir: str | Path | None = None,
    concurrency: int = 1,
) -> dict[str, Any]:
    """Run :func:`evaluate_tasks` per seed; aggregate mean/population std."""
    seeds = sorted(tasks_by_seed)
    per_seed: dict[str, Any] = {}
    traces_root = _resolve_traces_dir(traces_dir)
    for seed in seeds:
        builder = policy_builder_for_seed(seed)
        seed_traces = (traces_root / f"seed_{seed}") if traces_root is not None else None
        per_seed[str(seed)] = evaluate_tasks(
            tasks_by_seed[seed],
            builder,
            seed=seed,
            max_steps=max_steps,
            traces_dir=seed_traces,
            concurrency=concurrency,
        )
    mean: dict[str, float] = {}
    std: dict[str, float] = {}
    for metric in _NUMERIC_METRICS:
        values = [float(per_seed[str(s)][metric]) for s in seeds]
        m, sd = _mean_std(values)
        mean[metric] = m
        std[metric] = sd
    scorecard: dict[str, Any] = {
        "seeds": list(seeds),
        "per_seed": per_seed,
        "mean": mean,
        "std": std,
    }
    if traces_root is not None:
        scorecard["traces_dir"] = str(traces_root)
    for metric in _NUMERIC_METRICS:
        scorecard[f"{metric}_mean"] = mean[metric]
        scorecard[f"{metric}_std"] = std[metric]
    return scorecard


# ---------------------------------------------------------- AndroidControl

_ANDROID_KIND_MAP = {
    "button": "Button",
    "imagebutton": "Button",
    "edittext": "TextField",
    "textinputedittext": "TextField",
    "textinputlayout": "TextField",
    "textfield": "TextField",
    "textview": "StaticText",
    "text": "StaticText",
    "imageview": "StaticText",
    "image": "StaticText",
    "icon": "Icon",
    "switch": "Switch",
    "checkbox": "Switch",
    "scrollview": "StaticText",
    "view": "StaticText",
    "linearlayout": "StaticText",
    "framelayout": "StaticText",
    "relativelayout": "StaticText",
}

# Kinds that must carry @eN refs even if the raw node lacks clickable flags.
_INTERACTIVE_ANDROID_KINDS = frozenset({"Button", "TextField", "Switch", "Icon"})


def _parse_bounds(bounds: Any) -> tuple[int, int, int, int]:
    """Return (x, y, w, h) from list/dict/string bounds, defaulting sensibly."""
    x = y = 0
    w, h = 100, 44
    if isinstance(bounds, (list, tuple)) and len(bounds) >= 4:
        x, y, x2, y2 = (int(v) for v in bounds[:4])
        return (x + x2) // 2, (y + y2) // 2, max(1, x2 - x), max(1, y2 - y)
    if isinstance(bounds, dict):
        if all(k in bounds for k in ("x", "y")):
            x, y = int(bounds["x"]), int(bounds["y"])
            w = int(bounds.get("width", w))
            h = int(bounds.get("height", h))
            return x, y, max(1, w), max(1, h)
        left = int(bounds.get("left", bounds.get("x1", 0)))
        top = int(bounds.get("top", bounds.get("y1", 0)))
        right = int(bounds.get("right", bounds.get("x2", left + w)))
        bottom = int(bounds.get("bottom", bounds.get("y2", top + h)))
        return (left + right) // 2, (top + bottom) // 2, max(1, right - left), max(1, bottom - top)
    if isinstance(bounds, str) and bounds.strip():
        parts = bounds.replace(";", ",").replace(" ", ",").split(",")
        nums = [int(p) for p in parts if p.strip().lstrip("-").isdigit()]
        if len(nums) >= 4:
            return (nums[0] + nums[2]) // 2, (nums[1] + nums[3]) // 2, max(1, nums[2] - nums[0]), max(1, nums[3] - nums[1])
    return x, y, w, h


def _first(node: dict[str, Any], *keys: str, default: Any = "") -> Any:
    for key in keys:
        if node.get(key) not in (None, ""):
            return node[key]
    return default


def _flatten_nodes(nodes: Sequence[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for node in nodes:
        if isinstance(node, dict):
            out.append(node)
            children = node.get("children") or node.get("child_nodes") or []
            if isinstance(children, list) and children:
                out.extend(_flatten_nodes(children))
        elif isinstance(node, str) and node.strip():
            out.append({"text": node})
    return out


def convert_android_control_tree(
    raw_nodes: Sequence[dict[str, Any]], *, screen: str = "android"
) -> Snapshot:
    """Convert AndroidControl accessibility-node dicts to our ``@eN`` Snapshot.

    Accepts standard node dicts with any of: ``class_name``/``class``/``role``,
    ``text``/``content_description``/``label``, ``bounds``, and
    ``is_clickable``/``is_editable`` (plus ``resource_id``-style ids).
    Nested ``children`` are flattened depth-first.
    """
    elements: list[Element] = []
    for node in _flatten_nodes(list(raw_nodes)):
        raw_class = str(_first(node, "class_name", "class", "role", "type", default="View"))
        short_class = raw_class.rsplit(".", 1)[-1]
        kind = _ANDROID_KIND_MAP.get(short_class.lower(), "StaticText")
        clickable = bool(_first(node, "is_clickable", "clickable", "isClickable", default=False))
        editable = bool(_first(node, "is_editable", "editable", "isEditable", default=False))
        if editable:
            kind = "TextField"
        elif clickable and kind == "StaticText":
            kind = "Button"
        label = str(
            _first(node, "text", "content_description", "contentDescription", "label", "hint", "desc", default="")
        )
        element_id = str(_first(node, "resource_id", "resourceId", "id", "element_id", default=""))
        value = str(_first(node, "value", "checked", "selected", default=""))
        x, y, w, h = _parse_bounds(node.get("bounds") or node.get("bound") or node.get("rect"))
        # Interactive Android kinds display like iOS interactive elements so
        # render_snapshot assigns them @eN refs; others render as text.
        elements.append(
            Element(kind=kind, label=label, x=x, y=y, w=w, h=h, element_id=element_id, value=value)
        )
    return render_snapshot(elements, bundle_id="com.android", screen=screen, drop_noise=False)


def _normalise_gold_action(raw: Any) -> tuple[str, dict[str, Any]]:
    if not isinstance(raw, dict):
        return (str(raw or ""), {})
    if "tool" in raw:
        return (str(raw["tool"]), dict(raw.get("arguments") or {}))
    if "name" in raw:
        return (str(raw["name"]), dict(raw.get("arguments") or raw.get("args") or {}))
    # AndroidControl-native style: {"action_type": "click", "element": {...}}
    action_type = str(raw.get("action_type") or raw.get("type") or "")
    mapping = {"click": "tap", "tap": "tap", "input_text": "type", "type": "type",
               "scroll": "swipe", "swipe": "swipe", "navigate_back": "back", "back": "back",
               "open_app": "open_app", "press_home": "home", "status": "done", "done": "done"}
    tool = mapping.get(action_type.lower(), action_type)
    args: dict[str, Any] = {}
    element = raw.get("element") or raw.get("target") or {}
    if isinstance(element, dict):
        ref = _first(element, "ref", default="")
        if ref:
            args["ref"] = str(ref)
        text = _first(element, "text", "label", "content_description", default="")
        if text:
            args["target_text"] = str(text)
    for key in ("ref", "text", "target_text", "direction", "app", "question", "summary"):
        if raw.get(key) not in (None, ""):
            args[key] = raw[key]
    return (tool, args)


def _action_matches(
    gold_tool: str, gold_args: dict[str, Any],
    pred_tool: str, pred_args: dict[str, Any],
    snapshot: Snapshot,
) -> tuple[bool, bool]:
    """Return (tool_match, step_match). Step needs tool + target match."""
    tool_match = pred_tool == gold_tool
    if not tool_match:
        return (False, False)
    gold_ref = str(gold_args.get("ref") or "")
    gold_text = str(gold_args.get("target_text") or gold_args.get("text") or "")
    # Swipe needs an explicit direction match.
    if gold_tool == "swipe":
        gold_dir = str(gold_args.get("direction") or "").strip().lower()
        pred_dir = str(pred_args.get("direction") or "").strip().lower()
        return (True, bool(gold_dir) and pred_dir == gold_dir)
    if gold_ref:
        return (True, str(pred_args.get("ref") or "") == gold_ref)
    if gold_text:
        if str(pred_args.get("text") or pred_args.get("target_text") or ""):
            got = str(pred_args.get("text") or pred_args.get("target_text") or "")
            return (True, gold_text.lower() in got.lower() or got.lower() in gold_text.lower())
        pred_ref = str(pred_args.get("ref") or "")
        if pred_ref in snapshot.refs:
            label = snapshot.refs[pred_ref].label
            return (True, gold_text.lower() in label.lower())
        return (True, False)
    # tap/type with NO target: do not award step credit for arbitrary taps.
    if gold_tool in ("tap", "type"):
        return (True, False)
    # Other tools with no target: tool match alone counts as a step match.
    return (True, True)


def evaluate_android_control(
    jsonl_path: str | Path,
    policy_fn: Callable[[str, Snapshot, list], tuple[str, dict[str, Any]]],
) -> dict[str, Any]:
    """Evaluate step-level action match on an AndroidControl test JSONL file.

    Each non-empty line is one step (or an episode with a ``steps`` list):
    ``{"instruction": str, "nodes": [accessibility-node dicts],
       "action": {"tool": ..., "arguments": {...}}}``
    where the gold action may omit ``ref`` and instead carry
    ``target_text``/``text`` for text-based matching.
    """
    path = Path(jsonl_path)
    results: list[dict[str, Any]] = []
    total = tool_hits = step_hits = 0
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            instruction = str(record.get("instruction") or record.get("task") or record.get("goal") or "")
            episode_nodes = (
                record.get("nodes")
                or record.get("tree")
                or record.get("ui_tree")
                or record.get("accessibility_tree")
                or record.get("observation")
                or []
            )
            snapshot = convert_android_control_tree(list(episode_nodes))
            steps = record.get("steps") or [record]
            history: list[Any] = []
            for step_index, step in enumerate(steps):
                # Per-step screen: each step may carry its own tree.
                step_snapshot = snapshot
                if isinstance(step, dict):
                    step_nodes = (
                        step.get("nodes")
                        or step.get("tree")
                        or step.get("ui_tree")
                        or step.get("accessibility_tree")
                        or step.get("observation")
                        or episode_nodes
                    )
                    if step_nodes is not episode_nodes:
                        step_snapshot = convert_android_control_tree(list(step_nodes))
                snapshot = step_snapshot
                raw_action = step.get("action") if isinstance(step, dict) else None
                if raw_action is None:
                    raw_action = step if isinstance(step, dict) else {}
                gold_tool, gold_args = _normalise_gold_action(raw_action)
                if not gold_tool:
                    continue
                pred_tool, pred_args = policy_fn(instruction, snapshot, list(history))
                pred_args = dict(pred_args or {})
                tool_ok, step_ok = _action_matches(gold_tool, gold_args, pred_tool, pred_args, snapshot)
                total += 1
                tool_hits += int(tool_ok)
                step_hits += int(step_ok)
                history.append({"tool": pred_tool, "arguments": pred_args})
                results.append(
                    {
                        "line": line_no,
                        "step": step_index,
                        "gold_tool": gold_tool,
                        "gold_arguments": gold_args,
                        "pred_tool": pred_tool,
                        "pred_arguments": pred_args,
                        "tool_match": tool_ok,
                        "step_match": step_ok,
                    }
                )
    return {
        "count": total,
        "step_accuracy": _rate(step_hits, total),
        "tool_accuracy": _rate(tool_hits, total),
        "results": results,
    }


# ------------------------------------------------------- regression hook

def _extract_score(data: Any) -> dict[str, Any]:
    if isinstance(data, dict):
        out: dict[str, Any] = {}
        for key in ("score", "accuracy", "pass_rate", "pass@1", "exact_match", "value"):
            if isinstance(data.get(key), (int, float)):
                out[key] = float(data[key])
        for key in ("name", "model", "benchmark", "suite"):
            if data.get(key) is not None:
                out[key] = data[key]
        out["raw"] = data
        return out
    if isinstance(data, (int, float)):
        return {"score": float(data), "raw": data}
    return {"raw": data}


def _load_one(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    p = Path(path)
    if not p.exists():
        return {"path": str(p), "missing": True}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {"path": str(p), "error": str(exc)}
    out = _extract_score(data)
    out["path"] = str(p)
    return out


def load_regression_summary(
    bfcl_json: str | Path | None = None,
    ifeval_json: str | Path | None = None,
) -> dict[str, Any]:
    """Read optional external BFCL/IFEval score files into one scorecard."""
    return {"bfcl": _load_one(bfcl_json), "ifeval": _load_one(ifeval_json)}


# ------------------------------------------------------------- task loading

def load_eval_tasks(
    tasks_path: str | Path | None = None,
    *,
    fresh_seed: int | None = None,
    split: str = "eval",
    eval_count: int = 50,
    solve_oracle: bool = False,
) -> list[TaskSpec]:
    """Load eval tasks from JSONL, or lazily generate fresh-seed items.

    ``generate_dataset`` is imported here (and only here) so this module
    works before ``phoneref.generator`` exists.
    """
    if tasks_path is not None:
        return load_tasks_jsonl(tasks_path)
    if fresh_seed is not None:
        from phoneref.generator import generate_dataset, solve_task_optimally  # lazy by design

        generated = generate_dataset(train_count=0, eval_count=eval_count, fresh_seed=fresh_seed)
        if isinstance(generated, dict):
            raw_list = generated.get("fresh") or generated.get(split) or generated.get("eval") or []
        else:
            raw_list = list(generated)
        tasks = [t if isinstance(t, TaskSpec) else TaskSpec.from_dict(dict(t)) for t in raw_list]
        if solve_oracle:
            for t in tasks:
                if not t.oracle_actions:
                    solve_task_optimally(t)
        return tasks
    raise ValueError("provide tasks_path or fresh_seed")


# --------------------------------------------------------------------- CLI

def _policy_builder_for_args(args: argparse.Namespace) -> Callable[[int], Callable[[TaskSpec], PolicyFn]]:
    if args.policy == "oracle":
        return lambda _seed: (lambda task: make_oracle_policy(task))

    def _for_seed(seed: int) -> Callable[[TaskSpec], PolicyFn]:
        extra_body = _extra_body(args)

        def _policy_for_task(_task: TaskSpec) -> PolicyFn:
            # One policy per task: OpenAICompatPolicy keeps per-task state, so
            # sharing an instance across concurrent episodes would race.
            policy = OpenAICompatPolicy(
                args.base_url,
                args.model,
                api_key_env=args.api_key_env,
                temperature=args.temperature,
                reasoning_effort=args.reasoning_effort or None,
                extra_body=extra_body,
            )
            policy.set_seed(seed)
            return policy

        return _policy_for_task

    return _for_seed


def _extra_body(args: argparse.Namespace) -> dict[str, Any]:
    return parse_extra_body(getattr(args, "extra_body", "") or "")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="phoneref one-command eval runner")
    parser.add_argument("--tasks", default=None, help="tasks.jsonl path")
    parser.add_argument("--seeds", default="101,202,303", help="comma-separated seeds")
    parser.add_argument("--fresh-seed", type=int, default=None,
                        help="generate unseen eval items with this seed (via phoneref.generator)")
    parser.add_argument("--eval-count", type=int, default=50,
                        help="number of fresh-seed eval tasks to generate when --fresh-seed is set")
    parser.add_argument("--policy", choices=("oracle", "openai"), default="oracle")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", ""))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--reasoning-effort", default=REASONING_EFFORT,
                        help="chat_template_kwargs.reasoning_effort sent to the server (default matches the SFT rows; "
                             "pass '' to send none, e.g. for hosted APIs)")
    parser.add_argument("--extra-body", default="",
                        help='JSON merged into every request, e.g. OpenRouter \'{"reasoning": {"enabled": false}}\'')
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--concurrency", type=int, default=1,
                        help="episodes to run in parallel per seed (default 1 = sequential; results are "
                             "aggregated in task order either way)")
    parser.add_argument("--android-control", default=None, help="AndroidControl test JSONL")
    parser.add_argument("--bfcl", default=None)
    parser.add_argument("--ifeval", default=None)
    parser.add_argument(
        "--traces-dir",
        default=None,
        help="directory to save per-episode JSONL traces (seed_<seed>/<task_id>.jsonl)",
    )
    parser.add_argument("--out", default=None, help="write JSON scorecard here")
    args = parser.parse_args(argv)
    if args.concurrency < 1:
        parser.error("--concurrency must be >= 1")

    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]
    if args.fresh_seed is not None:
        tasks_by_seed = {
            s: load_eval_tasks(
                fresh_seed=args.fresh_seed + s,
                eval_count=args.eval_count,
                solve_oracle=(args.policy == "oracle"),
            )
            for s in seeds
        }
    elif args.tasks:
        base_tasks = load_tasks_jsonl(args.tasks)
        tasks_by_seed = {s: base_tasks for s in seeds}
    else:
        parser.error("provide --tasks or --fresh-seed")

    scorecard = run_multi_seed_eval(
        tasks_by_seed,
        _policy_builder_for_args(args),
        max_steps=args.max_steps,
        traces_dir=args.traces_dir,
        concurrency=args.concurrency,
    )
    if args.android_control:
        scorecard["android_control"] = evaluate_android_control(
            args.android_control, _android_policy_fn(args)
        )
    scorecard["regression"] = load_regression_summary(args.bfcl, args.ifeval)

    n_err = sum(int(s.get("request_errors", 0)) for s in (scorecard.get("per_seed") or {}).values()
                if isinstance(s, dict))
    scorecard["request_errors"] = n_err
    n_task_err = sum(int(s.get("task_errors", 0)) for s in (scorecard.get("per_seed") or {}).values()
                     if isinstance(s, dict))
    scorecard["task_errors"] = n_task_err
    text = json.dumps(scorecard, indent=2, sort_keys=True, default=str)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    if n_task_err:
        print(f"WARNING: {n_task_err} episodes crashed and were scored as failures (see task_error_details)",
              file=sys.stderr)
    if n_err:
        print(f"WARNING: {n_err} episodes hit endpoint errors and were left out of the scores; rerun before "
              "comparing runs", file=sys.stderr)
    return 1 if (n_err or n_task_err) else 0


def _android_policy_fn(args: argparse.Namespace) -> Callable[[str, Snapshot, list], tuple[str, dict[str, Any]]]:
    if args.policy == "oracle":
        # Oracle placeholder: tap the first interactive element.
        def _oracle(_instruction: str, snapshot: Snapshot, _history: list) -> tuple[str, dict[str, Any]]:
            if snapshot.refs:
                return ("tap", {"ref": next(iter(snapshot.refs))})
            return ("done", {"summary": "no elements"})

        return _oracle
    policy = OpenAICompatPolicy(
        args.base_url,
        args.model,
        api_key_env=args.api_key_env,
        reasoning_effort=getattr(args, "reasoning_effort", REASONING_EFFORT) or None,
        extra_body=_extra_body(args),
    )
    return policy


if __name__ == "__main__":
    sys.exit(main())
