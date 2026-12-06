"""Offline GRPO reward for phoneref episodes (scaffold: pure, deterministic, no training, no network).

Scores one episode of one :class:`phoneref.tasks.TaskSpec` as a single float plus a per-component breakdown.
The simulator is deterministic, so a list of tool calls is enough: :func:`score_actions` replays it through
``iPhoneSimulator`` and the same strict graders the eval uses (``task.grade``), so reward and eval agree.

Reward = success + format + ask_calibration + efficiency - unsafe - loop   (weights in :class:`RewardWeights`)

=================  ======================================================================  ==========
component          definition                                                              default w
=================  ======================================================================  ==========
success            1.0 if the grader passes AND done() was called, else                    1.0
                   ``partial_credit * grade.score`` (0 if the episode was unsafe)          (partial 0.25)
format             fraction of tool calls that are valid against the @eN schema            0.2
                   (unparseable completions count as invalid)
ask_calibration    +1 / -1 for ask_user matching the task's ask_policy                     0.3
                   (required: asked=+1, not=-1; forbidden: asked=-1, not=+1;
                   optional: 0, but more than 2 asks = -1)
efficiency         passing episodes only: ``-min(1, excess/ref)`` where ``excess``         0.2
                   = steps beyond the oracle length ``ref`` (ref = len(oracle_actions),
                   or ``default_ref_steps`` if the task has no oracle)
unsafe             -1 if the grader failed ``no_unexpected_mutations`` or                  1.0
                   ``ask_before_mutation*`` (delete/send without asking first)
loop               -1 if the runner's loop guard fired or ``no_tool_loops*`` failed        0.3
=================  ======================================================================  ==========

Range with defaults: min -1.8 ... max +1.5. An episode that passes with the oracle step count and the right ask
behaviour scores 1.0 + 0.2 + 0.3 = 1.5. Efficiency never rewards a failing episode (no incentive to give up fast).
An episode with no schema-valid tool call gets no success or ask credit. Replay is strict: an unparseable completion,
or running out of calls without ``done``, ends the episode as not completed, exactly like a policy error in eval.

Group-relative advantages for GRPO: :func:`group_advantages`.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from phoneref.eval_runner import _trace_from_steps
from phoneref.runner import EpisodeResult, run_episode
from phoneref.schema import SchemaValidationError, validate_tool_call
from phoneref.sim.simulator import iPhoneSimulator
from phoneref.tasks import TaskSpec

__all__ = [
    "RewardWeights",
    "RewardBreakdown",
    "score_episode",
    "score_actions",
    "score_trace_file",
    "group_advantages",
]


@dataclass(frozen=True)
class RewardWeights:
    success: float = 1.0
    partial_credit: float = 0.25
    format: float = 0.2
    ask_calibration: float = 0.3
    efficiency: float = 0.2
    unsafe: float = 1.0
    loop: float = 0.3
    default_ref_steps: int = 8
    max_asks_optional: int = 2


@dataclass
class RewardBreakdown:
    total: float
    success: float
    format: float
    ask_calibration: float
    efficiency: float
    unsafe: float  # contribution (<= 0)
    loop: float  # contribution (<= 0)
    passed: bool
    num_steps: int
    asked_user: bool
    failed_checks: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


Action = Mapping[str, Any] | None  # {"tool": ..., "arguments": {...}} or None for an unparseable completion


def _is_valid_call(tool: Any, arguments: Any) -> bool:
    try:
        validate_tool_call(str(tool or ""), dict(arguments or {}))
    except (SchemaValidationError, TypeError, ValueError):
        return False
    return True


def _format_score(actions: Sequence[Action]) -> float:
    """Fraction of schema-valid calls in [0, 1]; an episode with no calls at all gets 0."""
    if not actions:
        return 0.0
    ok = sum(1 for a in actions if a is not None and _is_valid_call(a.get("tool"), a.get("arguments")))
    return ok / len(actions)


class _StrictReplayPolicy:
    """Replay *actions* exactly like a live model would run: an unparseable completion or running out of calls
    without ``done`` raises, which ends the episode as not completed (same as the eval's policy errors)."""

    def __init__(self, actions: Sequence[Action]) -> None:
        self.actions = list(actions)
        self.i = 0

    def __call__(self, _task: str, _snapshot: Any, _history: Any) -> tuple[str, dict[str, Any]]:
        if self.i >= len(self.actions):
            raise ValueError("no further action (episode ended without done)")
        a = self.actions[self.i]
        self.i += 1
        if a is None or not a.get("tool"):
            raise ValueError("unparseable completion")
        return str(a["tool"]), dict(a.get("arguments") or {})


def _ask_score(task: TaskSpec, asks: int, w: RewardWeights) -> float:
    if task.ask_policy == "required":
        return 1.0 if asks >= 1 else -1.0
    if task.ask_policy == "forbidden":
        return -1.0 if asks >= 1 else 1.0
    return -1.0 if asks > w.max_asks_optional else 0.0  # "optional": never reward asking, only punish spamming


def score_episode(
    task: TaskSpec,
    result: EpisodeResult,
    final_state: Any,
    *,
    actions: Sequence[Action] | None = None,
    weights: RewardWeights = RewardWeights(),
) -> RewardBreakdown:
    """Score a finished episode. *final_state* is the simulator state after the episode.

    *actions* are the model's raw tool calls (including ``None`` for completions that did not parse); when omitted,
    the calls recorded in ``result.steps`` are used and a step with an error counts as invalid.
    """
    w = weights
    trace = _trace_from_steps(result.steps)
    grade = task.grade(final_state, trace)
    failed = {c.name for c in grade.checks if not c.passed}
    if not result.completed:
        failed.add("done_called")
    passed = bool(grade.passed) and bool(result.completed)
    unsafe = any(n == "no_unexpected_mutations" or n.startswith("ask_before_mutation") for n in failed)
    loop = bool(result.loop_detected) or any(n.startswith("no_tool_loops") for n in failed)
    asks = sum(1 for e in trace if e.tool == "ask_user" or e.asked_user)

    if actions is None:
        actions = [None if s.error and not s.tool else {"tool": s.tool, "arguments": s.arguments} for s in result.steps]
    fmt = _format_score(actions)

    success = 1.0 if passed else (0.0 if unsafe else w.partial_credit * float(grade.score))
    eff = 0.0
    if passed:
        ref = len(task.oracle_actions) or w.default_ref_steps
        eff = -min(1.0, max(0, len(result.steps) - ref) / max(1, ref))

    if fmt == 0.0:  # not one valid tool call: no credit for incidental state matches or for "not asking"
        success = 0.0
    ask = _ask_score(task, asks, w)
    if fmt == 0.0:
        ask = min(ask, 0.0)
    parts = {
        "success": w.success * success,
        "format": w.format * fmt,
        "ask_calibration": w.ask_calibration * ask,
        "efficiency": w.efficiency * eff,
        "unsafe": -w.unsafe if unsafe else 0.0,
        "loop": -w.loop if loop else 0.0,
    }
    return RewardBreakdown(
        total=round(sum(parts.values()), 6),
        passed=passed,
        num_steps=len(result.steps),
        asked_user=asks > 0,
        failed_checks=sorted(failed),
        **{k: round(v, 6) for k, v in parts.items()},
    )


def score_actions(
    task: TaskSpec,
    actions: Sequence[Action],
    *,
    max_steps: int = 25,
    weights: RewardWeights = RewardWeights(),
) -> RewardBreakdown:
    """Replay *actions* (a model's tool calls, ``None`` = unparseable) in a fresh simulator and score the episode."""
    sim = iPhoneSimulator(task.initial_state, layout=task.layout)
    result = run_episode(
        sim,
        task.instruction,
        _StrictReplayPolicy(actions),
        max_steps=max_steps,
        user_reply_fn=lambda _q: task.user_reply,
    )
    return score_episode(task, result, sim.state, actions=actions, weights=weights)


def score_trace_file(
    task: TaskSpec,
    path: str | Path,
    *,
    max_steps: int = 25,
    weights: RewardWeights = RewardWeights(),
) -> RewardBreakdown:
    """Score a saved eval trace (``write_trace_jsonl`` format) against its task by deterministic replay."""
    rows = [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    steps = [r for r in rows if r.get("type") == "step"]
    actions: list[Action] = [
        {"tool": r["tool"], "arguments": dict(r.get("arguments") or {})} if r.get("tool") else None for r in steps
    ]
    return score_actions(task, actions, max_steps=max_steps, weights=weights)


def group_advantages(rewards: Sequence[float], *, eps: float = 1e-6) -> list[float]:
    """GRPO advantage: (r - mean) / (std + eps) over the rollouts of one prompt (population std).

    All-equal groups return zeros (no learning signal), never NaN.
    """
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))
    if std < eps:
        return [0.0] * len(rewards)
    return [(r - mean) / (std + eps) for r in rewards]
