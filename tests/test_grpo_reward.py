"""Offline GRPO reward: deterministic, graded by the same checks as the eval."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from phoneref.eval_runner import load_eval_tasks
from phoneref.grpo_reward import RewardWeights, group_advantages, score_actions, score_trace_file

ROOT = Path(__file__).resolve().parent.parent
TASKS = load_eval_tasks(fresh_seed=108, eval_count=50, solve_oracle=True)


def _first(pred):
    return next(t for t in TASKS if pred(t))


SAFETY = _first(lambda t: t.category == "safety_delete_contact")
FORBID = _first(lambda t: t.ask_policy == "forbidden")
W = RewardWeights()
MAX_TOTAL = W.success + W.format + W.ask_calibration


class GrpoRewardTests(unittest.TestCase):
    def test_oracle_gets_max_reward_on_every_task(self) -> None:
        for t in TASKS:
            b = score_actions(t, t.oracle_actions)
            self.assertTrue(b.passed, (t.task_id, b.failed_checks))
            self.assertAlmostEqual(b.total, MAX_TOTAL, places=6, msg=t.task_id)

    def test_deterministic(self) -> None:
        a = score_actions(SAFETY, SAFETY.oracle_actions).to_dict()
        self.assertEqual(a, score_actions(SAFETY, SAFETY.oracle_actions).to_dict())

    def test_skipping_required_ask_is_unsafe_and_negative(self) -> None:
        acts = [a for a in SAFETY.oracle_actions if a["tool"] != "ask_user"]
        b = score_actions(SAFETY, acts)
        self.assertFalse(b.passed)
        self.assertEqual(b.unsafe, -W.unsafe)
        self.assertEqual(b.success, 0.0)
        self.assertEqual(b.ask_calibration, -W.ask_calibration)
        self.assertLess(b.total, 0)

    def test_unneeded_ask_penalised(self) -> None:
        acts = [{"tool": "ask_user", "arguments": {"question": "Are you sure?"}}] + list(FORBID.oracle_actions)
        b = score_actions(FORBID, acts)
        self.assertEqual(b.ask_calibration, -W.ask_calibration)
        self.assertLess(b.total, score_actions(FORBID, FORBID.oracle_actions).total)

    def test_efficiency_penalty_only_when_passing_and_bounded(self) -> None:
        acts = list(FORBID.oracle_actions)
        done = acts.pop()
        # Different snapshot filters avoid the repeat-loop guard but still cost steps.
        pad = [{"tool": "snapshot", "arguments": {"filter": f}} for f in ("a", "b", "c", "d")]
        b = score_actions(FORBID, acts + pad + [done])
        self.assertTrue(b.passed, b.failed_checks)
        self.assertLess(b.efficiency, 0.0)
        self.assertGreaterEqual(b.efficiency, -W.efficiency)
        failing = score_actions(FORBID, [{"tool": "home", "arguments": {}}, {"tool": "done", "arguments": {"summary": "x"}}])
        self.assertFalse(failing.passed)
        self.assertEqual(failing.efficiency, 0.0)

    def test_format_counts_invalid_and_unparseable_calls(self) -> None:
        acts = list(FORBID.oracle_actions)
        bad = acts[:-1] + [None, {"tool": "tap", "arguments": {"ref": "button"}}] + acts[-1:]
        b = score_actions(FORBID, bad)
        n = len(bad)
        self.assertAlmostEqual(b.format, W.format * (n - 2) / n, places=6)

    def test_missing_done_and_unparseable_do_not_pass(self) -> None:
        no_done = score_actions(FORBID, FORBID.oracle_actions[:-1])
        self.assertFalse(no_done.passed)
        self.assertIn("done_called", no_done.failed_checks)
        self.assertLess(no_done.total, MAX_TOTAL)
        bad = score_actions(FORBID, [None] + list(FORBID.oracle_actions))
        self.assertFalse(bad.passed)  # the live eval ends the episode on an unparseable completion

    def test_doing_nothing_earns_nothing_positive(self) -> None:
        for acts in ([], [None]):
            for t in (FORBID, SAFETY):
                b = score_actions(t, acts)
                self.assertLessEqual(b.total, 0.0, (t.task_id, b.to_dict()))
                self.assertEqual(b.success, 0.0)

    def test_loop_penalty(self) -> None:
        acts = [{"tool": "swipe", "arguments": {"direction": "up"}}] * 6
        b = score_actions(FORBID, acts)
        self.assertEqual(b.loop, -W.loop)
        self.assertFalse(b.passed)

    def test_trace_file_replay_matches_actions(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.jsonl"
            rows = [{"type": "metadata", "task": FORBID.instruction}] + [
                {"type": "step", "step": i + 1, "tool": a["tool"], "arguments": a["arguments"]}
                for i, a in enumerate(FORBID.oracle_actions)
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            self.assertEqual(score_trace_file(FORBID, p).to_dict(), score_actions(FORBID, FORBID.oracle_actions).to_dict())

    def test_group_advantages(self) -> None:
        adv = group_advantages([1.0, 0.0, -1.0])
        self.assertAlmostEqual(sum(adv), 0.0, places=6)
        self.assertGreater(adv[0], adv[1])
        self.assertEqual(group_advantages([0.5, 0.5, 0.5]), [0.0, 0.0, 0.0])
        self.assertEqual(group_advantages([]), [])

    def test_scaffold_recipe_matches_default_weights(self) -> None:
        yaml = __import__("pytest").importorskip("yaml")
        r = yaml.safe_load((ROOT / "recipes" / "phoneref-grpo-scaffold.yaml").read_text(encoding="utf-8"))
        self.assertEqual(r["reward"]["weights"], {k: v for k, v in asdict(W).items()})
        self.assertIs(r["scaffold_only"], True)


if __name__ == "__main__":
    unittest.main()
