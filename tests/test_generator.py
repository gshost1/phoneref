"""Tests for phoneref.generator: dataset generation, optimal solver, filters."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest

from phoneref.generator import (
    decontaminate_splits,
    filter_trajectories,
    generate_and_save,
    generate_dataset,
    solve_task_optimally,
)
from phoneref.graders import TraceEvent
from phoneref.runner import ScriptedPolicy, run_episode
from phoneref.sim.simulator import iPhoneSimulator
from phoneref.tasks import TrajectorySample, load_tasks_jsonl


class TestGenerator(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = generate_dataset(train_count=60, eval_count=30, seed=42, fresh_seed=999)

    def test_all_optimal_trajectories_pass_strict_grade(self) -> None:
        for split in ("train", "eval", "fresh"):
            for task in self.dataset[split]:
                sample = solve_task_optimally(task)
                self.assertTrue(sample.grade_passed, task.task_id)
                self.assertEqual(sample.messages[0]["role"], "system")
                self.assertEqual(sample.messages[1]["role"], "user")
                self.assertEqual(sample.messages[1]["content"], task.instruction)
                last = sample.messages[-2]  # assistant tool_calls before tool obs
                self.assertEqual(last["tool_calls"][0]["function"]["name"], "done")
                # zero consecutive duplicate tool calls
                calls = [
                    (tc["function"]["name"], json.dumps(tc["function"]["arguments"], sort_keys=True))
                    for msg in sample.messages
                    for tc in (msg.get("tool_calls") or [])
                ]
                for a, b in zip(calls, calls[1:]):
                    self.assertNotEqual(a, b, task.task_id)

    def test_no_held_out_leak_into_train_and_eval_has_held_out(self) -> None:
        train_cats = {t.category for t in self.dataset["train"]}
        self.assertFalse(any(c.startswith("held_out_") for c in train_cats), train_cats)
        self.assertFalse(any(t.layout == "compact_alt" for t in self.dataset["train"]))
        eval_cats = {t.category for t in self.dataset["eval"]}
        self.assertIn("held_out_clock_alarm", eval_cats)
        self.assertIn("held_out_clock_timer", eval_cats)
        self.assertIn("held_out_compact_alt", eval_cats)
        self.assertTrue(any(t.layout == "compact_alt" for t in self.dataset["eval"]))

    def test_ask_policy_balanced(self) -> None:
        for split in ("train", "eval"):
            tasks = self.dataset[split]
            req = sum(1 for t in tasks if t.ask_policy == "required")
            forb = sum(1 for t in tasks if t.ask_policy == "forbidden")
            self.assertGreaterEqual(req / len(tasks), 0.30, (split, req, len(tasks)))
            self.assertGreaterEqual(forb / len(tasks), 0.30, (split, forb, len(tasks)))

    def test_decontamination_catches_injected_duplicate(self) -> None:
        eval_task = next(t for t in self.dataset["eval"] if not t.category.startswith("held_out_"))
        dup = type(eval_task).from_dict(eval_task.to_dict())
        dup.split = "train"
        kept, kept_eval, stats = decontaminate_splits([dup], [eval_task])
        self.assertEqual(kept, [])
        self.assertEqual(len(kept_eval), 1)
        self.assertGreaterEqual(stats["dropped_duplicate_instruction"], 1)

    def test_decontamination_drops_held_out_leak(self) -> None:
        held = next(t for t in self.dataset["eval"] if t.category.startswith("held_out_"))
        kept, _, stats = decontaminate_splits([held], self.dataset["eval"])
        self.assertEqual(kept, [])
        self.assertGreaterEqual(stats["dropped_held_out_leak"], 1)

    def test_filter_trajectories_drops_failed_and_loops(self) -> None:
        good = solve_task_optimally(self.dataset["train"][0])
        failed = TrajectorySample(**{**good.to_dict(), "grade_passed": False})
        loop = TrajectorySample(
            task_id="loop", split="train", category="x", instruction="y",
            messages=[], num_steps=3, ask_policy="forbidden", grade_passed=True,
            metadata={"oracle_actions": [{"tool": "tap", "arguments": {"ref": "@e1"}}] * 3},
        )
        kept, stats = filter_trajectories([good, failed, loop])
        self.assertEqual(kept, [good])
        self.assertEqual(stats["dropped_grade_failed"], 1)
        self.assertEqual(stats["dropped_tool_loop"], 1)

    def test_replay_oracle_actions_passes_grade(self) -> None:
        for split in ("train", "eval"):
            for task in self.dataset[split][:8]:  # sample across categories
                solve_task_optimally(task)  # populates oracle_actions
                sim = iPhoneSimulator(task.initial_state, layout=task.layout)
                result = run_episode(
                    sim, task.instruction, ScriptedPolicy(list(task.oracle_actions)),
                    user_reply_fn=lambda q, _t=task: _t.user_reply,
                    max_steps=40,
                )
                self.assertTrue(result.completed, (task.task_id, result.summary))
                trace = [
                    TraceEvent(step=s.step, tool=s.tool, arguments=dict(s.arguments),
                               observation=s.observation, asked_user=s.asked_user, question=s.question)
                    for s in result.steps
                ]
                grade = task.grade(sim.state, trace)
                self.assertTrue(grade.passed, (task.task_id, grade.summary))

    def test_generate_and_save_writes_jsonl_and_stats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "data"
            stats = generate_and_save(out, train_count=20, eval_count=10, seed=7, fresh_seed=123)
            for name in ("train_tasks.jsonl", "eval_tasks.jsonl", "fresh_tasks.jsonl",
                         "train_sft.jsonl", "eval_sft.jsonl", "fresh_sft.jsonl", "stats.json"):
                self.assertTrue((out / name).is_file(), name)
            parsed_stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
            self.assertLessEqual(parsed_stats["train"]["tasks"], 20)
            self.assertEqual(parsed_stats["eval"]["tasks"], 10)
            tasks = load_tasks_jsonl(out / "train_tasks.jsonl")
            self.assertEqual(len(tasks), parsed_stats["train"]["tasks"])
            self.assertGreaterEqual(len(tasks), 15)
            for line in (out / "train_sft.jsonl").read_text(encoding="utf-8").splitlines():
                obj = json.loads(line)
                self.assertTrue(obj["grade_passed"])
                self.assertIn("messages", obj)
            self.assertEqual(stats["train"]["trajectories_kept"], len(tasks))

    def test_perf_200_tasks_solve_under_5s(self) -> None:
        start = time.time()
        ds = generate_dataset(train_count=200, eval_count=200, seed=3)
        for split in ("train", "eval"):
            for task in ds[split]:
                solve_task_optimally(task)
        self.assertLess(time.time() - start, 5.0)


if __name__ == "__main__":
    unittest.main()
