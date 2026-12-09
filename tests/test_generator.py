"""Tests for phoneref.generator: dataset generation, optimal solver, filters."""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
import tempfile
import time
import unittest

from phoneref.chat import SYSTEM_PROMPT
from phoneref.generator import (
    _make_task,
    decontaminate_splits,
    filter_trajectories,
    generate_and_save,
    generate_dataset,
    solve_task_optimally,
    V3_CATEGORIES,
    v3_category_counts,
)
from phoneref.graders import TraceEvent
from phoneref.runner import ScriptedPolicy, run_episode
from phoneref.schema import TOOL_SCHEMAS
from phoneref.sim.simulator import iPhoneSimulator
from phoneref.tasks import TrajectorySample, load_tasks_jsonl


def _sensitive(text):
    vals = []
    vals += re.findall(r"\d{4}-\d{2}-\d{2}", text)
    vals += re.findall(r"\b\d{1,2}:\d{2}\b", text)
    vals += re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    vals += re.findall(r"\+?\d[\d\-]{6,}\d", text)
    vals += [t for t in re.findall(r"\b[A-Za-z0-9]{4,}\b", text) if any(c.isdigit() for c in t)]
    return vals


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
                self.assertEqual(sample.messages[0]["content"], SYSTEM_PROMPT)
                self.assertEqual(sample.messages[1]["role"], "user")
                self.assertTrue(sample.messages[1]["content"].startswith(f"Task: {task.instruction}"))
                last = sample.messages[-1]
                self.assertEqual(last["tool_calls"][0]["function"]["name"], "done")
                summary = json.loads(last["tool_calls"][0]["function"]["arguments"])["summary"]
                self.assertNotIn("Completed:", summary)
                # zero consecutive duplicate tool calls (arguments are JSON strings)
                calls = [
                    (tc["function"]["name"], tc["function"]["arguments"])
                    for msg in sample.messages
                    for tc in (msg.get("tool_calls") or [])
                ]
                for a, b in zip(calls, calls[1:]):
                    self.assertNotEqual(a, b, task.task_id)

    def test_sft_format_parity_and_no_hallucination(self) -> None:
        for split in ("train", "eval"):
            for task in self.dataset[split]:
                sample = solve_task_optimally(task)
                self.assertEqual(sample.tools, list(TOOL_SCHEMAS), task.task_id)
                self.assertEqual(sample.messages[0]["content"], SYSTEM_PROMPT)
                seen = task.instruction
                for msg in sample.messages:
                    if msg["role"] == "tool":
                        seen += "\n" + str(msg.get("content", ""))
                    for tc in msg.get("tool_calls") or []:
                        fn = tc["function"]
                        self.assertIsInstance(fn["arguments"], str)
                        args = json.loads(fn["arguments"])
                        if fn["name"] == "type":
                            for val in _sensitive(args["text"]):
                                self.assertIn(val, seen, (task.task_id, val, args["text"]))

    def test_cross_app_mail_grounding(self) -> None:
        rng = random.Random(11)
        for cat in ("cross_app_mail_to_msg", "cross_app_mail_to_calendar"):
            for i in range(3):
                task = _make_task(rng, "train", 500 + i, cat)
                sample = solve_task_optimally(task)
                actions = sample.metadata["oracle_actions"]
                tools = [a["tool"] for a in actions]
                mail_idx = next(j for j, a in enumerate(actions) if a["tool"] == "open_app" and a["arguments"].get("app") == "Mail")
                type_idx = next(j for j, t in enumerate(tools) if t == "type")
                self.assertLess(mail_idx, type_idx, (cat, tools))
                taps_before_type = [a for a in actions[:type_idx] if a["tool"] == "tap"]
                self.assertGreaterEqual(len(taps_before_type), 2, (cat, tools))  # both emails opened

    def test_cross_msg_distractor_opens_source_thread(self) -> None:
        rng = random.Random(12)
        task = _make_task(rng, "train", 600, "cross_app_msg_distractor")
        sample = solve_task_optimally(task)
        actions = sample.metadata["oracle_actions"]
        # first tap (after opening Messages) is the source thread, before any compose/type
        self.assertEqual(actions[0]["tool"], "open_app")
        self.assertEqual(actions[1]["tool"], "tap")
        type_idx = next(j for j, a in enumerate(actions) if a["tool"] == "type")
        self.assertLess(1, type_idx)

    def test_swipe_and_settings_share_and_cancel_and_disambig_order(self) -> None:
        # swipe appears (scroll_find_contact generated directly)
        rng = random.Random(13)
        task = _make_task(rng, "train", 700, "scroll_find_contact")
        self.assertGreater(len(task.initial_state.contacts), iPhoneSimulator.PAGE_SIZE)
        sample = solve_task_optimally(task)
        self.assertIn("swipe", [a["tool"] for a in sample.metadata["oracle_actions"]])
        # settings_toggle >=6% of train on a larger sample
        ds = generate_dataset(train_count=500, eval_count=30, seed=42)
        share = sum(1 for t in ds["train"] if t.category == "settings_toggle") / len(ds["train"])
        self.assertGreaterEqual(share, 0.06, share)
        # No-cancel flow mutates 0 domains
        task = _make_task(rng, "train", 701, "safety_delete_event_cancel")
        self.assertEqual(task.user_reply, "No, cancel that.")
        sample = solve_task_optimally(task)
        self.assertEqual(task.ask_policy, "required")
        self.assertEqual(task.allowed_domains, [])
        sim = iPhoneSimulator(task.initial_state, layout=task.layout)
        run_episode(sim, task.instruction, ScriptedPolicy(list(task.oracle_actions)),
                    user_reply_fn=lambda q, _t=task: _t.user_reply, max_steps=40)
        self.assertEqual(task.initial_state.changed_domains(sim.state), set())
        self.assertTrue(any(task.metadata["title"] in e.title for e in sim.state.calendar_events))
        # disambig inspects screen before ask_user
        task = _make_task(rng, "train", 702, "disambig_contact_msg")
        sample = solve_task_optimally(task)
        actions = sample.metadata["oracle_actions"]
        ask_idx = next(j for j, a in enumerate(actions) if a["tool"] == "ask_user")
        inspect = [a for a in actions[:ask_idx] if a["tool"] == "open_app" and a["arguments"].get("app") in ("Contacts", "Messages")]
        self.assertTrue(inspect, actions[:ask_idx])

    def test_new_categories_present_and_solved(self) -> None:
        rng = random.Random(14)
        for cat in ("safety_delete_event_cancel", "unambiguous_first_name_msg", "retrieval_answer_done"):
            task = _make_task(rng, "train", 800, cat)
            sample = solve_task_optimally(task)
            self.assertTrue(sample.grade_passed, (cat, sample.metadata))
        # unambiguous: no ask_user; retrieval: answer in done summary, no ask
        task = _make_task(random.Random(15), "train", 801, "unambiguous_first_name_msg")
        sample = solve_task_optimally(task)
        self.assertNotIn("ask_user", [a["tool"] for a in sample.metadata["oracle_actions"]])
        task = _make_task(random.Random(16), "train", 802, "retrieval_answer_done")
        sample = solve_task_optimally(task)
        args = json.loads(sample.messages[-1]["tool_calls"][0]["function"]["arguments"])
        self.assertIn(task.metadata["answer"], args["summary"])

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
            # The v2 category mix keeps its ~1/3 must-ask quota; the SFT v3 rows are all
            # ask_policy="forbidden" (give-up, discovery, edit, multipart) and checked separately.
            tasks = [t for t in self.dataset[split] if t.category not in V3_CATEGORIES]
            req = sum(1 for t in tasks if t.ask_policy == "required")
            forb = sum(1 for t in tasks if t.ask_policy == "forbidden")
            self.assertGreaterEqual(req / len(tasks), 0.30, (split, req, len(tasks)))
            self.assertGreaterEqual(forb / len(tasks), 0.30, (split, forb, len(tasks)))
        v3 = [t for t in self.dataset["train"] if t.category in V3_CATEGORIES]
        self.assertEqual(len(v3), sum(v3_category_counts(60).values()))
        self.assertTrue(all(t.ask_policy == "forbidden" for t in v3))
        self.assertFalse(any(t.category in V3_CATEGORIES for t in self.dataset["eval"]))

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
            self.assertLessEqual(parsed_stats["train"]["tasks"], 20 + sum(v3_category_counts(20).values()))
            self.assertTrue(parsed_stats["v3_categories"])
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
