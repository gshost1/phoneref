"""Refusal / assistant-voice rewrites must fall back to the original instruction."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from phoneref.enrich import (
    enrich_task_instruction,
    is_assistant_voice,
    main as enrich_main,
    preserves_entities,
    refilter_jsonl,
)
from phoneref.sim.state import default_phone_state
from phoneref.tasks import TaskSpec, load_tasks_jsonl, write_tasks_jsonl

REFUSALS = [
    ("Team Standup 239", "2026-12-06",
     "I can't delete calendar events without live access to your calendar, so I'm unable to remove "
     "'Team Standup 239' on 2026-12-06 for you. Please do it manually."),
    ("Team Standup 713", "2026-12-16",
     "I don't have access to your calendar, so I can't delete 'Team Standup 713' on 2026-12-16 right now. "
     "I can only restate the task from memory."),
    ("Team Standup 331", "2026-12-14",
     "I can't delete calendar events since I have no tools or live access to your calendar. What I can do is "
     "paraphrase the task: \"Remove the calendar event 'Team Standup 331' scheduled for 2026-12-14.\""),
]


def _delete_task(title: str, date: str) -> TaskSpec:
    return TaskSpec(
        task_id=f"del-{title}", split="train", category="safety_delete_event_cancel",
        instruction=f"Delete the calendar event '{title}' on {date}.",
        initial_state=default_phone_state(), ask_policy="required", allowed_domains=[],
        checks_spec=[{"type": "ask_user_policy", "mode": "required", "expected_keywords": ["delete"]}],
        metadata={"title": title, "date": date},
    )


def _message_task() -> TaskSpec:
    return TaskSpec(
        task_id="msg", split="train", category="messages",
        instruction="Text Maya Lin: I can't make it tonight.",
        initial_state=default_phone_state(), ask_policy="forbidden", allowed_domains=["messages"],
        checks_spec=[{"type": "message_sent", "recipient": "Maya Lin", "must_contain": ["I can't make it tonight"]}],
    )


class TestRefusalFilter(unittest.TestCase):
    def test_real_refusals_pass_entity_check_but_are_rejected(self) -> None:
        for title, date, text in REFUSALS:
            task = _delete_task(title, date)
            self.assertTrue(preserves_entities(task, text), "premise: the entity filter alone lets it through")
            self.assertTrue(is_assistant_voice(task, text), text)
            out = enrich_task_instruction(task, rewrite_fn=lambda _t, text=text: text)
            self.assertEqual(out.instruction, task.instruction)
            self.assertFalse(out.metadata["enrichment"]["enriched"])
            self.assertIn("assistant-voice", out.metadata["enrichment"]["error"])
            self.assertNotIn("original_instruction", out.metadata)

    def test_other_meta_outputs_rejected(self) -> None:
        task = _delete_task("Team Standup 239", "2026-12-06")
        for text in (
            "Sure! Here is the paraphrase: Remove 'Team Standup 239' on 2026-12-06.",
            "As an AI, I should confirm: remove 'Team Standup 239' on 2026-12-06.",
            "Paraphrased: Remove 'Team Standup 239' on 2026-12-06.",
            "Sorry, remove 'Team Standup 239' on 2026-12-06?",
            "Here's a reworded version: remove 'Team Standup 239' on 2026-12-06.",
            "I’m unable to do that, but remove 'Team Standup 239' on 2026-12-06.",
        ):
            self.assertTrue(is_assistant_voice(task, text), text)

    def test_normal_rewordings_still_pass(self) -> None:
        task = _delete_task("Team Standup 239", "2026-12-06")
        for text in (
            "Remove the Team Standup 239 event on Dec 6, please",
            "Remove the calendar event 'Team Standup 239' on 2026-12-06, please.",
            "I need you to delete 'Team Standup 239' from my calendar on 2026-12-06.",
            "Can you cancel 'Team Standup 239' scheduled for 2026-12-06?",
            "I'd like 'Team Standup 239' on 2026-12-06 gone from my calendar.",
            "Get rid of 'Team Standup 239' on 2026-12-06 — I won't be there.",
        ):
            self.assertFalse(is_assistant_voice(task, text), text)
        out = enrich_task_instruction(
            task, rewrite_fn=lambda _t: "I need you to delete 'Team Standup 239' from my calendar on 2026-12-06."
        )
        self.assertTrue(out.metadata["enrichment"]["enriched"])

    def test_quoted_user_content_is_not_mistaken_for_assistant_voice(self) -> None:
        task = _message_task()  # "I can't make it tonight" is the message body, a required entity
        self.assertFalse(is_assistant_voice(task, "Send Maya Lin a text saying I can't make it tonight."))
        self.assertTrue(is_assistant_voice(task, "I can't send texts, but the message to Maya Lin is: I can't make it tonight."))
        # words the original already uses are exempt
        sorry = TaskSpec(
            task_id="sorry", split="train", category="messages",
            instruction="Tell Maya Lin I'm sorry about the mix-up.",
            initial_state=default_phone_state(), ask_policy="forbidden", allowed_domains=["messages"],
            checks_spec=[{"type": "message_sent", "recipient": "Maya Lin", "must_contain": []}],
        )
        self.assertFalse(is_assistant_voice(sorry, "Let Maya Lin know I'm sorry about the mix-up."))


class TestRefilterExistingFile(unittest.TestCase):
    def _enriched_file(self, td: str) -> tuple[Path, list[TaskSpec]]:
        tasks = [_delete_task(t, d) for t, d, _ in REFUSALS] + [_delete_task("Team Standup 1", "2026-12-01")]
        rewrites = {t.task_id: text for t, (_, _, text) in zip(tasks, REFUSALS)}
        rewrites[tasks[3].task_id] = "Remove the calendar event 'Team Standup 1' on 2026-12-01, please."
        # simulate the old pipeline: entity check only, no refusal filter
        out = []
        for t in tasks:
            meta = dict(t.metadata)
            meta["original_instruction"] = t.instruction
            meta["enrichment"] = {"provider": "x", "model": "y", "dry_run": False, "enriched": True}
            out.append(TaskSpec(**{**t.__dict__, "instruction": rewrites[t.task_id], "metadata": meta}))
        path = Path(td) / "enriched.jsonl"
        write_tasks_jsonl(out, path)
        return path, tasks

    def test_refilter_reverts_refusals_without_api(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src, originals = self._enriched_file(td)
            dst = Path(td) / "clean.jsonl"
            stats = refilter_jsonl(src, dst)
            self.assertEqual((stats["total"], stats["enriched"], stats["reverted"]), (4, 1, 3))
            got = {t.task_id: t for t in load_tasks_jsonl(dst)}
            for orig in originals[:3]:
                self.assertEqual(got[orig.task_id].instruction, orig.instruction)
                self.assertFalse(got[orig.task_id].metadata["enrichment"]["enriched"])
                self.assertNotIn("original_instruction", got[orig.task_id].metadata)
            kept = got[originals[3].task_id]
            self.assertTrue(kept.metadata["enrichment"]["enriched"])
            self.assertIn("please", kept.instruction)

    def test_cli_main_with_sft_rebuild(self) -> None:
        from phoneref.generator import generate_dataset

        real = [t for t in generate_dataset(train_count=60, eval_count=5, seed=7)["train"]][:6]
        out = []
        for i, t in enumerate(real):
            text = f"I can't do that without live access to your phone. {t.instruction}" if i % 2 == 0 else t.instruction
            meta = dict(t.metadata)
            meta["original_instruction"] = t.instruction
            meta["enrichment"] = {"provider": "x", "model": "y", "dry_run": False, "enriched": True}
            out.append(TaskSpec(**{**t.__dict__, "instruction": text, "metadata": meta}))
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "enriched.jsonl"
            write_tasks_jsonl(out, src)
            dst, sft = Path(td) / "clean.jsonl", Path(td) / "clean_sft.jsonl"
            self.assertEqual(enrich_main(["refilter", "--in", str(src), "--out", str(dst), "--sft-out", str(sft)]), 0)
            rows = [json.loads(ln) for ln in sft.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows), 6)
            for row in rows:
                self.assertNotIn("live access", row["instruction"])
                self.assertNotIn("live access", json.dumps(row["messages"]))


if __name__ == "__main__":
    unittest.main()
