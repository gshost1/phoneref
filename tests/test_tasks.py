"""Tests for TaskSpec, PhoneState round-trip serialization, and check materialization."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from phoneref.graders import TraceEvent
from phoneref.sim.state import default_phone_state
from phoneref.tasks import TaskSpec, load_tasks_jsonl, phone_state_from_dict, write_tasks_jsonl


class TestTasksContract(unittest.TestCase):
    def test_phone_state_roundtrip(self) -> None:
        st = default_phone_state()
        rebuilt = phone_state_from_dict(st.to_dict())
        self.assertEqual(st.to_dict(), rebuilt.to_dict())

    def test_task_spec_jsonl_roundtrip_and_grade(self) -> None:
        st = default_phone_state()
        spec = TaskSpec(
            task_id="test-001",
            split="eval",
            category="settings_toggle",
            instruction="Turn on Airplane Mode in Settings.",
            initial_state=st,
            ask_policy="forbidden",
            allowed_domains=["settings"],
            checks_spec=[
                {"type": "setting", "key": "airplane_mode", "expected": True},
                {"type": "ask_user_policy", "mode": "forbidden"},
                {"type": "no_tool_loops", "max_consecutive_repeats": 3},
            ],
            oracle_actions=[{"tool": "open_app", "arguments": {"app": "Settings"}}],
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tasks.jsonl"
            n = write_tasks_jsonl([spec], p)
            self.assertEqual(n, 1)
            loaded = load_tasks_jsonl(p)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].to_dict(), spec.to_dict())

        after = st.clone()
        after.settings.airplane_mode = True
        trace = [
            TraceEvent(step=1, tool="open_app", arguments={"app": "Settings"}),
            TraceEvent(step=2, tool="tap", arguments={"ref": "@e1"}),
            TraceEvent(step=3, tool="done", arguments={"summary": "Enabled Airplane Mode."}),
        ]
        res = spec.grade(after, trace)
        self.assertTrue(res.passed, res.summary)


if __name__ == "__main__":
    unittest.main()
