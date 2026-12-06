"""Runner loop guard (single-char typing, repeated actions, one recovery hint) and prompt-prefix stability."""

from __future__ import annotations

import json
import os
import unittest
from unittest import mock

from phoneref.backend import BackendError, PhoneBackend
from phoneref.chat import SYSTEM_PROMPT, OpenAICompatPolicy
from phoneref.runner import (
    LOOP_RECOVERY_ENV,
    REPEAT_HINT,
    ScriptedPolicy,
    loop_recovery_default,
    run_episode,
)
from phoneref.schema import TOOL_SCHEMAS
from phoneref.tree import render_snapshot


class FakeBackend(PhoneBackend):
    """Screen that never changes except for an optional step counter (to prove dynamic content stays at the tail)."""

    def __init__(self, *, counter: bool = False, fail_type: bool = False) -> None:
        self.counter = counter
        self.fail_type = fail_type
        self.n = 0
        self.actions: list[tuple[str, object]] = []

    def _snap(self):
        self.n += 1
        extra = f'StaticText "tick {self.n}" @(10,10) 20x20\n' if self.counter else ""
        raw = extra + 'TextField "Search" @(196,300) 361x44\nButton "Go" @(196,400) 100x40\nButton "Other" @(196,500) 100x40\n'
        return render_snapshot(raw, bundle_id="com.apple.mobilesafari")

    def snapshot(self, *, filter_text: str = ""):
        return self._snap()

    def tap(self, ref: str):
        self.actions.append(("tap", ref))
        return self._snap()

    def type_text(self, ref, text, *, clear=False, submit=False):
        self.actions.append(("type", (ref, text)))
        if self.fail_type:
            raise BackendError("keyboard not focused")
        return self._snap()

    def swipe(self, direction):
        self.actions.append(("swipe", direction))
        return self._snap()

    def open_app(self, app):
        return self._snap()

    def back(self):
        return self._snap()

    def home(self):
        return self._snap()


def type_u(ref="@e1"):
    return {"tool": "type", "arguments": {"ref": ref, "text": "u"}}


class TestSingleCharTypingGuard(unittest.TestCase):
    def test_repeated_single_char_typing_breaks_with_clear_reason(self) -> None:
        backend = FakeBackend()
        policy = ScriptedPolicy([type_u()] * 10 + [{"tool": "done", "arguments": {"summary": "x"}}])
        result = run_episode(backend, "type hello", policy, max_consecutive_repeats=99, max_single_char_typing=4)
        self.assertTrue(result.loop_detected)
        self.assertFalse(result.completed)
        self.assertEqual(len(result.steps), 4)
        self.assertIn("single-character typing", result.summary)
        self.assertIn("'u'", result.summary)

    def test_different_refs_same_char_still_counts(self) -> None:
        policy = ScriptedPolicy([type_u("@e1"), type_u("@e2"), type_u("@e3"), type_u("@e1")])
        result = run_episode(FakeBackend(), "t", policy, max_consecutive_repeats=99, max_single_char_typing=4)
        self.assertTrue(result.loop_detected)

    def test_varied_chars_or_real_words_do_not_trigger(self) -> None:
        actions = [
            {"tool": "type", "arguments": {"ref": "@e1", "text": ch}} for ch in "abcd"
        ] + [
            {"tool": "type", "arguments": {"ref": "@e1", "text": "hello"}},
            {"tool": "done", "arguments": {"summary": "ok"}},
        ]
        result = run_episode(FakeBackend(), "t", ScriptedPolicy(actions), max_consecutive_repeats=99)
        self.assertTrue(result.completed)
        self.assertFalse(result.loop_detected)

    def test_digits_into_separate_fields_are_not_a_loop(self) -> None:
        actions = [{"tool": "type", "arguments": {"ref": f"@e{i}", "text": "0"}} for i in (1, 2, 3, 1, 2, 3)] + [
            {"tool": "done", "arguments": {"summary": "ok"}}]
        result = run_episode(FakeBackend(), "t", ScriptedPolicy(actions), max_consecutive_repeats=99)
        self.assertTrue(result.completed)

    def test_interleaved_action_resets_the_streak(self) -> None:
        actions = [type_u(), type_u(), type_u(), {"tool": "tap", "arguments": {"ref": "@e2"}}, type_u(), type_u(), type_u(),
                   {"tool": "done", "arguments": {"summary": "ok"}}]
        result = run_episode(FakeBackend(), "t", ScriptedPolicy(actions), max_consecutive_repeats=99, max_single_char_typing=4)
        self.assertTrue(result.completed)

    def test_threshold_is_configurable_and_zero_disables(self) -> None:
        policy = lambda: ScriptedPolicy([type_u()] * 6 + [{"tool": "done", "arguments": {"summary": "x"}}])
        r2 = run_episode(FakeBackend(), "t", policy(), max_consecutive_repeats=99, max_single_char_typing=2)
        self.assertEqual(len(r2.steps), 2)
        off = run_episode(FakeBackend(), "t", policy(), max_consecutive_repeats=99, max_single_char_typing=0)
        self.assertTrue(off.completed)

    def test_failed_type_attempts_count_toward_the_loop(self) -> None:
        backend = FakeBackend(fail_type=True)
        policy = ScriptedPolicy([type_u()] * 10)
        result = run_episode(backend, "t", policy, max_consecutive_repeats=99, max_single_char_typing=3)
        self.assertTrue(result.loop_detected)
        self.assertEqual(len(result.steps), 3)
        self.assertTrue(all(s.error for s in result.steps))


class TestRepeatedActionGuard(unittest.TestCase):
    def test_n_identical_actions_break(self) -> None:
        policy = ScriptedPolicy([{"tool": "tap", "arguments": {"ref": "@e2"}}] * 8)
        result = run_episode(FakeBackend(), "t", policy, max_consecutive_repeats=5)
        self.assertTrue(result.loop_detected)
        self.assertEqual(len(result.steps), 5)
        self.assertEqual(result.summary, "loop detected: repeated action")

    def test_identical_swipes_break(self) -> None:
        policy = ScriptedPolicy([{"tool": "swipe", "arguments": {"direction": "up"}}] * 8)
        result = run_episode(FakeBackend(), "t", policy, max_consecutive_repeats=3)
        self.assertTrue(result.loop_detected)
        self.assertEqual(len(result.steps), 3)


class RecordingPolicy:
    """Replays actions and records the history observations it was shown."""

    def __init__(self, actions):
        self.inner = ScriptedPolicy(actions)
        self.seen: list[list[str]] = []

    def __call__(self, task, snapshot, history):
        self.seen.append([s.error or s.observation for s in history])
        return self.inner(task, snapshot, history)


class TestRecoveryHint(unittest.TestCase):
    def test_hint_injected_once_then_break_if_ignored(self) -> None:
        policy = RecordingPolicy([type_u()] * 20)
        result = run_episode(FakeBackend(), "t", policy, max_consecutive_repeats=99,
                             max_single_char_typing=3, loop_recovery=True)
        self.assertTrue(result.loop_detected)
        self.assertEqual(len(result.steps), 6)  # 3 -> hint -> 3 more -> break
        self.assertIn("recovery hint ignored", result.summary)
        self.assertIn("single-character typing", result.summary)
        with_hint = [s for s in result.steps if "NOTE:" in s.observation]
        self.assertEqual(len(with_hint), 1, "hint must be injected exactly once")
        self.assertIs(with_hint[0], result.steps[2], "hint is appended to the newest observation only")
        self.assertIn("COMPLETE text", with_hint[0].observation)
        # The policy saw the hint on its very next call.
        self.assertIn("NOTE:", policy.seen[3][2])
        self.assertTrue(all("NOTE:" not in o for o in policy.seen[2]))

    def test_recovery_lets_a_corrected_policy_finish(self) -> None:
        actions = [type_u()] * 3 + [
            {"tool": "type", "arguments": {"ref": "@e1", "text": "hello"}},
            {"tool": "done", "arguments": {"summary": "typed hello"}},
        ]
        result = run_episode(FakeBackend(), "t", ScriptedPolicy(actions), max_consecutive_repeats=99,
                             max_single_char_typing=3, loop_recovery=True)
        self.assertTrue(result.completed)
        self.assertFalse(result.loop_detected)

    def test_repeated_identical_action_recovery(self) -> None:
        actions = [{"tool": "tap", "arguments": {"ref": "@e2"}}] * 3 + [{"tool": "swipe", "arguments": {"direction": "up"}},
                                                                         {"tool": "done", "arguments": {"summary": "ok"}}]
        result = run_episode(FakeBackend(), "t", ScriptedPolicy(actions), max_consecutive_repeats=3, loop_recovery=True)
        self.assertTrue(result.completed)
        self.assertIn(REPEAT_HINT, result.steps[2].observation)

        again = run_episode(FakeBackend(), "t", ScriptedPolicy([{"tool": "tap", "arguments": {"ref": "@e2"}}] * 10),
                            max_consecutive_repeats=3, loop_recovery=True)
        self.assertTrue(again.loop_detected)
        self.assertEqual(len(again.steps), 6)

    def test_hint_on_failed_step_goes_into_error_text(self) -> None:
        policy = RecordingPolicy([type_u()] * 10)
        result = run_episode(FakeBackend(fail_type=True), "t", policy, max_consecutive_repeats=99,
                             max_single_char_typing=3, loop_recovery=True)
        self.assertIn("NOTE:", result.steps[2].error)
        self.assertEqual(result.steps[2].observation, "")
        self.assertIn("keyboard not focused", result.steps[2].error)

    def test_off_by_default_and_env_switch(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(LOOP_RECOVERY_ENV, None)
            self.assertFalse(loop_recovery_default())
            result = run_episode(FakeBackend(), "t", ScriptedPolicy([type_u()] * 10), max_consecutive_repeats=99)
            self.assertEqual(len(result.steps), 4)
            self.assertTrue(all("NOTE:" not in s.observation for s in result.steps))
        with mock.patch.dict(os.environ, {LOOP_RECOVERY_ENV: "1"}):
            self.assertTrue(loop_recovery_default())
            result = run_episode(FakeBackend(), "t", ScriptedPolicy([type_u()] * 10), max_consecutive_repeats=99)
            self.assertEqual(len(result.steps), 8)


class TestPromptPrefixStable(unittest.TestCase):
    def _run(self, actions, **kw):
        policy = OpenAICompatPolicy("http://unused", "m")
        bodies: list[dict] = []
        scripted = ScriptedPolicy(actions)

        def fn(task, snap, history):
            bodies.append(json.loads(json.dumps(policy.build_request_body(task, snap, history))))
            return scripted(task, snap, history)

        result = run_episode(FakeBackend(counter=True), "set a timer", fn, **kw)
        return result, bodies

    def assert_prefix_stable(self, bodies):
        self.assertGreaterEqual(len(bodies), 3)
        dumps = [json.dumps(b["messages"], sort_keys=True) for b in bodies]
        for earlier, later in zip(dumps, dumps[1:]):
            self.assertTrue(later.startswith(earlier[:-1]), "turn N's messages must be a byte-identical prefix of turn N+1's")
        first = bodies[0]["messages"]
        for b in bodies:
            self.assertEqual(b["messages"][0], {"role": "system", "content": SYSTEM_PROMPT})
            self.assertEqual(b["messages"][1], first[1], "pinned task+initial-snapshot turn must never change")
            self.assertEqual(json.dumps(b["tools"], sort_keys=True), json.dumps(TOOL_SCHEMAS, sort_keys=True))
        for b in bodies:  # the screen ticks every step; nothing dynamic may leak into the static head
            self.assertNotIn("tick 2", json.dumps(b["messages"][:2]))

    def test_prefix_byte_identical_across_turns(self) -> None:
        actions = [{"tool": "tap", "arguments": {"ref": "@e2"}}, {"tool": "swipe", "arguments": {"direction": "up"}},
                   {"tool": "tap", "arguments": {"ref": "@e3"}}, {"tool": "done", "arguments": {"summary": "ok"}}]
        result, bodies = self._run(actions)
        self.assertTrue(result.completed)
        self.assert_prefix_stable(bodies)

    def test_prefix_stays_stable_through_a_recovery_hint(self) -> None:
        actions = [type_u()] * 3 + [{"tool": "type", "arguments": {"ref": "@e1", "text": "hello"}},
                                    {"tool": "done", "arguments": {"summary": "ok"}}]
        result, bodies = self._run(actions, max_consecutive_repeats=99, max_single_char_typing=3, loop_recovery=True)
        self.assertTrue(result.completed)
        self.assert_prefix_stable(bodies)
        self.assertIn("NOTE:", json.dumps(bodies[3]["messages"][-1]))


class TestCliFlags(unittest.TestCase):
    def test_flags_set_opt_in_env(self) -> None:
        from phoneref.cli import build_parser, _apply_fast_flags  # noqa: PLC0415

        with mock.patch.dict(os.environ, {}, clear=False):
            for k in ("PHONEREF_COMPACT_AX", "PHONEREF_LOOP_RECOVERY", "PHONEREF_THEN_ELEMENTS"):
                os.environ.pop(k, None)
            args = build_parser().parse_args(["run", "--task", "x"])
            _apply_fast_flags(args)
            self.assertNotIn("PHONEREF_COMPACT_AX", os.environ)  # off unless asked
            args = build_parser().parse_args(["run", "--task", "x", "--compact-ax", "--loop-recovery", "--then-elements", "off"])
            _apply_fast_flags(args)
            self.assertEqual(os.environ["PHONEREF_COMPACT_AX"], "1")
            self.assertEqual(os.environ["PHONEREF_LOOP_RECOVERY"], "1")
            self.assertEqual(os.environ["PHONEREF_THEN_ELEMENTS"], "off")


if __name__ == "__main__":
    unittest.main()
