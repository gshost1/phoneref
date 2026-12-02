"""Tests verifying 100% train/serve prompt & tree-header parity via phoneref.chat."""

from __future__ import annotations

import json
import unittest

from phoneref.chat import (
    OpenAICompatPolicy,
    SYSTEM_PROMPT,
    build_inference_messages,
    build_sft_messages,
    parse_tool_call_response,
)
from phoneref.runner import StepRecord
from phoneref.schema import TOOL_SCHEMAS
from phoneref.sim.simulator import iPhoneSimulator
from phoneref.tree import render_snapshot


class TestChatParity(unittest.TestCase):
    def test_sft_and_inference_messages_match_prefix_for_prefix(self) -> None:
        init_snap = 'app: Home\n@e1 Icon "Messages"'
        steps = [
            StepRecord(
                step=1,
                tool="ask_user",
                arguments={"question": "Which Jordan: Jordan Chen or Jordan Patel?"},
                observation="USER_REPLY: Jordan Chen",
                asked_user=True,
                question="Which Jordan: Jordan Chen or Jordan Patel?",
            ),
            StepRecord(
                step=2,
                tool="open_app",
                arguments={"app": "Messages"},
                observation='app: Messages\n@e1 Button "Compose"',
            ),
            StepRecord(
                step=3,
                tool="done",
                arguments={"summary": "Messaged Jordan Chen."},
                observation="DONE: Messaged Jordan Chen.",
            ),
        ]
        sft = build_sft_messages("Text Jordan that I am late.", init_snap, steps)
        # Prefix before step 2 must equal inference messages with history=[step1]
        inf_before_2 = build_inference_messages("Text Jordan that I am late.", init_snap, steps[:1])
        self.assertEqual(sft[: len(inf_before_2)], inf_before_2)
        # Prefix before step 3 must equal inference messages with history=[step1, step2]
        inf_before_3 = build_inference_messages("Text Jordan that I am late.", init_snap, steps[:2])
        self.assertEqual(sft[: len(inf_before_3)], inf_before_3)
        # Verify tool arguments are JSON strings (OpenAI / HF / Halo format)
        tc = sft[2]["tool_calls"][0]["function"]
        self.assertIsInstance(tc["arguments"], str)
        self.assertEqual(json.loads(tc["arguments"]), steps[0].arguments)
        # Verify ask_user reply is preserved in tool message
        self.assertEqual(sft[3]["role"], "tool")
        self.assertEqual(sft[3]["content"], "USER_REPLY: Jordan Chen")

    def test_openai_compat_policy_uses_tools_and_multi_turn_history(self) -> None:
        sim = iPhoneSimulator()
        snap = sim.snapshot()
        policy = OpenAICompatPolicy("https://example.invalid/v1", "inkling-2-mini", seed=101)
        hist = [
            StepRecord(
                step=1,
                tool="ask_user",
                arguments={"question": "Which contact?"},
                observation="USER_REPLY: Maya Lin",
                asked_user=True,
            )
        ]
        body = policy.build_request_body("Message Maya", snap, hist)
        self.assertEqual(body["tools"], TOOL_SCHEMAS)
        self.assertEqual(body["messages"][0]["content"], SYSTEM_PROMPT)
        self.assertEqual(body["seed"], 101)
        self.assertEqual(body["messages"][-1]["content"], "USER_REPLY: Maya Lin")

    def test_parse_tool_call_response(self) -> None:
        payload = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "tap", "arguments": '{"ref": "@e2"}'},
                            }
                        ],
                    }
                }
            ]
        }
        self.assertEqual(parse_tool_call_response(payload), ("tap", {"ref": "@e2"}))

    def test_simulator_and_real_ios_header_parity(self) -> None:
        sim = iPhoneSimulator()
        sim_snap = sim.open_app("Settings")
        real_snap = render_snapshot(
            'Switch "Airplane Mode" value="0" @(196,518) 361x51',
            bundle_id="com.apple.Preferences",
        )
        self.assertEqual(sim_snap.text.splitlines()[0], "app: Settings")
        self.assertEqual(real_snap.text.splitlines()[0], "app: Settings")
        self.assertNotIn("screen:", sim_snap.text)
        self.assertNotIn("scroll:", sim_snap.text)


if __name__ == "__main__":
    unittest.main()


def test_parse_raw_inkling_call_from_content():
    from phoneref.chat import parse_tool_call_response

    for content in (
        'tap{"name":"tap","args":{"ref":"@e3"}}',
        '<|message_model|>tap<|content_invoke_tool_json|>{"name":"tap","args":{"ref":"@e3"}}<|end_message|>',
    ):
        payload = {"choices": [{"message": {"role": "assistant", "content": content}}]}
        assert parse_tool_call_response(payload) == ("tap", {"ref": "@e3"})


def test_reasoning_effort_sent_as_chat_template_kwargs():
    from phoneref.chat import OpenAICompatPolicy

    from phoneref.tree import Snapshot

    snap = Snapshot(bundle_id="com.apple.springboard", screen="home", elements=[], text="app: Home")
    body = OpenAICompatPolicy("http://x/v1", "m", reasoning_effort="none").build_request_body("t", snap, [])
    assert body["chat_template_kwargs"] == {"reasoning_effort": "none"}
    body = OpenAICompatPolicy("http://x/v1", "m").build_request_body("t", snap, [])
    assert "chat_template_kwargs" not in body


def test_raw_parser_ignores_non_tool_json_and_bad_args():
    from phoneref.chat import parse_raw_inkling_call, parse_tool_call_response

    assert parse_raw_inkling_call('Contact found: {"name": "Alice", "phone": "555"}') is None
    assert parse_raw_inkling_call('tap{"name":"tap","args":"{bad"}') is None
    payload = {"choices": [{"message": {"content": 'Contact found: {"name": "Alice"}'}}]}
    assert parse_tool_call_response(payload)[0] == "done"


def test_truncated_output_is_an_error_not_done():
    import pytest

    from phoneref.chat import parse_tool_call_response

    payload = {"choices": [{"finish_reason": "length", "message": {"content": 'type{"name":"type","args":{"te'}}]}
    with pytest.raises(ValueError):
        parse_tool_call_response(payload)
