"""Single source of truth for phoneref model prompts, multi-turn messages, and OpenAI-compatible policy.

Shared by:
- `phoneref/generator.py` (Halo / Inkling-2-Mini SFT JSONL export)
- `phoneref/eval_runner.py` (3-seed eval & baseline runs)
- `phoneref/mcp_server.py` (`phoneref mcp --policy openai`)
"""

from __future__ import annotations

import json
import os
from typing import Any, Sequence
import urllib.error
import urllib.request

from phoneref.runner import StepRecord
from phoneref.schema import TOOL_NAMES, TOOL_SCHEMAS, validate_tool_call
from phoneref.tree import Snapshot

SYSTEM_PROMPT = (
    "You control an iPhone using a compact @eN-ref accessibility tree and 9 tools: "
    "snapshot, tap, type, swipe, open_app, back, home, ask_user, done.\n"
    "Rules:\n"
    "1. Only use @eN refs present in the latest observation. Scroll with swipe(up/down) if an item is off-screen.\n"
    "2. Never guess or fabricate values (codes, dates, times, rooms, emails, phone numbers). Read the relevant app first.\n"
    "3. Call ask_user before deleting data, sending an external/sensitive email, or when a recipient is ambiguous. "
    "Do NOT call ask_user for clear, non-destructive tasks.\n"
    "4. If the user replies No or cancels, do not mutate anything — call done() explaining it was cancelled.\n"
    "5. When finished, call done(summary) with a concrete summary (or the requested answer)."
)

# Inkling 2's chat template always renders a "Thinking effort level" system line (default 0.9).
# SFT rows carry no thinking, so training and serving both pin the level to "none".
# Halo reads it per row via `reasoning_effort_field`; servers get it via `chat_template_kwargs`.
REASONING_EFFORT = "none"


def format_user_turn(task: str, initial_snapshot_text: str) -> str:
    return f"Task: {task.strip()}\n\n{initial_snapshot_text.strip()}"


def format_assistant_tool_call(step_index: int, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Standard OpenAI/HF/Halo assistant tool-call message (JSON-string arguments)."""
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": f"call_{step_index}",
                "type": "function",
                "function": {
                    "name": tool,
                    "arguments": json.dumps(arguments, ensure_ascii=False, sort_keys=True),
                },
            }
        ],
    }


def format_tool_result(step_index: int, tool: str, observation: str) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": f"call_{step_index}",
        "name": tool,
        "content": observation,
    }


def build_inference_messages(
    task: str,
    initial_snapshot_text: str,
    history: Sequence[StepRecord],
) -> list[dict[str, Any]]:
    """Build exact multi-turn messages for inference — identical to SFT training prefixes."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": format_user_turn(task, initial_snapshot_text)},
    ]
    for idx, rec in enumerate(history, start=1):
        messages.append(format_assistant_tool_call(idx, rec.tool, rec.arguments))
        obs = rec.observation if not rec.error else f"ERROR: {rec.error}"
        messages.append(format_tool_result(idx, rec.tool, obs))
    return messages


def build_sft_messages(
    task: str,
    initial_snapshot_text: str,
    steps: Sequence[StepRecord],
) -> list[dict[str, Any]]:
    """Build complete multi-turn SFT messages ending on the final assistant tool call (`done`)."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": format_user_turn(task, initial_snapshot_text)},
    ]
    total = len(steps)
    for idx, rec in enumerate(steps, start=1):
        messages.append(format_assistant_tool_call(idx, rec.tool, rec.arguments))
        if idx < total:
            obs = rec.observation if not rec.error else f"ERROR: {rec.error}"
            messages.append(format_tool_result(idx, rec.tool, obs))
    return messages


def parse_raw_inkling_call(text: str) -> tuple[str, dict[str, Any]] | None:
    """Parse a tool call left in `content` by a server without an Inkling tool parser.

    Inkling 2 writes `<|message_model|>NAME<|content_invoke_tool_json|>{"name":NAME,"args":{...}}<|end_message|>`;
    with special tokens skipped it arrives as `NAME{"name":NAME,"args":{...}}`. Returns the first call naming
    one of our tools, or None (plain text such as `{"name": "Alice"}` is not a call).
    """
    decoder = json.JSONDecoder()
    idx = text.find('{"name"')
    while idx != -1:
        try:
            obj, _ = decoder.raw_decode(text, idx)
        except ValueError:
            obj = None
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and obj["name"].strip() in TOOL_NAMES:
            args = obj.get("args", obj.get("arguments", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except ValueError:
                    args = None
            if isinstance(args, dict):
                return obj["name"].strip(), args
        idx = text.find('{"name"', idx + 1)
    return None


def parse_tool_call_response(payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Extract and validate `(tool_name, arguments)` from an OpenAI chat-completions JSON response."""
    choices = payload.get("choices") or []
    if not choices:
        raise ValueError("Empty choices in chat completion response")
    if choices[0].get("finish_reason") == "length":
        raise ValueError("Model output hit the token limit before finishing a tool call")
    msg = choices[0].get("message") or {}
    tool_calls = msg.get("tool_calls") or []
    if tool_calls:
        fn = tool_calls[0].get("function") or {}
        name = str(fn.get("name", "")).strip()
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            args = json.loads(raw_args) if raw_args.strip() else {}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        return name, validate_tool_call(name, args)
    content = str(msg.get("content") or "").strip()
    raw = parse_raw_inkling_call(content) if content else None
    if raw is not None:
        return raw[0], validate_tool_call(raw[0], raw[1])
    # Fallback: if model responded with plain text instead of a tool call, treat as done()
    if content:
        return "done", {"summary": content[:500]}
    raise ValueError("Model returned neither tool_calls nor content")


class OpenAICompatPolicy:
    """Multi-turn OpenAI-compatible policy using the exact SFT conversation format."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.0,
        timeout: float = 60.0,
        seed: int | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.timeout = timeout
        self.seed = seed
        self.reasoning_effort = reasoning_effort
        self._initial_snapshot_by_task: dict[str, str] = {}

    def set_seed(self, seed: int | None) -> None:
        self.seed = seed

    def reset(self) -> None:
        self._initial_snapshot_by_task.clear()

    def build_request_body(
        self,
        task: str,
        snapshot: Snapshot,
        history: Sequence[StepRecord],
    ) -> dict[str, Any]:
        if not history or task not in self._initial_snapshot_by_task:
            self._initial_snapshot_by_task[task] = snapshot.text
        init_text = self._initial_snapshot_by_task[task]
        messages = build_inference_messages(task, init_text, history)
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": TOOL_SCHEMAS,
            "tool_choice": "auto",
            "temperature": self.temperature,
        }
        if self.seed is not None:
            body["seed"] = self.seed
        if self.reasoning_effort:
            # vLLM/SGLang forward this to the chat template; must match the SFT rows.
            body["chat_template_kwargs"] = {"reasoning_effort": self.reasoning_effort}
        return body

    def __call__(
        self,
        task: str,
        snapshot: Snapshot,
        history: list[StepRecord],
    ) -> tuple[str, dict[str, Any]]:
        body = self.build_request_body(task, snapshot, history)
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self.api_key_env, "") if self.api_key_env else ""
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
            payload = json.loads(resp.read().decode("utf-8"))
        return parse_tool_call_response(payload)
