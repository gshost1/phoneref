"""Unit tests for runner, MCP server, and CLI (stdlib unittest only)."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import urllib.error
import urllib.request

from phoneref.backend import PhoneBackend
from phoneref.cli import main
from phoneref.mcp_server import PhonerefMCPServer
from phoneref.runner import ScriptedPolicy, run_episode, write_trace_jsonl
from phoneref.schema import TOOL_SCHEMAS
from phoneref.tree import render_snapshot


class FakePhoneBackend(PhoneBackend):
    """Tiny in-memory backend with a stable 2-element screen."""

    def __init__(self, screen: str = "Home") -> None:
        self.screen = screen
        self.actions: list[tuple[str, object]] = []

    def _snap(self):
        raw = (
            'Button "Settings" id="com.apple.settings" @(196,200) 361x51\n'
            'TextField "Search" @(196,300) 361x44\n'
            'StaticText "Hello" @(100,400) 100x20\n'
        )
        return render_snapshot(raw, bundle_id="com.apple.springboard", screen=self.screen)

    def snapshot(self, *, filter_text: str = ""):
        self.actions.append(("snapshot", filter_text))
        return self._snap()

    def tap(self, ref: str):
        self.actions.append(("tap", ref))
        self._snap().get(ref)  # validate ref
        return self._snap()

    def type_text(self, ref: str, text: str, *, clear: bool = False, submit: bool = False):
        self.actions.append(("type", (ref, text, clear, submit)))
        return self._snap()

    def swipe(self, direction: str):
        self.actions.append(("swipe", direction))
        return self._snap()

    def open_app(self, app: str):
        self.actions.append(("open_app", app))
        self.screen = app
        return self._snap()

    def back(self):
        self.actions.append(("back", None))
        return self._snap()

    def home(self):
        self.actions.append(("home", None))
        self.screen = "Home"
        return self._snap()


class TestRunner(unittest.TestCase):
    def test_scripted_completion(self):
        backend = FakePhoneBackend()
        policy = ScriptedPolicy([
            {"tool": "tap", "arguments": {"ref": "@e1"}},
            {"tool": "done", "arguments": {"summary": "tapped settings"}},
        ])
        result = run_episode(backend, "open settings", policy)
        self.assertTrue(result.completed)
        self.assertEqual(result.summary, "tapped settings")
        self.assertFalse(result.loop_detected)
        self.assertFalse(result.waiting_for_user)
        self.assertEqual(len(result.steps), 2)
        self.assertEqual(result.steps[0].tool, "tap")
        self.assertEqual(result.steps[1].tool, "done")

    def test_ask_user_with_reply_fn(self):
        backend = FakePhoneBackend()
        policy = ScriptedPolicy([
            {"tool": "ask_user", "arguments": {"question": "Which one?"}},
            {"tool": "done", "arguments": {"summary": "did it"}},
        ])
        result = run_episode(
            backend, "task", policy, user_reply_fn=lambda q: "the first one"
        )
        self.assertTrue(result.completed)
        self.assertEqual(result.steps[0].asked_user, True)
        self.assertEqual(result.steps[0].question, "Which one?")
        self.assertIn("the first one", result.steps[0].observation)

    def test_ask_user_waiting_without_reply_fn(self):
        backend = FakePhoneBackend()
        policy = ScriptedPolicy([
            {"tool": "ask_user", "arguments": {"question": "Which one?"}},
            {"tool": "done", "arguments": {"summary": "did it"}},
        ])
        result = run_episode(backend, "task", policy)
        self.assertFalse(result.completed)
        self.assertTrue(result.waiting_for_user)
        self.assertEqual(result.pending_question, "Which one?")

    def test_loop_detection(self):
        backend = FakePhoneBackend()
        policy = ScriptedPolicy([
            {"tool": "tap", "arguments": {"ref": "@e1"}},
            {"tool": "tap", "arguments": {"ref": "@e1"}},
            {"tool": "tap", "arguments": {"ref": "@e1"}},
            {"tool": "tap", "arguments": {"ref": "@e1"}},
            {"tool": "done", "arguments": {"summary": "should not reach"}},
        ])
        result = run_episode(backend, "loop", policy, max_consecutive_repeats=3)
        self.assertTrue(result.loop_detected)
        self.assertFalse(result.completed)
        self.assertEqual(len(result.steps), 3)

    def test_trace_jsonl(self):
        backend = FakePhoneBackend()
        policy = ScriptedPolicy([
            {"tool": "tap", "arguments": {"ref": "@e1"}},
            {"tool": "done", "arguments": {"summary": "ok"}},
        ])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "trace.jsonl"
            result = run_episode(backend, "trace me", policy, record_path=path)
            self.assertTrue(path.exists())
            lines = path.read_text().strip().splitlines()
            self.assertEqual(len(lines), 3)
            meta = json.loads(lines[0])
            self.assertEqual(meta["type"], "metadata")
            self.assertEqual(meta["task"], "trace me")
            self.assertTrue(meta["completed"])
            first = json.loads(lines[1])
            self.assertEqual(first["type"], "step")
            self.assertEqual(first["tool"], "tap")
            self.assertEqual(first["arguments"], {"ref": "@e1"})
            # write_trace_jsonl also works standalone.
            path2 = Path(td) / "t2.jsonl"
            write_trace_jsonl(path2, result)
            self.assertEqual(len(path2.read_text().strip().splitlines()), 3)


def _http(method, url, body=None, token=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    if token is not None:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            raw = resp.read().decode()
            return resp.status, json.loads(raw) if raw else None
    except urllib.error.HTTPError as e:
        raw = e.read().decode()
        try:
            parsed = json.loads(raw) if raw else None
        except Exception:
            parsed = raw
        return e.code, parsed


def _rpc(url, method, params=None, req_id=1, token=None):
    status, body = _http("POST", url, {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}, token=token)
    return status, body


def _call_tool(url, name, arguments, token=None, req_id=2):
    status, body = _rpc(url, "tools/call", {"name": name, "arguments": arguments}, req_id=req_id, token=token)
    assert status == 200, (status, body)
    result = body["result"]
    text = result["content"][0]["text"]
    return json.loads(text)


class TestMCP(unittest.TestCase):
    def setUp(self):
        self.backend = FakePhoneBackend()
        self.server = PhonerefMCPServer(
            host="127.0.0.1",
            port=0,
            token="secret-token",
            backend_factory=lambda: self.backend,
            policy_factory=lambda task: ScriptedPolicy([
                {"tool": "ask_user", "arguments": {"question": "Confirm?"}},
                {"tool": "tap", "arguments": {"ref": "@e1"}},
                {"tool": "done", "arguments": {"summary": "finished"}},
            ]),
        )
        self.server.start()
        self.base = f"http://127.0.0.1:{self.server.port}"
        self.url = f"{self.base}/mcp"

    def tearDown(self):
        self.server.shutdown()

    def test_health(self):
        status, body = _http("GET", f"{self.base}/health")
        self.assertEqual(status, 200)
        self.assertEqual(body, {"status": "ok"})

    def test_401_missing_and_bad_token(self):
        status, _ = _rpc(self.url, "initialize", {}, token=None)
        self.assertEqual(status, 401)
        status, _ = _rpc(self.url, "initialize", {}, token="wrong")
        self.assertEqual(status, 401)
        status, body = _rpc(self.url, "initialize", {}, token="secret-token")
        self.assertEqual(status, 200)
        self.assertIn("result", body)

    def test_initialize_and_tools_list(self):
        _, body = _rpc(self.url, "initialize", {"protocolVersion": "2024-11-05"}, token="secret-token")
        self.assertEqual(body["result"]["serverInfo"]["name"], "phoneref")
        _, body = _rpc(self.url, "tools/list", {}, token="secret-token")
        names = [t["name"] for t in body["result"]["tools"]]
        self.assertEqual(names, ["iphone_do", "iphone_reply", "iphone_status", "iphone_cancel"])

    def test_do_waiting_reply_completed(self):
        payload = _call_tool(self.url, "iphone_do", {"task": "do thing", "max_steps": 10}, token="secret-token")
        self.assertEqual(payload["status"], "waiting_for_user")
        self.assertEqual(payload["question"], "Confirm?")
        sid = payload["session_id"]
        self.assertTrue(sid)
        payload2 = _call_tool(self.url, "iphone_reply", {"session_id": sid, "reply": "yes"}, token="secret-token")
        self.assertEqual(payload2["status"], "completed")
        self.assertEqual(payload2["summary"], "finished")
        self.assertEqual(payload2["session_id"], sid)
        self.assertGreaterEqual(payload2["total_steps"], 3)
        self.assertEqual([s["tool"] for s in payload2["steps"]], ["tap", "done"])  # only this call's steps

    def test_cancel(self):
        payload = _call_tool(self.url, "iphone_do", {"task": "do thing"}, token="secret-token")
        sid = payload["session_id"]
        cancelled = _call_tool(self.url, "iphone_cancel", {"session_id": sid}, token="secret-token")
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertEqual(cancelled["session_id"], sid)
        # Reply after cancel must fail (tool error the model can see).
        status, body = _rpc(self.url, "tools/call", {"name": "iphone_reply", "arguments": {"session_id": sid, "reply": "yes"}}, token="secret-token")
        self.assertEqual(status, 200)
        self.assertTrue(body["result"]["isError"])
        self.assertIn("cancelled", body["result"]["content"][0]["text"])


class _FakeOpenAICompatPolicy:
    """Mocked OpenAICompatPolicy: ask_user first, then done."""

    def __init__(self, *args, **kwargs):
        self.calls = 0
        self.args = args
        self.kwargs = kwargs

    def __call__(self, task, snapshot, history):
        self.calls += 1
        if self.calls == 1:
            return ("ask_user", {"question": "Confirm?"})
        return ("done", {"summary": "finished"})


class TestMCPOpenAIPolicy(unittest.TestCase):
    def setUp(self):
        self.backend = FakePhoneBackend()
        self.server = PhonerefMCPServer(
            host="127.0.0.1",
            port=0,
            token="secret-token",
            backend_factory=lambda: self.backend,
            policy_factory=lambda task: _FakeOpenAICompatPolicy("https://example.invalid/v1", "mock-model"),
        )
        self.server.start()
        self.base = f"http://127.0.0.1:{self.server.port}"
        self.url = f"{self.base}/mcp"

    def tearDown(self):
        self.server.shutdown()

    def test_mocked_openai_policy_ask_then_done_over_mcp(self):
        payload = _call_tool(self.url, "iphone_do", {"task": "do thing", "max_steps": 10}, token="secret-token")
        self.assertEqual(payload["status"], "waiting_for_user")
        self.assertEqual(payload["question"], "Confirm?")
        sid = payload["session_id"]
        payload2 = _call_tool(self.url, "iphone_reply", {"session_id": sid, "reply": "yes"}, token="secret-token")
        self.assertEqual(payload2["status"], "completed")
        self.assertEqual(payload2["summary"], "finished")

    def test_cli_mcp_openai_policy_wiring(self):
        from phoneref.cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["mcp", "--policy", "openai", "--base-url", "https://example.invalid/v1", "--model", "mock", "--api-key-env", "MY_KEY"])
        self.assertEqual(args.policy, "openai")
        self.assertEqual(args.model, "mock")
        captured = {}

        class FakeServer:
            def __init__(self, **kwargs):
                captured.update(kwargs)
                self.host = "127.0.0.1"
                self.port = 9999

            def serve_forever(self):
                pass

        with mock.patch("phoneref.mcp_server.PhonerefMCPServer", FakeServer), mock.patch("phoneref.chat.OpenAICompatPolicy", _FakeOpenAICompatPolicy), \
                mock.patch.dict("os.environ", {"PHONEREF_MCP_TOKEN": "x" * 32}):
            code = main(["mcp", "--policy", "openai", "--base-url", "https://example.invalid/v1", "--model", "mock", "--api-key-env", "MY_KEY"])
        self.assertEqual(code, 0)
        self.assertIn("policy_factory", captured)
        policy = captured["policy_factory"]("task")
        self.assertIsInstance(policy, _FakeOpenAICompatPolicy)
        # ask_user then done sequence
        snap = self.backend.snapshot()
        self.assertEqual(policy("task", snap, [])[0], "ask_user")
        self.assertEqual(policy("task", snap, [])[0], "done")

    def test_cli_mcp_dummy_policy_default(self):
        from phoneref.cli import build_parser
        args = build_parser().parse_args(["mcp"])
        self.assertEqual(args.policy, "dummy")


class TestCLI(unittest.TestCase):
    def test_schema(self):
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            code = main(["schema"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(len(data), 9)
        self.assertEqual(data, TOOL_SCHEMAS)
        names = [t["function"]["name"] for t in data]
        self.assertEqual(names, ["snapshot", "tap", "type", "swipe", "open_app", "back", "home", "ask_user", "done"])

    def test_schema_pretty(self):
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            code = main(["schema", "--pretty"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(buf.getvalue()), TOOL_SCHEMAS)

    def test_run_with_patched_backend_and_script(self):
        backend = FakePhoneBackend()
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "script.json"
            script.write_text(json.dumps([
                {"tool": "tap", "arguments": {"ref": "@e1"}},
                {"tool": "done", "arguments": {"summary": "ran"}},
            ]))
            buf = io.StringIO()
            with mock.patch("phoneref.cli._make_backend", return_value=backend), mock.patch("sys.stdout", buf):
                code = main(["run", "--backend", "sim", "--task", "hello", "--script", str(script)])
            self.assertEqual(code, 0)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["task"], "hello")
            self.assertTrue(out["completed"])
            self.assertEqual(out["summary"], "ran")
            self.assertEqual(len(out["steps"]), 2)

    def test_run_dry_no_script(self):
        backend = FakePhoneBackend()
        buf = io.StringIO()
        with mock.patch("phoneref.cli._make_backend", return_value=backend), mock.patch("sys.stdout", buf):
            code = main(["run", "--backend", "sim", "--task", "just look"])
        self.assertEqual(code, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out["completed"])

    def test_snapshot_patched(self):
        backend = FakePhoneBackend()
        buf = io.StringIO()
        with mock.patch("phoneref.cli._make_backend", return_value=backend), mock.patch("sys.stdout", buf):
            code = main(["snapshot", "--backend", "sim"])
        self.assertEqual(code, 0)
        self.assertIn("@e1", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
