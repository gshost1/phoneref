"""Streamable HTTP spec behaviour, time budget and safety gate of `phoneref mcp` (stdlib only)."""

from __future__ import annotations

import json
import time
import unittest
import urllib.error
import urllib.request

from phoneref.mcp_server import LATEST_PROTOCOL_VERSION, PhonerefMCPServer
from phoneref.runner import ScriptedPolicy
from phoneref.tree import render_snapshot

from tests.test_cli_mcp import FakePhoneBackend

TOKEN = "t0ken"


def _req(method, url, body=None, headers=None, token=TOKEN, raw=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    req.add_header("Accept", "application/json, text/event-stream")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, dict(resp.headers), resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read().decode()


def _rpc(url, method, params=None, req_id=1, headers=None):
    return _req("POST", url, {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}, headers)


def _tool(url, name, arguments):
    status, _, body = _rpc(url, "tools/call", {"name": name, "arguments": arguments})
    assert status == 200, (status, body)
    result = json.loads(body)["result"]
    payload = json.loads(result["content"][0]["text"])
    assert result["structuredContent"] == payload
    return result["isError"], payload


class _Base(unittest.TestCase):
    server_kwargs: dict = {}

    def make_policy(self, task):
        return ScriptedPolicy([{"tool": "done", "arguments": {"summary": "ok"}}])

    def make_backend(self):
        return FakePhoneBackend()

    def setUp(self):
        self.backend = self.make_backend()
        self.server = PhonerefMCPServer(
            host="127.0.0.1", port=0, token=TOKEN,
            backend_factory=lambda: self.backend, policy_factory=self.make_policy, **self.server_kwargs,
        ).start()
        self.url = f"http://127.0.0.1:{self.server.port}/mcp"

    def tearDown(self):
        self.server.shutdown()


class TestTransportSpec(_Base):
    def test_initialize_negotiates_version_and_mints_session(self):
        status, headers, body = _rpc(self.url, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                                              "clientInfo": {"name": "t", "version": "0"}})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["result"]["protocolVersion"], "2025-06-18")
        sid = headers.get("Mcp-Session-Id")
        self.assertTrue(sid and sid.isalnum())
        # Unknown version: server answers with the latest one it supports.
        _, _, body = _rpc(self.url, "initialize", {"protocolVersion": "1999-01-01"})
        self.assertEqual(json.loads(body)["result"]["protocolVersion"], LATEST_PROTOCOL_VERSION)

    def test_notification_and_client_response_get_202_no_body(self):
        status, _, body = _req("POST", self.url, {"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.assertEqual((status, body), (202, ""))
        status, _, body = _req("POST", self.url, {"jsonrpc": "2.0", "id": 9, "result": {}})
        self.assertEqual((status, body), (202, ""))

    def test_get_405_and_delete_session(self):
        status, headers, _ = _req("GET", self.url)
        self.assertEqual(status, 405)
        self.assertIn("POST", headers.get("Allow", ""))
        _, headers, _ = _rpc(self.url, "initialize", {"protocolVersion": LATEST_PROTOCOL_VERSION})
        sid = headers["Mcp-Session-Id"]
        status, _, _ = _rpc(self.url, "ping", headers={"Mcp-Session-Id": sid})
        self.assertEqual(status, 200)
        self.assertEqual(_req("DELETE", self.url, headers={"Mcp-Session-Id": sid})[0], 200)
        # Terminated session id MUST get 404 so the client re-initializes.
        self.assertEqual(_rpc(self.url, "ping", headers={"Mcp-Session-Id": sid})[0], 404)
        self.assertEqual(_req("DELETE", self.url)[0], 400)

    def test_origin_validation(self):
        self.assertEqual(_rpc(self.url, "ping", headers={"Origin": "https://evil.example"})[0], 403)
        self.assertEqual(_rpc(self.url, "ping", headers={"Origin": "http://localhost:3000"})[0], 200)
        self.assertEqual(_rpc(self.url, "ping")[0], 200)  # no Origin: server-to-server client

    def test_auth_401_with_www_authenticate(self):
        status, headers, _ = _req("POST", self.url, {"jsonrpc": "2.0", "id": 1, "method": "ping"}, token=None)
        self.assertEqual(status, 401)
        self.assertTrue(headers.get("WWW-Authenticate", "").startswith("Bearer"))
        self.assertEqual(_req("POST", self.url, {"jsonrpc": "2.0", "id": 1, "method": "ping"}, token="nope")[0], 401)

    def test_unsupported_protocol_header_and_discover(self):
        status, _, body = _rpc(self.url, "tools/list", headers={"MCP-Protocol-Version": "2026-07-28"})
        self.assertEqual(status, 400)
        err = json.loads(body)["error"]
        self.assertEqual(err["code"], -32022)
        self.assertIn(LATEST_PROTOCOL_VERSION, err["data"]["supported"])
        status, _, body = _rpc(self.url, "server/discover")
        self.assertEqual(json.loads(body)["error"]["code"], -32022)

    def test_sse_when_client_only_accepts_event_stream(self):
        status, headers, body = _rpc(self.url, "ping", headers={"Accept": "text/event-stream"})
        self.assertEqual(status, 200)
        self.assertTrue(headers["Content-Type"].startswith("text/event-stream"))
        data = [ln for ln in body.splitlines() if ln.startswith("data: ")][0][6:]
        self.assertEqual(json.loads(data), {"jsonrpc": "2.0", "id": 1, "result": {}})

    def test_jsonrpc_errors(self):
        status, _, body = _req("POST", self.url, raw=b"{not json")
        self.assertEqual((status, json.loads(body)["error"]["code"]), (400, -32700))
        _, _, body = _rpc(self.url, "nope/nope")
        self.assertEqual(json.loads(body)["error"]["code"], -32601)
        _, _, body = _req("POST", self.url, {"id": 1, "method": "ping"})  # missing jsonrpc
        self.assertEqual(json.loads(body)["error"]["code"], -32600)
        _, _, body = _rpc(self.url, "tools/call", {"name": "no_such_tool"})
        self.assertEqual(json.loads(body)["error"]["code"], -32602)
        self.assertEqual(_req("POST", self.url, raw=b"x", headers={"Content-Type": "text/plain"})[0], 415)


class TestKeepAlive(_Base):
    """Rejected requests must not leave their body on a reused connection (cloudflared pools them)."""

    def _conn_requests(self, reqs):
        import http.client

        conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=5)
        out = []
        try:
            for headers, body in reqs:
                conn.request("POST", "/mcp", body=body, headers={"Content-Type": "application/json", **headers})
                resp = conn.getresponse()
                out.append((resp.status, resp.read()))
        finally:
            conn.close()
        return out

    def test_body_drained_after_rejection(self):
        ping = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"})
        good = {"Authorization": f"Bearer {TOKEN}"}
        statuses = [s for s, _ in self._conn_requests([
            ({}, ping),                                        # 401, body must be drained
            ({**good, "Origin": "https://evil.example"}, ping),  # 403
            (good, ping),                                      # 200 on the same connection
        ])]
        self.assertEqual(statuses, [401, 403, 200])

    def test_chunked_body(self):
        import http.client

        conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=5)
        body = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}).encode()
        conn.request("POST", "/mcp", body=iter([body[:10], body[10:]]), encode_chunked=True,
                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}",
                              "Transfer-Encoding": "chunked"})
        resp = conn.getresponse()
        self.assertEqual((resp.status, json.loads(resp.read())["id"]), (200, 7))
        conn.request("POST", "/mcp", body=body, headers={"Content-Type": "application/json",
                                                        "Authorization": f"Bearer {TOKEN}"})
        self.assertEqual(conn.getresponse().status, 200)
        conn.close()

    def test_options_is_not_501(self):
        self.assertEqual(_req("OPTIONS", self.url)[0], 405)


class _SlowSwipes:
    def __init__(self, n, delay):
        self.n, self.delay, self.calls = n, delay, 0

    def __call__(self, task, snapshot, history):
        time.sleep(self.delay)
        self.calls += 1
        if self.calls <= self.n:
            return ("swipe", {"direction": "up" if self.calls % 2 else "down"})
        return ("done", {"summary": f"{self.n} swipes"})


class TestTimeBudget(_Base):
    server_kwargs = {"step_budget_s": 0.25}

    def make_policy(self, task):
        return _SlowSwipes(22, 0.05)

    def test_long_task_pauses_and_resumes(self):
        is_err, p = _tool(self.url, "iphone_do", {"task": "long", "max_steps": 30})
        self.assertFalse(is_err)
        self.assertEqual(p["status"], "running")
        self.assertGreater(p["total_steps"], 0)
        sid, seen, calls = p["session_id"], p["total_steps"], 1
        # Reply is not valid while running.
        is_err, err = _tool(self.url, "iphone_reply", {"session_id": sid, "reply": "x"})
        self.assertTrue(is_err)
        self.assertIn("iphone_status", err["error"])
        while p["status"] == "running":
            is_err, p = _tool(self.url, "iphone_status", {"session_id": sid})
            self.assertFalse(is_err)
            self.assertEqual(len(p["steps"]), p["total_steps"] - seen)  # only new steps
            self.assertGreater(p["total_steps"], seen)  # every call makes progress
            seen, calls = p["total_steps"], calls + 1
            self.assertLess(calls, 30)
        self.assertEqual(p["status"], "completed")
        self.assertEqual(p["total_steps"], 23)
        self.assertGreater(calls, 2)
        # Status on a finished session just reports it.
        _, again = _tool(self.url, "iphone_status", {"session_id": sid})
        self.assertEqual((again["status"], again["steps"]), ("completed", []))

    def test_max_steps_is_capped(self):
        self.server.step_budget_s = 0
        self.server.max_steps_cap = 5
        _, p = _tool(self.url, "iphone_do", {"task": "long", "max_steps": 1000})
        self.assertEqual(p["max_steps"], 5)
        self.assertEqual((p["status"], p["total_steps"]), ("failed", 5))
        self.assertEqual(p["summary"], "max steps exceeded")


class _DeleteScreenBackend(FakePhoneBackend):
    def _snap(self):
        raw = 'Button "Delete Note" @(196,200) 361x51\nButton "Back" @(196,300) 361x51\n'
        return render_snapshot(raw, bundle_id="com.apple.mobilenotes", screen="Note")


class TestSafetyGate(_Base):
    def make_backend(self):
        return _DeleteScreenBackend()

    def make_policy(self, task):
        return ScriptedPolicy([
            {"tool": "tap", "arguments": {"ref": "@e2"}},  # Back: benign, not gated
            {"tool": "tap", "arguments": {"ref": "@e1"}},  # Delete Note: gated
            {"tool": "done", "arguments": {"summary": "finished"}},
        ])

    def _taps(self):
        return [a for a in self.backend.actions if a[0] == "tap"]

    def test_destructive_tap_needs_yes(self):
        _, p = _tool(self.url, "iphone_do", {"task": "delete the note"})
        self.assertEqual(p["status"], "waiting_for_user")
        self.assertTrue(p["confirmation"])
        self.assertIn("Delete Note", p["question"])
        self.assertEqual(self._taps(), [("tap", "@e2")])  # delete not executed yet
        self.assertTrue(p["confirmation_id"])
        _, p = _tool(self.url, "iphone_reply", {"session_id": p["session_id"], "confirm": True,
                                                "confirmation_id": p["confirmation_id"]})
        self.assertEqual(p["status"], "completed")
        self.assertEqual(self._taps(), [("tap", "@e2"), ("tap", "@e1")])

    def test_declined_destructive_tap_is_skipped(self):
        _, p = _tool(self.url, "iphone_do", {"task": "delete the note"})
        _, p = _tool(self.url, "iphone_reply", {"session_id": p["session_id"], "reply": "no, keep it"})
        self.assertEqual(p["status"], "completed")
        self.assertEqual(self._taps(), [("tap", "@e2")])

    def test_gate_can_be_disabled(self):
        self.server.confirm_destructive = False
        _, p = _tool(self.url, "iphone_do", {"task": "delete the note"})
        self.assertEqual(p["status"], "completed")
        self.assertIn(("tap", "@e1"), self._taps())


if __name__ == "__main__":
    unittest.main()
