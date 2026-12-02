"""Regression tests for the remote-readiness review of `phoneref mcp` (one class per finding, #1-#15)."""

from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from phoneref.mcp_server import PhonerefMCPServer, SafetyGate
from phoneref.runner import PolicyTransportError, ScriptedPolicy
from phoneref.tree import render_snapshot

from tests.test_cli_mcp import FakePhoneBackend
from tests.test_mcp_transport import _req, _rpc, _tool

TOKEN = "k" * 40
ROOT = Path(__file__).resolve().parents[1]


def _raw(port, data: bytes, wait=3.0) -> bytes:
    """Send raw bytes, return whatever the server answers within `wait` (b'' if it closed silently)."""
    s = socket.create_connection(("127.0.0.1", port))
    s.settimeout(wait)
    try:
        try:
            s.sendall(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # server answered and closed before reading everything: expected for rejected bodies
        out = b""
        while True:
            chunk = s.recv(65536)
            if not chunk:
                return out
            out += chunk
            if b"\r\n\r\n" in out:
                head, _, body = out.partition(b"\r\n\r\n")
                n = [int(l.split(b":")[1]) for l in head.split(b"\r\n") if l.lower().startswith(b"content-length")]
                if n and len(body) >= n[0]:
                    return out
    except socket.timeout:
        return out or b"<timeout>"
    except ConnectionResetError:
        return out
    finally:
        s.close()


def _status(resp: bytes) -> int:
    return int(resp.split(b" ", 2)[1]) if resp.startswith(b"HTTP/") else -1


class _Screen(FakePhoneBackend):
    """Backend whose screen (raw element lines) tests can change between calls."""

    def __init__(self, raw: str, bundle="com.apple.mobilenotes", screen="Note"):
        super().__init__(screen)
        self.raw, self.bundle = raw, bundle
        self.closed = 0

    def _snap(self):
        return render_snapshot(self.raw, bundle_id=self.bundle, screen=self.screen)

    def close(self):
        self.closed += 1


class _Base(unittest.TestCase):
    server_kwargs: dict = {}
    actions: list = [{"tool": "done", "arguments": {"summary": "ok"}}]

    def make_backend(self):
        return FakePhoneBackend()

    def make_policy(self, task):
        return ScriptedPolicy(list(self.actions))

    def setUp(self):
        self.backend = self.make_backend()
        kw = dict(host="127.0.0.1", port=0, token=TOKEN, backend_factory=lambda: self.backend,
                  policy_factory=self.make_policy)
        kw.update(self.server_kwargs)
        self.server = PhonerefMCPServer(**kw).start()
        self.url = f"http://127.0.0.1:{self.server.port}/mcp"

    def tearDown(self):
        self.server.shutdown()

    def call(self, name, args):
        status, _, body = _req("POST", self.url, {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                                  "params": {"name": name, "arguments": args}}, token=TOKEN)
        self.assertEqual(status, 200, body)
        result = json.loads(body)["result"]
        return result["isError"], result["structuredContent"]

    def taps(self):
        return [a for a in self.backend.actions if a[0] == "tap"]


# --- #1 body read before auth / chunked DoS ------------------------------------------------
class TestBodyLimits(_Base):
    def _post(self, headers: str, body: bytes, auth=True):
        h = f"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{self.server.port}\r\nContent-Type: application/json\r\n"
        if auth:
            h += f"Authorization: Bearer {TOKEN}\r\n"
        return _raw(self.server.port, (h + headers + "\r\n").encode() + body)

    def test_negative_chunk_unauthenticated_is_rejected_at_once(self):
        t = time.monotonic()
        resp = self._post("Transfer-Encoding: chunked\r\n", b"-1\r\n" + b"A" * (2 << 20), auth=False)
        self.assertEqual(_status(resp), 401, resp[:200])
        self.assertIn(b"Connection: close", resp)
        self.assertLess(time.monotonic() - t, 2.5)

    def test_negative_and_non_hex_chunk_sizes_get_400(self):
        for size in (b"-1", b"zz", b"0x10", b"+5"):
            resp = self._post("Transfer-Encoding: chunked\r\n", size + b"\r\n" + b"A" * 64 + b"\r\n0\r\n\r\n")
            self.assertEqual(_status(resp), 400, (size, resp[:200]))

    def test_cap_enforced_across_chunks(self):
        part = 700_000
        chunk = f"{part:x}".encode() + b"\r\n" + b"A" * part + b"\r\n"
        resp = self._post("Transfer-Encoding: chunked\r\n", chunk + chunk + b"0\r\n\r\n")
        self.assertEqual(_status(resp), 413, resp[:200])

    def test_huge_content_length_unauthenticated_is_not_read(self):
        resp = self._post("Content-Length: 99999999999\r\n", b"x", auth=False)
        self.assertEqual(_status(resp), 401)

    def test_rejections_close_the_connection(self):
        import http.client

        conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=5)
        conn.request("POST", "/mcp", body=b'{"jsonrpc":"2.0","id":1,"method":"ping"}',
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        resp.read()
        self.assertEqual((resp.status, resp.getheader("Connection")), (401, "close"))
        conn.close()


# --- #2 empty token means no auth -----------------------------------------------------------
class TestTokenRequired(unittest.TestCase):
    def test_server_refuses_to_start_without_token(self):
        for tok in (None, ""):
            with self.assertRaises(ValueError):
                PhonerefMCPServer(port=0, token=tok)

    def test_no_auth_only_on_loopback(self):
        with self.assertRaises(ValueError):
            PhonerefMCPServer(host="0.0.0.0", port=0, token=None, allow_no_auth=True)
        srv = PhonerefMCPServer(port=0, token=None, allow_no_auth=True).start()
        try:
            self.assertEqual(_req("POST", srv.url, {"jsonrpc": "2.0", "id": 1, "method": "ping"}, token=None)[0], 200)
        finally:
            srv.shutdown()

    def _cli(self, argv, env):
        from phoneref.cli import main

        captured = {}

        class FakeServer:
            def __init__(self, **kwargs):
                captured.update(kwargs)
                self.host, self.port = "127.0.0.1", 1

            def serve_forever(self):
                pass

        err = io.StringIO()
        with mock.patch("phoneref.mcp_server.PhonerefMCPServer", FakeServer), \
                mock.patch.dict(os.environ, env, clear=False), mock.patch("sys.stderr", err), \
                mock.patch("sys.stdout", io.StringIO()):
            if "PHONEREF_MCP_TOKEN" not in env:
                os.environ.pop("PHONEREF_MCP_TOKEN", None)
            code = main(argv)
        return code, captured, err.getvalue()

    def test_cli_requires_long_token(self):
        code, cap, err = self._cli(["mcp"], {})
        self.assertEqual((code, cap), (2, {}))
        self.assertIn("not set", err)
        code, cap, err = self._cli(["mcp"], {"PHONEREF_MCP_TOKEN": "short"})
        self.assertEqual((code, cap), (2, {}))
        self.assertIn("5 chars", err)
        self.assertNotIn("short", err.replace("chars", ""))  # never echoes the token
        code, cap, _ = self._cli(["mcp"], {"PHONEREF_MCP_TOKEN": "x" * 32})
        self.assertEqual((code, cap["token"]), (0, "x" * 32))

    def test_cli_no_auth_loopback_only_with_warning(self):
        code, cap, _ = self._cli(["mcp", "--no-auth", "--host", "0.0.0.0"], {})
        self.assertEqual((code, cap), (2, {}))
        code, cap, err = self._cli(["mcp", "--no-auth"], {})
        self.assertEqual(code, 0)
        self.assertEqual((cap["token"], cap["allow_no_auth"]), (None, True))
        self.assertIn("WARNING", err)


# --- #3 stale coordinates after approval; one active session per device -------------------
NOTE = 'Button "Back" @(40,60) 80x44\nButton "Delete Note" @(196,200) 361x51\n'


class TestApprovalRecheck(_Base):
    actions = [{"tool": "tap", "arguments": {"ref": "@e2"}}, {"tool": "done", "arguments": {"summary": "end"}}]

    def make_backend(self):
        return _Screen(NOTE)

    def test_approved_tap_runs_when_screen_unchanged(self):
        _, p = self.call("iphone_do", {"task": "delete"})
        _, p = self.call("iphone_reply", {"session_id": p["session_id"], "confirm": True,
                                          "confirmation_id": p["confirmation_id"]})
        self.assertEqual(p["status"], "completed")
        self.assertEqual(self.taps(), [("tap", "@e2")])

    def test_moved_target_asks_again(self):
        _, p = self.call("iphone_do", {"task": "delete"})
        cid1 = p["confirmation_id"]
        # While the user thinks, the screen changes: a new button pushes Delete Note to @e3.
        self.backend.raw = 'Button "Back" @(40,60) 80x44\nButton "Send All" @(196,120) 361x51\n' \
                           'Button "Delete Note" @(196,260) 361x51\n'
        _, p = self.call("iphone_reply", {"session_id": p["session_id"], "confirm": True, "confirmation_id": cid1})
        self.assertEqual(p["status"], "waiting_for_user")
        self.assertIn("screen changed", p["question"])
        self.assertIn("@e3", p["question"])
        self.assertNotEqual(p["confirmation_id"], cid1)
        self.assertEqual(self.taps(), [])  # nothing tapped at the stale @e2 (now "Send All")
        _, p = self.call("iphone_reply", {"session_id": p["session_id"], "confirm": True,
                                          "confirmation_id": p["confirmation_id"]})
        self.assertEqual(self.taps(), [("tap", "@e3")])

    def test_missing_target_is_not_tapped(self):
        _, p = self.call("iphone_do", {"task": "delete"})
        self.backend.raw = 'Button "Back" @(40,60) 80x44\nButton "Send" @(196,200) 361x51\n'
        _, p = self.call("iphone_reply", {"session_id": p["session_id"], "confirm": True,
                                          "confirmation_id": p["confirmation_id"]})
        self.assertEqual(self.taps(), [])
        self.assertEqual(p["status"], "completed")


class TestBusy(_Base):
    actions = [{"tool": "ask_user", "arguments": {"question": "Which?"}}, {"tool": "done", "arguments": {"summary": "x"}}]

    def test_second_task_while_one_is_active_is_busy(self):
        _, p = self.call("iphone_do", {"task": "a"})
        self.assertEqual(p["status"], "waiting_for_user")
        is_err, e = self.call("iphone_do", {"task": "b"})
        self.assertTrue(is_err)
        self.assertTrue(e["busy"])
        self.assertEqual(e["active_session_id"], p["session_id"])
        self.call("iphone_cancel", {"session_id": p["session_id"]})
        is_err, p2 = self.call("iphone_do", {"task": "c"})
        self.assertFalse(is_err)


# --- #4 safety gate coverage -----------------------------------------------------------------
def _snap(raw, bundle="com.example.app", screen="S"):
    return render_snapshot(raw, bundle_id=bundle, screen=screen)


class TestGateCoverage(unittest.TestCase):
    def test_type_submit_is_gated_in_any_app(self):
        snap = _snap('TextField "Message" @(196,700) 300x40\n', bundle="net.whatsapp.WhatsApp")
        self.assertTrue(SafetyGate.risk("type", {"ref": "@e1", "text": "hi", "submit": True}, snap))
        self.assertFalse(SafetyGate.risk("type", {"ref": "@e1", "text": "hi"}, snap))

    def test_outbound_and_destructive_words(self):
        for label in ("Post", "Reply", "Call", "Pay", "Buy Now", "Purchase", "Place Order", "Transfer", "Share",
                      "Publish", "Forward", "Archive", "Block Caller", "Report Junk", "Unsubscribe", "Sign Out",
                      "Erase All Content", "Reset", "Send", "Delete"):
            snap = _snap(f'Button "{label}" @(100,100) 80x40\n')
            self.assertTrue(SafetyGate.risk("tap", {"ref": "@e1"}, snap), label)

    def test_cues_in_camelcase_ids(self):
        snap = _snap('Button "x" id="MailComposeSendButton" @(100,100) 40x40\n')
        self.assertTrue(SafetyGate.risk("tap", {"ref": "@e1"}, snap))

    def test_empty_label_button_is_gated(self):
        snap = _snap('Button "" id="icon7" @(100,100) 40x40\n')
        self.assertTrue(SafetyGate.risk("tap", {"ref": "@e1"}, snap))

    def test_benign_labels_are_not_gated(self):
        for label in ("Settings", "Display & Brightness", "Calendar", "Back", "Wi-Fi", "General"):
            snap = _snap(f'Button "{label}" @(100,100) 80x40\n')
            self.assertFalse(SafetyGate.risk("tap", {"ref": "@e1"}, snap), label)

    def test_horizontal_swipe_in_list_apps_by_bundle_or_name(self):
        for app in ("com.apple.mobilemail", "Mail", "Messages", "com.apple.MobileSMS", "Contacts", "Calendar",
                    "Messages (com.apple.MobileSMS)"):
            snap = _snap('Cell "Inbox item" @(196,200) 393x80\n', bundle=app)
            self.assertTrue(SafetyGate.risk("swipe", {"direction": "left"}, snap), app)
            self.assertFalse(SafetyGate.risk("swipe", {"direction": "up"}, snap), app)
        snap = _snap('Cell "x" @(196,200) 393x80\n', bundle="com.apple.Preferences")
        self.assertFalse(SafetyGate.risk("swipe", {"direction": "left"}, snap))


# --- #5 structured confirmation --------------------------------------------------------------
class TestStructuredConfirmation(_Base):
    actions = [{"tool": "tap", "arguments": {"ref": "@e2"}}, {"tool": "done", "arguments": {"summary": "end"}}]

    def make_backend(self):
        return _Screen(NOTE)

    def _try(self, reply_args):
        self.backend.actions.clear()
        _, p = self.call("iphone_do", {"task": "delete"})
        self.assertTrue(p["confirmation"])
        args = {"session_id": p["session_id"]}
        args.update({k: (p["confirmation_id"] if v == "<cid>" else v) for k, v in reply_args.items()})
        _, p = self.call("iphone_reply", args)
        return p

    def test_free_text_never_approves(self):
        for reply in ("y'know, no", "ok wait no", "yes", "YES", "confirm"):
            p = self._try({"reply": reply})
            self.assertEqual(p["status"], "completed", reply)
            self.assertEqual(self.taps(), [], reply)

    def test_confirm_needs_true_and_matching_id(self):
        for args in ({"confirm": True}, {"confirm": True, "confirmation_id": "nope"},
                     {"confirm": "true", "confirmation_id": "<cid>"}, {"confirm": 1, "confirmation_id": "<cid>"},
                     {"confirm": False, "confirmation_id": "<cid>"}):
            self._try(args)
            self.assertEqual(self.taps(), [], args)
        self._try({"confirm": True, "confirmation_id": "<cid>"})
        self.assertEqual(self.taps(), [("tap", "@e2")])

    def test_policy_asking_safety_check_is_not_a_confirmation(self):
        self.server.policy_factory = lambda task: ScriptedPolicy([
            {"tool": "ask_user", "arguments": {"question": "Safety check: which note?"}},
            {"tool": "done", "arguments": {"summary": "x"}}])
        _, p = self.call("iphone_do", {"task": "q"})
        self.assertFalse(p["confirmation"])
        self.assertNotIn("confirmation_id", p)
        _, p = self.call("iphone_reply", {"session_id": p["session_id"], "reply": "the first"})
        self.assertEqual(p["status"], "completed")


# --- #6 out-of-band (local) approval ---------------------------------------------------------
class TestLocalConfirm(_Base):
    actions = TestStructuredConfirmation.actions

    def make_backend(self):
        return _Screen(NOTE)

    def setUp(self):
        self.answers, self.asked = [], []
        self.server_kwargs = {"confirm_mode": "local",
                              "local_confirmer": lambda text: (self.asked.append(text), self.answers.pop(0))[1]}
        super().setUp()

    def test_remote_confirm_is_ignored_and_dialog_decides(self):
        self.answers = [False]
        _, p = self.call("iphone_do", {"task": "delete"})
        self.assertEqual(p.get("approval"), "local")
        self.assertNotIn("confirmation_id", p)
        _, p = self.call("iphone_reply", {"session_id": p["session_id"], "confirm": True,
                                          "confirmation_id": "anything"})
        self.assertEqual(self.taps(), [])
        self.assertIn("Delete Note", self.asked[0])

    def test_dialog_allow_approves(self):
        self.answers = [True]
        _, p = self.call("iphone_do", {"task": "delete"})
        _, p = self.call("iphone_reply", {"session_id": p["session_id"]})
        self.assertEqual(self.taps(), [("tap", "@e2")])

    def test_env_default_is_remote(self):
        with mock.patch.dict(os.environ, {"PHONEREF_MCP_CONFIRM": ""}):
            srv = PhonerefMCPServer(port=0, token=TOKEN)
        self.assertEqual(srv.confirm_mode, "remote")
        srv.shutdown()
        with mock.patch.dict(os.environ, {"PHONEREF_MCP_CONFIRM": "local"}):
            srv = PhonerefMCPServer(port=0, token=TOKEN)
        self.assertEqual(srv.confirm_mode, "local")
        srv.shutdown()

    def test_osascript_text_is_passed_as_argv_not_source(self):
        from phoneref.mcp_server import osascript_confirmer

        with mock.patch("subprocess.run") as run:
            run.return_value = mock.Mock(returncode=0, stdout="Allow\n")
            self.assertTrue(osascript_confirmer(5)('tap "x" & do shell script "rm -rf ~"'))
            argv = run.call_args[0][0]
            src = " ".join(a for a in argv[: argv.index("--")])
            self.assertNotIn("rm -rf", src)
            self.assertIn("giving up after 5", src)
            run.return_value = mock.Mock(returncode=0, stdout="timeout\n")
            self.assertFalse(osascript_confirmer(5)("x"))
            run.return_value = mock.Mock(returncode=1, stdout="")
            self.assertFalse(osascript_confirmer(5)("x"))


# --- #7 bounded lock wait, session id always returned ---------------------------------------
class TestSessionIdAlwaysReturned(_Base):
    server_kwargs = {"step_budget_s": 0.5}

    def test_device_lock_wait_is_bounded(self):
        self.server._device_lock.acquire()
        try:
            t = time.monotonic()
            is_err, p = self.call("iphone_do", {"task": "x"})
            self.assertLess(time.monotonic() - t, 2.0)
            self.assertFalse(is_err)
            self.assertEqual(p["status"], "running")
            sid = p["session_id"]
        finally:
            self.server._device_lock.release()
        _, p = self.call("iphone_status", {"session_id": sid})
        self.assertEqual(p["status"], "completed")

    def test_endpoint_error_carries_session_id(self):
        def boom(task, snap, hist):
            raise PolicyTransportError("down")

        self.server.policy_factory = lambda task: boom
        is_err, e = self.call("iphone_do", {"task": "x"})
        self.assertTrue(is_err)
        self.assertTrue(e["session_id"])
        self.assertEqual(e["status"], "running")


# --- #8 cancel stops a run in flight ---------------------------------------------------------
class _Slow:
    def __init__(self):
        self.calls = 0

    def __call__(self, task, snapshot, history):
        time.sleep(0.05)
        self.calls += 1
        return ("swipe", {"direction": "up" if self.calls % 2 else "down"}) if self.calls < 200 else ("done", {"summary": "x"})


class TestCancelInFlight(_Base):
    server_kwargs = {"step_budget_s": 10, "max_steps_cap": 200}

    def make_policy(self, task):
        return _Slow()

    def test_cancel_stops_running_session(self):
        out = {}
        th = threading.Thread(target=lambda: out.update(r=self.call("iphone_do", {"task": "x", "max_steps": 200})))
        th.start()
        time.sleep(0.4)
        with self.server._sessions_lock:
            sid = next(iter(self.server.sessions))
        t = time.monotonic()
        _, c = self.call("iphone_cancel", {"session_id": sid})
        th.join(5)
        self.assertLess(time.monotonic() - t, 2.0)
        self.assertEqual(c["status"], "cancelled")
        self.assertEqual(out["r"][1]["status"], "cancelled")
        swipes = len([a for a in self.backend.actions if a[0] == "swipe"])
        time.sleep(0.3)
        self.assertEqual(len([a for a in self.backend.actions if a[0] == "swipe"]), swipes)  # phone left alone
        self.assertLess(swipes, 30)

    def test_cancelled_sessions_are_purged(self):
        self.server.policy_factory = lambda task: ScriptedPolicy([{"tool": "ask_user", "arguments": {"question": "?"}}])
        _, p = self.call("iphone_do", {"task": "x"})
        self.call("iphone_cancel", {"session_id": p["session_id"]})
        self.assertFalse(hasattr(self.server, "_cancelled"))
        self.server.sessions[p["session_id"]].last_seen -= 120
        self.call("iphone_do", {"task": "y"})
        self.assertNotIn(p["session_id"], self.server.sessions)


# --- #9 one backend per device, closed on shutdown -------------------------------------------
class TestBackendShared(unittest.TestCase):
    def test_backend_created_once_and_closed(self):
        made = []

        def factory():
            made.append(_Screen('Button "Back" @(40,60) 80x44\n'))
            return made[-1]

        srv = PhonerefMCPServer(port=0, token=TOKEN, backend_factory=factory,
                                policy_factory=lambda t: ScriptedPolicy([{"tool": "done", "arguments": {"summary": "k"}}]))
        srv.start()
        for _ in range(3):
            _tool_ok = _req("POST", srv.url, {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                              "params": {"name": "iphone_do", "arguments": {"task": "t"}}}, token=TOKEN)
            self.assertEqual(_tool_ok[0], 200)
        srv.shutdown()
        self.assertEqual(len(made), 1)
        self.assertEqual(made[0].closed, 1)


# --- #10 slowloris: socket timeout and connection cap ----------------------------------------
class TestSlowClients(_Base):
    server_kwargs = {"request_timeout_s": 0.5, "max_connections": 2}

    def test_slow_headers_are_dropped(self):
        s = socket.create_connection(("127.0.0.1", self.server.port))
        s.settimeout(3)
        s.sendall(b"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\n")
        t = time.monotonic()
        try:
            data = s.recv(100)
        except socket.timeout:
            data = b"<timeout>"
        s.close()
        self.assertEqual(data, b"")
        self.assertLess(time.monotonic() - t, 2.5)

    def test_connection_cap(self):
        held = [socket.create_connection(("127.0.0.1", self.server.port)) for _ in range(2)]
        time.sleep(0.1)
        try:
            resp = _raw(self.server.port, b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            self.assertEqual(_status(resp), 503)
        finally:
            for s in held:
                s.close()
        time.sleep(0.7)  # held slots freed (closed / timed out)
        self.assertEqual(_req("GET", f"http://127.0.0.1:{self.server.port}/health")[0], 200)


# --- #11 transport session TTL ---------------------------------------------------------------
class TestTransportTTL(_Base):
    server_kwargs = {"transport_ttl_s": 0.3}

    def test_idle_transport_sessions_expire(self):
        _, h, _ = _rpc(self.url, "initialize", {"protocolVersion": "2025-11-25"}, headers={"Authorization": f"Bearer {TOKEN}"})
        sid = h["Mcp-Session-Id"]
        time.sleep(0.5)
        _rpc(self.url, "initialize", {"protocolVersion": "2025-11-25"}, headers={"Authorization": f"Bearer {TOKEN}"})
        self.assertNotIn(sid, self.server.transport_sessions)
        self.assertEqual(len(self.server.transport_sessions), 1)
        self.assertEqual(_rpc(self.url, "ping", headers={"Mcp-Session-Id": sid, "Authorization": f"Bearer {TOKEN}"})[0], 404)


# --- #12 session cap check-then-add race -----------------------------------------------------
class TestConcurrentStarts(_Base):
    def make_policy(self, task):
        return ScriptedPolicy([{"tool": "ask_user", "arguments": {"question": "?"}}])

    def test_only_one_of_many_concurrent_starts_wins(self):
        results, barrier = [], threading.Barrier(8)

        def go():
            barrier.wait()
            results.append(self.call("iphone_do", {"task": "x"}))

        threads = [threading.Thread(target=go) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
        ok = [p for e, p in results if not e]
        self.assertEqual(len(results), 8)
        self.assertEqual(len(ok), 1)
        self.assertEqual(sum(1 for s in self.server.sessions.values() if s.active), 1)


# --- #13 bearer scheme case-insensitive ------------------------------------------------------
class TestBearerCase(_Base):
    def test_lowercase_scheme(self):
        body = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
        for scheme in ("bearer", "BEARER", "Bearer"):
            st = _req("POST", self.url, body, token=None, headers={"Authorization": f"{scheme} {TOKEN}"})[0]
            self.assertEqual(st, 200, scheme)
        self.assertEqual(_req("POST", self.url, body, token=None, headers={"Authorization": f"Basic {TOKEN}"})[0], 401)
        self.assertEqual(_req("POST", self.url, body, token=None, headers={"Authorization": TOKEN})[0], 401)


# --- #14 Host allowlist, batches, protocol header --------------------------------------------
class TestSpecNits(_Base):
    server_kwargs = {"public_hosts": ["phoneref.example.dev"]}

    def _ping(self, host):
        return _status(_raw(self.server.port, (
            f"POST /mcp HTTP/1.1\r\nHost: {host}\r\nAuthorization: Bearer {TOKEN}\r\nContent-Type: application/json\r\n"
            "Content-Length: 40\r\n\r\n" + '{"jsonrpc":"2.0","id":1,"method":"ping"}').encode()))

    def test_host_allowlist(self):
        p = self.server.port
        for host in (f"127.0.0.1:{p}", f"localhost:{p}", "phoneref.example.dev", "127.0.0.1"):
            self.assertEqual(self._ping(host), 200, host)
        for host in ("evil.example", f"evil.example:{p}", "localhost:1", "phoneref.example.dev.evil.com"):
            self.assertEqual(self._ping(host), 421, host)

    def test_public_host_from_env(self):
        with mock.patch.dict(os.environ, {"PHONEREF_MCP_PUBLIC_HOST": "Phoneref.Etiage.Dev"}):
            srv = PhonerefMCPServer(port=0, token=TOKEN)
        self.assertEqual(srv.public_hosts, ["phoneref.etiage.dev"])
        srv.shutdown()

    def test_batches(self):
        auth = {"Authorization": f"Bearer {TOKEN}"}
        _, h, _ = _rpc(self.url, "initialize", {"protocolVersion": "2025-06-18"}, headers=auth)
        sid = h["Mcp-Session-Id"]
        batch = [{"jsonrpc": "2.0", "id": 1, "method": "ping"}, {"jsonrpc": "2.0", "id": 2, "method": "ping"}]
        st, _, _ = _req("POST", self.url, batch, headers={**auth, "Mcp-Session-Id": sid,
                                                          "MCP-Protocol-Version": "2025-06-18"})
        self.assertEqual(st, 400)
        # Old protocol: batched initialize keeps its session header.
        st, h, body = _req("POST", self.url, [{"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                               "params": {"protocolVersion": "2025-03-26"}}], headers=auth)
        self.assertEqual(st, 200)
        self.assertTrue(h.get("Mcp-Session-Id"))

    def test_protocol_header_must_match_negotiated(self):
        auth = {"Authorization": f"Bearer {TOKEN}"}
        _, h, _ = _rpc(self.url, "initialize", {"protocolVersion": "2025-06-18"}, headers=auth)
        sid = h["Mcp-Session-Id"]
        ok = _rpc(self.url, "ping", headers={**auth, "Mcp-Session-Id": sid, "MCP-Protocol-Version": "2025-06-18"})
        self.assertEqual(ok[0], 200)
        bad = _rpc(self.url, "ping", headers={**auth, "Mcp-Session-Id": sid, "MCP-Protocol-Version": "2025-11-25"})
        self.assertEqual(bad[0], 400)


# --- #15 tunnel script -----------------------------------------------------------------------
FAKE_CF = """#!/bin/sh
env > "$DUMP_DIR/cf.env"
echo "$@" > "$DUMP_DIR/cf.argv"
echo "INF +-----+ https://abc-def.trycloudflare.com"
echo "INF Registered tunnel connection"
exec sleep 30
"""
FAKE_PY = """#!/bin/sh
env > "$DUMP_DIR/py.env"
exec "{py}" "$@"
"""


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestTunnelScript(unittest.TestCase):
    script = str(ROOT / "scripts" / "mcp_tunnel.sh")

    def test_port_without_value(self):
        out = subprocess.run(["bash", self.script, "--port"], capture_output=True, text=True, timeout=10)
        self.assertEqual(out.returncode, 2)
        self.assertIn("--port needs", out.stderr)
        self.assertNotIn("unbound", out.stderr)

    def _launch(self, extra_env, args):
        d = tempfile.mkdtemp()
        cf, py = Path(d, "cloudflared"), Path(d, "python")
        cf.write_text(FAKE_CF)
        py.write_text(FAKE_PY.format(py=sys.executable))
        cf.chmod(0o755)
        py.chmod(0o755)
        port = _free_port()
        env = dict(os.environ, DUMP_DIR=d, CLOUDFLARED=str(cf), PYTHON=str(py), PHONEREF_MCP_TOKEN="t" * 40,
                   CLOUDFLARE_TUNNEL_TOKEN="cf-secret-value", OPENAI_API_KEY="sk-x")
        env.update(extra_env)
        proc = subprocess.Popen(["bash", self.script, "--port", str(port), *args], env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, cwd=ROOT)
        lines = []
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            lines.append(line)
            if line.startswith("PUBLIC_URL="):
                break
        proc.terminate()
        try:
            rest, _ = proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            rest, _ = proc.communicate()
        envs = {}
        for name in ("cf", "py"):
            p = Path(d, f"{name}.env")
            envs[name] = dict(l.split("=", 1) for l in p.read_text().splitlines() if "=" in l) if p.exists() else {}
        argv = Path(d, "cf.argv").read_text() if Path(d, "cf.argv").exists() else ""
        return "".join(lines) + rest, envs, argv, port

    def test_quick_mode_splits_secrets(self):
        out, envs, argv, port = self._launch({}, ["--quick"])
        self.assertIn("PUBLIC_URL=https://abc-def.trycloudflare.com/mcp", out)
        self.assertNotIn("CLOUDFLARE_TUNNEL_TOKEN", envs["py"])
        self.assertNotIn("PHONEREF_MCP_TOKEN", envs["cf"])
        self.assertNotIn("OPENAI_API_KEY", envs["cf"])
        self.assertIn(f"--url http://127.0.0.1:{port}", argv)
        self.assertIn(f"--http-host-header 127.0.0.1:{port}", argv)
        self.assertNotIn("t" * 40, out)

    def test_named_mode_uses_credentials_and_loopback_ingress(self):
        out, envs, argv, port = self._launch({"CLOUDFLARE_TUNNEL_TOKEN": ""}, [])
        self.assertIn(f"run --url http://127.0.0.1:{port} phoneref", argv)
        self.assertIn(f"ingress: http://127.0.0.1:{port}", out)
        self.assertNotIn("localhost", out)
        self.assertEqual(envs["py"].get("PHONEREF_MCP_PUBLIC_HOST"), "phoneref.etiage.dev")
        self.assertIn("PUBLIC_URL=https://phoneref.etiage.dev/mcp", out)
        self.assertNotIn("TUNNEL_TOKEN", envs["cf"])

    def test_token_mode_passes_token_only_to_cloudflared(self):
        out, envs, argv, port = self._launch({}, [])
        self.assertEqual(envs["cf"].get("TUNNEL_TOKEN"), "cf-secret-value")
        self.assertNotIn("CLOUDFLARE_TUNNEL_TOKEN", envs["py"])
        self.assertNotIn("TUNNEL_TOKEN", envs["py"])
        self.assertIn(f"ingress: http://127.0.0.1:{port}", out)
        self.assertNotIn("cf-secret-value", out + argv)


if __name__ == "__main__":
    unittest.main()
