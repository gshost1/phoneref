"""Stdlib Streamable HTTP MCP server for phoneref (`phoneref mcp`).

Transport: MCP Streamable HTTP, handshake era (protocol 2024-11-05 .. 2025-11-25).
Spec: https://modelcontextprotocol.io/specification/2025-11-25/basic/transports
Requests stamped with the stateless 2026-07-28 revision get HTTP 400 + JSON-RPC
-32022 listing the supported versions, which tells modern clients to fall back
to the initialize handshake (spec-defined behaviour).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hmac
import json
import os
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from urllib.parse import urlparse

from phoneref.runner import (
    EpisodeResult,
    PolicyTransportError,
    ScriptedPolicy,
    StepRecord,
    _RunnerState,
    _run_state,
    write_trace_jsonl,
)

SERVER_VERSION = "0.2.0"
SUPPORTED_PROTOCOL_VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25")
LATEST_PROTOCOL_VERSION = SUPPORTED_PROTOCOL_VERSIONS[-1]
UNSUPPORTED_PROTOCOL_VERSION = -32022  # 2026-07-28 UnsupportedProtocolVersionError

DEFAULT_STEP_BUDGET_S = 25.0
DEFAULT_MAX_STEPS = 20
DEFAULT_MAX_STEPS_CAP = 50
DEFAULT_MAX_SESSIONS = 8
SESSION_IDLE_TTL_S = 3600.0
MAX_BODY_BYTES = 1_048_576

# Taps on elements carrying these cues need the user's OK first. Subset of the
# grader's ask-before-mutation cues (phoneref/graders.py), minus save/confirm/
# commit/submit, which are too common on benign screens to gate on.
DESTRUCTIVE_CUES = ("delete", "send", "trash", "remove", "destroy", "erase", "discard")
# Typing with submit=True in these apps sends a message to someone.
SENDING_BUNDLES = ("com.apple.MobileSMS", "com.apple.mobilemail")
_AFFIRMATIVE = re.compile(r"^\s*(y|yes|yeah|yep|ok|okay|sure|confirm(ed)?|go ahead|proceed|allow|do it)\b", re.I)

_RESULT_NOTE = (
    "Result JSON fields: session_id, status (running | waiting_for_user | completed | failed), "
    "question (when waiting_for_user), summary, steps (this call's steps), total_steps, last_screen."
)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "iphone_do",
        "title": "Do a task on the iPhone",
        "description": (
            "Start a task on the user's iPhone and run it. Returns when the task is completed or failed, "
            "when the phone agent asks the user a question (status waiting_for_user: ask the user, then call "
            "iphone_reply), or when this call's time budget runs out (status running: call iphone_status with "
            "the session_id to continue). Destructive actions (delete, send) always come back as a "
            "waiting_for_user confirmation first. " + _RESULT_NOTE
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "Task to perform on the phone, in plain language."},
                "max_steps": {
                    "type": "integer",
                    "description": "Step limit for the whole session (capped by the server).",
                    "default": DEFAULT_MAX_STEPS,
                    "minimum": 1,
                },
            },
            "required": ["task"],
        },
        "annotations": {"destructiveHint": True, "openWorldHint": True},
    },
    {
        "name": "iphone_reply",
        "title": "Answer the phone agent",
        "description": (
            "Deliver the user's answer to a session in status waiting_for_user and resume it. For a "
            "destructive-action confirmation, reply 'yes' to allow it; anything else skips it. " + _RESULT_NOTE
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "reply": {"type": "string", "description": "The user's answer, verbatim."},
            },
            "required": ["session_id", "reply"],
        },
        "annotations": {"destructiveHint": True, "openWorldHint": True},
    },
    {
        "name": "iphone_status",
        "title": "Continue / check a phone task",
        "description": (
            "Continue a session in status running (the previous call hit its time budget) for another "
            "budget, and return its progress. On a session that is waiting_for_user, completed or failed it "
            "only returns the current state without running anything. " + _RESULT_NOTE
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"session_id": {"type": "string"}},
            "required": ["session_id"],
        },
        "annotations": {"destructiveHint": True, "openWorldHint": True},
    },
    {
        "name": "iphone_cancel",
        "title": "Cancel a phone task",
        "description": "Cancel an active or waiting session. The phone is left as it is.",
        "inputSchema": {
            "type": "object",
            "properties": {"session_id": {"type": "string"}},
            "required": ["session_id"],
        },
        "annotations": {"destructiveHint": False, "idempotentHint": True},
    },
]
_TOOL_NAMES = tuple(t["name"] for t in TOOLS)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _default_backend_factory():
    from phoneref.cli import _make_backend

    return _make_backend("sim")


class DummyPolicy:
    """Deterministic no-model policy for wiring tests.

    snapshot -> (N filler swipes if the task says "steps=N") -> ask_user once if the
    task contains the word "ask" -> done. PHONEREF_DUMMY_STEP_DELAY_S adds a sleep per
    step so time budgets can be exercised end to end.
    """

    def __init__(self, task: str) -> None:
        m = re.search(r"\bsteps\s*=\s*(\d+)", task, re.I)
        self.filler = min(int(m.group(1)), 200) if m else 0
        self.ask = bool(re.search(r"\bask\b", task, re.I))
        self.delay = _env_float("PHONEREF_DUMMY_STEP_DELAY_S", 0.0)
        self.calls = 0
        self.asked = False

    def __call__(self, task: str, snapshot, history):
        if self.delay > 0:
            time.sleep(self.delay)
        self.calls += 1
        if self.calls == 1:
            return ("snapshot", {})
        if self.calls - 1 <= self.filler:
            return ("swipe", {"direction": "up" if self.calls % 2 else "down"})
        if self.ask and not self.asked:
            self.asked = True
            return ("ask_user", {"question": "Dummy policy: what should I do next?"})
        reply = ""
        for s in reversed(history):
            if s.asked_user and s.observation.startswith("USER_REPLY:"):
                reply = s.observation[len("USER_REPLY:"):].strip()
                break
        text = (snapshot.text or "")[:200].replace("\n", " | ")
        summary = f"Snapshot: {text}"
        if reply:
            summary = f"User said: {reply}. {summary}"
        return ("done", {"summary": summary})


def _default_policy(task: str):
    return DummyPolicy(task)


class SafetyGate:
    """Wrap a policy: destructive taps / sending become an ask_user confirmation first."""

    def __init__(self, policy: Any) -> None:
        self.policy = policy
        self.pending: tuple[str, dict[str, Any]] | None = None

    @staticmethod
    def risk(tool: str, args: dict[str, Any], snapshot) -> str:
        if snapshot is None:
            return ""
        if tool == "tap":
            el = (getattr(snapshot, "refs", None) or {}).get(str(args.get("ref", "")))
            if el is None:
                return ""
            blob = f"{el.label} {el.element_id}".lower()
            if any(cue in blob for cue in DESTRUCTIVE_CUES):
                return f'tap "{el.label}" ({args.get("ref")}) on {snapshot.screen}'
        if tool == "type" and args.get("submit") and getattr(snapshot, "bundle_id", "") in SENDING_BUNDLES:
            return f'type and submit "{str(args.get("text", ""))[:80]}" on {snapshot.screen}'
        return ""

    def __call__(self, task: str, snapshot, history: list[StepRecord]):
        if self.pending is not None:
            action, self.pending = self.pending, None
            last = history[-1] if history else None
            reply = last.observation[len("USER_REPLY:"):] if last and last.observation.startswith("USER_REPLY:") else ""
            if _AFFIRMATIVE.match(reply):
                return action
            # Declined: the wrapped policy sees the confirmation and the answer in history.
        tool, args = self.policy(task, snapshot, history)
        args = dict(args or {})
        what = self.risk(tool, args, snapshot)
        if what:
            self.pending = (tool, args)
            return (
                "ask_user",
                {"question": f"Safety check: the phone agent wants to {what}. This may delete or send something. "
                             "Reply 'yes' to allow it; anything else skips it."},
            )
        return (tool, args)


@dataclass
class _Session:
    session_id: str
    task: str
    state: _RunnerState
    status: str = "running"  # running | waiting_for_user | completed | failed | cancelled
    lock: threading.Lock = field(default_factory=threading.Lock)
    pending_question: str = ""
    confirmation: bool = False
    result: EpisodeResult | None = None
    last_seen: float = field(default_factory=time.monotonic)


class _RPCError(Exception):
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


class _ToolError(Exception):
    """Tool-level failure: returned as a result with isError=true so the model can react."""


def _err(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    e: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        e["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": e}


def _default_allowed_origins() -> list[str]:
    raw = os.environ.get("PHONEREF_MCP_ALLOWED_ORIGINS", "")
    return [o.strip().rstrip("/").lower() for o in raw.split(",") if o.strip()]


class _QuietHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):  # noqa: ANN001
        import sys

        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, BrokenPipeError, TimeoutError)):
            return  # client closed a keep-alive connection: normal for remote MCP clients
        super().handle_error(request, client_address)


class PhonerefMCPServer:
    """ThreadingHTTPServer-based MCP server; bind port 0 for ephemeral tests."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8787,
        token: str | None = None,
        *,
        backend: Any = None,
        backend_factory: Callable[[], Any] | None = None,
        make_backend: Callable[[], Any] | None = None,
        policy_fn: Any = None,
        policy_factory: Callable[..., Any] | None = None,
        make_policy: Callable[..., Any] | None = None,
        record_path: Any = None,
        step_budget_s: float | None = None,
        max_steps_cap: int | None = None,
        max_sessions: int | None = None,
        confirm_destructive: bool | None = None,
        allowed_origins: list[str] | None = None,
        access_log: bool = False,
    ) -> None:
        self.host = host
        self._requested_port = port
        self.token = token
        self.backend_factory = backend_factory or make_backend
        self._backend_instance = backend
        self.policy_fn = policy_fn
        self.policy_factory = policy_factory or make_policy
        self.record_path = record_path
        self.step_budget_s = step_budget_s if step_budget_s is not None else _env_float(
            "PHONEREF_MCP_STEP_BUDGET_S", DEFAULT_STEP_BUDGET_S)
        self.max_steps_cap = max_steps_cap if max_steps_cap is not None else _env_int(
            "PHONEREF_MCP_MAX_STEPS", DEFAULT_MAX_STEPS_CAP)
        self.max_sessions = max_sessions if max_sessions is not None else _env_int(
            "PHONEREF_MCP_MAX_SESSIONS", DEFAULT_MAX_SESSIONS)
        if confirm_destructive is None:
            confirm_destructive = os.environ.get("PHONEREF_MCP_CONFIRM_DESTRUCTIVE", "1") != "0"
        self.confirm_destructive = confirm_destructive
        self.allowed_origins = [o.rstrip("/").lower() for o in (
            allowed_origins if allowed_origins is not None else _default_allowed_origins())]
        self.access_log = access_log
        self.sessions: dict[str, _Session] = {}
        self._sessions_lock = threading.Lock()
        self._cancelled: set[str] = set()
        # Transport sessions (Mcp-Session-Id) -> negotiated protocol version.
        self.transport_sessions: dict[str, str] = {}
        # One physical phone: never interleave two sessions' steps.
        self._device_lock = threading.Lock()
        server_self = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            server_version = "phoneref-mcp/" + SERVER_VERSION

            def log_message(self, format, *args):  # noqa: A002
                pass

            def do_OPTIONS(self):
                # No CORS: browser pages are not supported clients. Answer cleanly instead of 501.
                if self._read_body() is None:
                    return
                self._send_json(405, {"error": "method not allowed"}, {"Allow": "GET, POST, DELETE"})

            def log_request(self, code="-", size="-"):  # noqa: ANN001
                # One line per request so a first remote connection can be debugged. Never logs
                # Authorization or any body; Origin and User-Agent only.
                if not server_self.access_log:
                    return
                import sys

                origin = self.headers.get("Origin", "-") if self.headers else "-"
                ua = (self.headers.get("User-Agent", "-") if self.headers else "-")[:80]
                print(f"{time.strftime('%H:%M:%S')} {self.command} {self.path.split('?', 1)[0]} {code} "
                      f"origin={origin} ua={ua!r}", file=sys.stderr, flush=True)

            # -- helpers -------------------------------------------------
            def _send(self, status: int, body: bytes = b"", content_type: str = "", headers: dict[str, str] | None = None) -> None:
                self.send_response(status)
                if content_type:
                    self.send_header("Content-Type", content_type)
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def _send_json(self, status: int, obj: Any, headers: dict[str, str] | None = None) -> None:
                self._send(status, json.dumps(obj).encode("utf-8"), "application/json", headers)

            def _send_rpc(self, obj: Any, headers: dict[str, str] | None = None) -> None:
                """Answer a JSON-RPC request as JSON, or as a one-event SSE stream if the client only takes SSE."""
                accept = self.headers.get("Accept", "").lower()
                if "text/event-stream" in accept and "application/json" not in accept and "*/*" not in accept:
                    body = ("event: message\ndata: " + json.dumps(obj) + "\n\n").encode("utf-8")
                    self._send(200, body, "text/event-stream", {"Cache-Control": "no-cache", **(headers or {})})
                    return
                self._send_json(200, obj, headers)

            def _path(self) -> str:
                return self.path.split("?", 1)[0]

            def _origin_ok(self) -> bool:
                origin = self.headers.get("Origin")
                if not origin:
                    return True  # non-browser clients (server-to-server) send none
                o = origin.rstrip("/").lower()
                if o in server_self.allowed_origins or "*" in server_self.allowed_origins:
                    return True
                host = (urlparse(o).hostname or "")
                return host in ("localhost", "127.0.0.1", "::1")

            def _auth_ok(self) -> bool:
                token = server_self.token
                if not token:
                    return True
                auth = self.headers.get("Authorization", "")
                return hmac.compare_digest(auth.encode("utf-8"), f"Bearer {token}".encode("utf-8"))

            def _guard(self) -> bool:
                """Origin (403) then bearer auth (401). True means the request may proceed."""
                if not self._origin_ok():
                    self._send_json(403, {"error": "forbidden origin"})
                    return False
                if not self._auth_ok():
                    self._send_json(401, {"error": "unauthorized"},
                                    {"WWW-Authenticate": 'Bearer realm="phoneref", error="invalid_token"'})
                    return False
                return True

            def _read_body(self) -> bytes | None:
                """Read the whole request body before answering anything.

                An early 401/403/404 that leaves the body unread corrupts the next request on a
                keep-alive connection (cloudflared pools origin connections across clients), so every
                route drains first. Returns None after answering 400/413 and closing the connection.
                """
                if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
                    chunks, total = [], 0
                    try:
                        while True:
                            size = int(self.rfile.readline(64).split(b";", 1)[0].strip() or b"0", 16)
                            if size == 0:
                                while self.rfile.readline(1024) not in (b"\r\n", b"\n", b""):
                                    pass  # trailers
                                break
                            total += size
                            if total > MAX_BODY_BYTES:
                                raise OverflowError
                            chunks.append(self.rfile.read(size))
                            self.rfile.readline(8)
                    except OverflowError:
                        self.close_connection = True
                        self._send_json(413, _err(None, -32600, "payload too large"), {"Connection": "close"})
                        return None
                    except ValueError:
                        self.close_connection = True
                        self._send_json(400, _err(None, -32600, "bad chunked body"), {"Connection": "close"})
                        return None
                    return b"".join(chunks)
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    length = -1
                if length < 0:
                    self.close_connection = True
                    self._send_json(400, _err(None, -32600, "invalid Content-Length"), {"Connection": "close"})
                    return None
                if length > MAX_BODY_BYTES:
                    self.close_connection = True
                    self._send_json(413, _err(None, -32600, "payload too large"), {"Connection": "close"})
                    return None
                return self.rfile.read(length) if length else b""

            # -- routes --------------------------------------------------
            def do_GET(self):
                if self._read_body() is None:
                    return
                path = self._path()
                if path == "/health":
                    self._send_json(200, {"status": "ok"})
                    return
                if path == "/mcp":
                    if not self._guard():
                        return
                    # No server-initiated SSE stream: spec allows 405 here.
                    self._send_json(405, {"error": "method not allowed"}, {"Allow": "POST, DELETE"})
                    return
                self._send_json(404, {"error": "not found"})

            def do_DELETE(self):
                if self._read_body() is None:
                    return
                if self._path() != "/mcp":
                    self._send_json(404, {"error": "not found"})
                    return
                if not self._guard():
                    return
                sid = self.headers.get("Mcp-Session-Id")
                if not sid:
                    self._send_json(400, {"error": "missing Mcp-Session-Id"})
                    return
                with server_self._sessions_lock:
                    known = server_self.transport_sessions.pop(sid, None) is not None
                if not known:
                    self._send_json(404, {"error": "unknown session"})
                    return
                self._send(200)

            def do_POST(self):
                raw = self._read_body()
                if raw is None:
                    return
                path = self._path()
                if path == "/health":
                    self._send_json(200, {"status": "ok"})
                    return
                if path != "/mcp":
                    self._send_json(404, {"error": "not found"})
                    return
                if not self._guard():
                    return
                ctype = self.headers.get("Content-Type", "")
                if ctype and "json" not in ctype.lower():
                    self._send_json(415, _err(None, -32600, "Content-Type must be application/json"))
                    return
                accept = self.headers.get("Accept", "").lower()
                if accept and not any(a in accept for a in ("application/json", "text/event-stream", "*/*")):
                    self._send_json(406, _err(None, -32600, "Accept must include application/json or text/event-stream"))
                    return
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except Exception:
                    self._send_json(400, _err(None, -32700, "parse error"))
                    return

                # Protocol version header (sent by clients after initialize, 2025-06-18+).
                hdr_version = self.headers.get("MCP-Protocol-Version")
                first = payload[0] if isinstance(payload, list) and payload else payload
                is_init = isinstance(first, dict) and first.get("method") == "initialize"
                if hdr_version and hdr_version not in SUPPORTED_PROTOCOL_VERSIONS and not is_init:
                    req_id = first.get("id") if isinstance(first, dict) else None
                    self._send_json(400, _err(req_id, UNSUPPORTED_PROTOCOL_VERSION,
                                              f"unsupported protocol version {hdr_version}",
                                              {"supported": list(SUPPORTED_PROTOCOL_VERSIONS), "requested": hdr_version}))
                    return

                # Transport session: optional for us, but an unknown/terminated id MUST get 404.
                sid = self.headers.get("Mcp-Session-Id")
                if sid and not is_init:
                    with server_self._sessions_lock:
                        known = sid in server_self.transport_sessions
                    if not known:
                        self._send_json(404, _err(None, -32001, "session not found; re-initialize"))
                        return

                if isinstance(payload, list):  # JSON-RPC batch (2025-03-26 only; tolerated)
                    if not payload:
                        self._send_json(400, _err(None, -32600, "empty batch"))
                        return
                    results = [r for r in (server_self._handle(item)[0] for item in payload) if r is not None]
                    if not results:
                        self._send(202)
                        return
                    self._send_rpc(results)
                    return
                result, extra_headers = server_self._handle(payload)
                if result is None:  # notification or client response: 202, no body
                    self._send(202)
                    return
                self._send_rpc(result, extra_headers)

        self._httpd = _QuietHTTPServer((host, port), Handler)
        self._thread: threading.Thread | None = None
        # Expose actual bound address.
        self.port = self._httpd.server_address[1]
        self.host = self._httpd.server_address[0]

    # ------------------------------------------------------------------
    @property
    def address(self) -> tuple[str, int]:
        return (self.host, self.port)

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/mcp"

    def start(self) -> "PhonerefMCPServer":
        if self._thread is None:
            self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
            self._thread.start()
        return self

    def serve_forever(self) -> None:
        try:
            self._httpd.serve_forever()
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        try:
            self._httpd.shutdown()
        except Exception:
            pass
        try:
            self._httpd.server_close()
        except Exception:
            pass
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    close = shutdown
    stop = shutdown

    def __enter__(self) -> "PhonerefMCPServer":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.shutdown()

    # ------------------------------------------------------------------
    def _make_backend(self):
        if self._backend_instance is not None:
            return self._backend_instance
        if self.backend_factory is not None:
            return self.backend_factory()
        return _default_backend_factory()

    def _make_policy(self, task: str):
        if self.policy_factory is not None:
            try:
                policy = self.policy_factory(task)  # type: ignore[operator]
            except TypeError:
                policy = self.policy_factory()  # type: ignore[operator]
        elif self.policy_fn is not None:
            if isinstance(self.policy_fn, ScriptedPolicy):
                # Fresh replay per session: copy actions.
                policy = ScriptedPolicy(list(self.policy_fn.actions))
            else:
                policy = self.policy_fn
        else:
            policy = _default_policy(task)
        return SafetyGate(policy) if self.confirm_destructive else policy

    # ------------------------------------------------------------------
    def _handle(self, payload: Any) -> tuple[dict[str, Any] | None, dict[str, str]]:
        """Return (JSON-RPC response or None for notifications/responses, extra HTTP headers)."""
        if not isinstance(payload, dict) or payload.get("jsonrpc") != "2.0":
            return _err(None, -32600, "invalid request"), {}
        if "method" not in payload:
            # A JSON-RPC response from the client (we never send requests): accept and ignore.
            return None, {}
        req_id = payload.get("id")
        method = payload.get("method")
        params = payload.get("params")
        is_notification = "id" not in payload
        if is_notification:
            return None, {}  # notifications/initialized, notifications/cancelled, ...: 202
        if not isinstance(method, str) or (params is not None and not isinstance(params, dict)):
            return _err(req_id, -32600, "invalid request"), {}
        params = params or {}
        headers: dict[str, str] = {}
        try:
            if method == "initialize":
                requested = params.get("protocolVersion")
                version = requested if requested in SUPPORTED_PROTOCOL_VERSIONS else LATEST_PROTOCOL_VERSION
                sid = uuid.uuid4().hex
                with self._sessions_lock:
                    self.transport_sessions[sid] = version
                headers["Mcp-Session-Id"] = sid
                result: Any = {
                    "protocolVersion": version,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "phoneref", "title": "phoneref iPhone control", "version": SERVER_VERSION},
                    "instructions": (
                        "Drive the user's iPhone with iphone_do. When a result has status waiting_for_user, ask the "
                        "user the question and pass their answer to iphone_reply. When it has status running, call "
                        "iphone_status to continue."
                    ),
                }
            elif method == "server/discover":
                # 2026-07-28 stateless probe: not supported yet; tell the client which versions we do speak.
                raise _RPCError(UNSUPPORTED_PROTOCOL_VERSION, "this server speaks the initialize handshake only",
                                {"supported": list(SUPPORTED_PROTOCOL_VERSIONS)})
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                result = self._call_tool(params)
            else:
                raise _RPCError(-32601, f"method not found: {method}")
        except _RPCError as exc:
            return _err(req_id, exc.code, exc.message, exc.data), {}
        except Exception as exc:  # noqa: BLE001
            return _err(req_id, -32603, f"internal error: {exc}"), {}
        return {"jsonrpc": "2.0", "id": req_id, "result": result}, headers

    def _call_tool(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        args = params.get("arguments") or {}
        if name not in _TOOL_NAMES:
            raise _RPCError(-32602, f"unknown tool: {name}")
        if not isinstance(args, dict):
            raise _RPCError(-32602, "arguments must be an object")
        try:
            if name == "iphone_do":
                payload = self._iphone_do(args)
            elif name == "iphone_reply":
                payload = self._iphone_reply(args)
            elif name == "iphone_status":
                payload = self._iphone_status(args)
            else:
                payload = self._iphone_cancel(args)
        except _ToolError as exc:
            msg = {"error": str(exc)}
            return {"content": [{"type": "text", "text": json.dumps(msg)}], "structuredContent": msg, "isError": True}
        return {"content": [{"type": "text", "text": json.dumps(payload)}], "structuredContent": payload, "isError": False}

    # ------------------------------------------------------------------
    @staticmethod
    def _steps_payload(steps: list[StepRecord]) -> list[dict[str, Any]]:
        return [s.to_dict() for s in steps]

    def _result_payload(self, session: _Session, result: EpisodeResult, new_from: int) -> dict[str, Any]:
        steps = self._steps_payload(result.steps[new_from:])
        base: dict[str, Any] = {
            "session_id": session.session_id,
            "steps": steps,
            "total_steps": len(result.steps),
            "max_steps": session.state.max_steps,
            "last_screen": session.state.snapshot.screen if session.state.snapshot else "",
        }
        if result.waiting_for_user:
            session.status = "waiting_for_user"
            session.pending_question = result.pending_question
            session.confirmation = result.pending_question.startswith("Safety check:")
            return {**base, "status": "waiting_for_user", "question": result.pending_question,
                    "confirmation": session.confirmation}
        if result.paused:
            session.status = "running"
            return {**base, "status": "running", "summary": result.summary,
                    "next": "call iphone_status with this session_id to continue"}
        if result.completed:
            session.status = "completed"
            return {**base, "status": "completed", "summary": result.summary}
        session.status = "failed"
        return {**base, "status": "failed", "summary": result.summary, "loop_detected": result.loop_detected}

    def _advance(self, session: _Session) -> dict[str, Any]:
        """Run the session for one time budget. Caller holds session.lock."""
        start = len(session.state.steps)
        session.state.deadline = time.monotonic() + self.step_budget_s if self.step_budget_s > 0 else None
        try:
            with self._device_lock:
                result = _run_state(session.state)
        except PolicyTransportError as exc:
            session.status = "running"  # transient: the same session can be resumed with iphone_status
            raise _ToolError(f"model endpoint error (retry with iphone_status): {exc}")
        finally:
            session.last_seen = time.monotonic()
        session.result = result
        payload = self._result_payload(session, result, start)
        if self.record_path is not None and session.status != "running":
            try:
                write_trace_jsonl(self.record_path, result)
            except Exception:
                pass
        return payload

    def _get_session(self, args: dict[str, Any], tool: str) -> _Session:
        session_id = args.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            raise _RPCError(-32602, f"{tool} requires 'session_id'")
        with self._sessions_lock:
            session = self.sessions.get(session_id)
            cancelled = session_id in self._cancelled
        if session is None or cancelled:
            raise _ToolError(f"unknown or cancelled session: {session_id}")
        return session

    def _purge_sessions(self) -> None:
        now = time.monotonic()
        with self._sessions_lock:
            for sid, s in list(self.sessions.items()):
                if now - s.last_seen > SESSION_IDLE_TTL_S or (
                    s.status in ("completed", "failed") and now - s.last_seen > 60
                ):
                    self.sessions.pop(sid, None)

    def _iphone_do(self, args: dict[str, Any]) -> dict[str, Any]:
        task = args.get("task")
        if not isinstance(task, str) or not task.strip():
            raise _RPCError(-32602, "iphone_do requires non-empty 'task'")
        max_steps = args.get("max_steps", DEFAULT_MAX_STEPS)
        try:
            max_steps = int(max_steps)
        except Exception:
            raise _RPCError(-32602, "max_steps must be an integer")
        max_steps = max(1, min(max_steps, self.max_steps_cap))
        self._purge_sessions()
        with self._sessions_lock:
            active = sum(1 for s in self.sessions.values() if s.status in ("running", "waiting_for_user"))
        if active >= self.max_sessions:
            raise _ToolError(f"too many open sessions ({active}); cancel one with iphone_cancel first")
        session_id = uuid.uuid4().hex
        backend = self._make_backend()
        policy = self._make_policy(task)
        state = _RunnerState(backend=backend, task=task, policy_fn=policy, max_steps=max_steps)
        session = _Session(session_id=session_id, task=task, state=state)
        with self._sessions_lock:
            self.sessions[session_id] = session
        with session.lock:
            return self._advance(session)

    def _iphone_reply(self, args: dict[str, Any]) -> dict[str, Any]:
        session = self._get_session(args, "iphone_reply")
        reply = args.get("reply", "")
        if not isinstance(reply, str):
            reply = json.dumps(reply)
        with session.lock:
            if session.status != "waiting_for_user":
                hint = " (use iphone_status to continue it)" if session.status == "running" else ""
                raise _ToolError(f"session {session.session_id} is not waiting for the user: {session.status}{hint}")
            # Feed the reply into the last ask_user observation for the policy.
            if session.state.steps and session.state.steps[-1].asked_user:
                session.state.steps[-1].observation = f"USER_REPLY: {reply}"
            return self._advance(session)

    def _iphone_status(self, args: dict[str, Any]) -> dict[str, Any]:
        session = self._get_session(args, "iphone_status")
        if not session.lock.acquire(timeout=self.step_budget_s + 5 if self.step_budget_s > 0 else 30):
            return {"session_id": session.session_id, "status": "running", "steps": [],
                    "total_steps": len(session.state.steps), "note": "another call is driving this session"}
        try:
            if session.status == "running":
                return self._advance(session)
            if session.result is None:
                raise _ToolError(f"session {session.session_id} has no result yet")
            return self._result_payload(session, session.result, len(session.result.steps))
        finally:
            session.lock.release()

    def _iphone_cancel(self, args: dict[str, Any]) -> dict[str, Any]:
        session_id = args.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            raise _RPCError(-32602, "iphone_cancel requires 'session_id'")
        with self._sessions_lock:
            session = self.sessions.pop(session_id, None)
            if session is not None:
                session.status = "cancelled"
                self._cancelled.add(session_id)
        if session is None:
            raise _ToolError(f"unknown session: {session_id}")
        return {"session_id": session_id, "status": "cancelled", "cancelled": True}


def serve(host: str = "127.0.0.1", port: int = 8787, token: str | None = None, **kwargs: Any) -> None:
    server = PhonerefMCPServer(host=host, port=port, token=token, **kwargs)
    server.serve_forever()
