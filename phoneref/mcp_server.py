"""Stdlib Streamable HTTP MCP server for phoneref (`phoneref mcp`).

Transport: MCP Streamable HTTP, handshake era (protocol 2024-11-05 .. 2025-11-25).
Spec: https://modelcontextprotocol.io/specification/2025-11-25/basic/transports
Requests stamped with the stateless 2026-07-28 revision get HTTP 400 + JSON-RPC
-32022 listing the supported versions, which tells modern clients to fall back
to the initialize handshake (spec-defined behaviour).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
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

DEFAULT_REQUEST_TIMEOUT_S = 30.0  # per-socket read timeout: slowloris / idle keep-alive
DEFAULT_MAX_CONNECTIONS = 32
DEFAULT_LOCAL_CONFIRM_TIMEOUT_S = 45.0
MAX_TRANSPORT_SESSIONS = 1024
MIN_TOKEN_LENGTH = 32
LOOPBACK_HOSTS = ("127.0.0.1", "::1", "localhost")
BATCHLESS_PROTOCOL = "2025-06-18"  # JSON-RPC batching was removed in this revision

# Taps on elements whose label or id starts a word with one of these cues need the user's OK first
# (deny by default: over-asking is cheap, an unwanted send/delete/payment is not).
DESTRUCTIVE_CUES = (
    "delete", "send", "trash", "remove", "destroy", "erase", "discard", "wipe", "clear all", "reset",
    "post", "reply", "forward", "share", "publish", "tweet", "upload", "invite",
    "call", "facetime", "dial",
    "pay", "buy", "purchase", "order", "checkout", "check out", "transfer", "donate", "subscribe", "book",
    "archive", "block", "report", "unsubscribe", "unfollow", "unfriend", "leave", "decline", "accept",
    "sign out", "log out", "logout", "signout", "factory", "confirm", "submit", "approve",
)
_CUE_RE = re.compile(r"\b(" + "|".join(re.escape(c) for c in DESTRUCTIVE_CUES) + r")", re.I)
# Horizontal swipes in these apps' lists trigger delete/archive/flag swipe actions.
SWIPE_GATED_APPS = (
    "com.apple.mobilemail", "com.apple.MobileSMS", "com.apple.MobileAddressBook", "com.apple.mobilecal",
    "com.apple.mobilenotes", "com.apple.mobilephone",
)
_APP_DISPLAY_NAMES = {
    "com.apple.mobilemail": ("mail",),
    "com.apple.mobilesms": ("messages", "imessage", "sms"),
    "com.apple.mobileaddressbook": ("contacts",),
    "com.apple.mobilecal": ("calendar",),
    "com.apple.mobilenotes": ("notes",),
    "com.apple.mobilephone": ("phone",),
}


def _app_matches(app: str, bundles: tuple[str, ...]) -> bool:
    """True if `app` (bundle id, display name, or a status line mixing both) names one of `bundles`."""
    blob = (app or "").strip().lower()
    if not blob:
        return False
    words = set(re.findall(r"[a-z0-9]+", blob))
    for b in bundles:
        b = b.lower()
        if b in blob:
            return True
        if any(name in words for name in _APP_DISPLAY_NAMES.get(b, ())):
            return True
    return False


def _words(text: str) -> str:
    """'MailDeleteButton' / 'mail_delete-btn' -> 'mail delete button' so cues match id words."""
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text or "")
    return re.sub(r"[_\-.]+", " ", text)

_RESULT_NOTE = (
    "Result JSON fields: session_id, status (running | waiting_for_user | completed | failed | cancelled), "
    "question, confirmation and confirmation_id (when waiting_for_user), summary, steps (this call's steps), "
    "total_steps, last_screen."
)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "iphone_do",
        "title": "Do a task on the iPhone",
        "description": (
            "Start a task on the user's iPhone and run it. Returns when the task is completed or failed, "
            "when the phone agent asks the user a question (status waiting_for_user: ask the user, then call "
            "iphone_reply), or when this call's time budget runs out (status running: call iphone_status with "
            "the session_id to continue). Destructive or outbound actions (delete, send, post, pay, call, ...) "
            "come back as a waiting_for_user confirmation first. One task runs per phone at a time: while "
            "one is active this returns a busy error with its active_session_id. " + _RESULT_NOTE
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
            "Deliver the user's answer to a session in status waiting_for_user and resume it. For an "
            "ordinary question pass the answer in 'reply'. For a destructive-action confirmation "
            "(confirmation: true) the action runs only with confirm: true and the result's confirmation_id; "
            "anything else declines it. Ask the user before confirming. " + _RESULT_NOTE
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "reply": {"type": "string", "description": "The user's answer, verbatim (ordinary questions)."},
                "confirm": {"type": "boolean", "description": "Confirmations only: true allows the action."},
                "confirmation_id": {"type": "string", "description": "Confirmations only: from the result."},
            },
            "required": ["session_id"],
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


def _element_sig(snapshot, ref: Any) -> tuple[str, str, str] | None:
    el = (getattr(snapshot, "refs", None) or {}).get(str(ref or ""))
    return None if el is None else (el.kind, el.label, el.element_id)


class SafetyGate:
    """Wrap a policy: risky actions become a confirmation (ask_user) first.

    The decision is structured, never parsed from free text: the server sets `decision`
    (True only for a matching confirm) before resuming. On approval the gate re-checks the
    action against the fresh snapshot the server takes at every resume: the same element
    (kind, label, id) must still be on the same screen, else it asks again or drops it.
    """

    def __init__(self, policy: Any) -> None:
        self.policy = policy
        self.pending: dict[str, Any] | None = None
        self.decision: bool | None = None

    @property
    def confirmation_id(self) -> str:
        return self.pending["id"] if self.pending else ""

    @staticmethod
    def risk(tool: str, args: dict[str, Any], snapshot) -> str:
        if snapshot is None:
            return ""
        screen = getattr(snapshot, "screen", "")
        app = getattr(snapshot, "bundle_id", "") or ""
        if tool == "tap":
            el = (getattr(snapshot, "refs", None) or {}).get(str(args.get("ref", "")))
            if el is None:
                return ""  # unknown ref: the backend rejects it, nothing gets tapped
            if not el.label.strip():
                return f'tap an unlabeled {el.kind or "element"} ({args.get("ref")}, id "{el.element_id}") on {screen}'
            if _CUE_RE.search(f"{el.label} {_words(el.element_id)}"):
                return f'tap "{el.label}" ({args.get("ref")}) on {screen}'
        if tool == "type" and args.get("submit"):
            return f'type and submit "{str(args.get("text", ""))[:80]}" on {screen} ({app})'
        if tool == "swipe" and args.get("direction") in ("left", "right") and _app_matches(app, SWIPE_GATED_APPS):
            return f'swipe {args.get("direction")} on {screen} ({app}), which can delete or archive an item'
        return ""

    def _ask(self, tool: str, args: dict[str, Any], snapshot, what: str, prefix: str = "") -> tuple[str, dict]:
        self.pending = {
            "id": uuid.uuid4().hex, "tool": tool, "args": dict(args), "what": what,
            "sig": _element_sig(snapshot, args.get("ref")),
            "screen": getattr(snapshot, "screen", ""), "app": getattr(snapshot, "bundle_id", ""),
        }
        return ("ask_user", {"question": f"Safety check: {prefix}the phone agent wants to {what}. This may delete, "
                                         "send, buy or change something. Allow it?"})

    def _recheck(self, pending: dict[str, Any], snapshot):
        """Approved action against the current screen: ('run', action) | ('ask', action) | ('gone', None)."""
        tool, args = pending["tool"], dict(pending["args"])
        if snapshot is None:
            return "gone", None
        same_place = (snapshot.screen, snapshot.bundle_id) == (pending["screen"], pending["app"])
        if pending["sig"] is None:  # swipe: the screen must not have changed
            return ("run" if same_place else "ask"), (tool, args)
        matches = [r for r, el in snapshot.refs.items() if (el.kind, el.label, el.element_id) == pending["sig"]]
        if len(matches) != 1:
            return "gone", None
        if matches[0] == args.get("ref") and same_place:
            return "run", (tool, args)
        args["ref"] = matches[0]
        return "ask", (tool, args)

    def __call__(self, task: str, snapshot, history: list[StepRecord]):
        if self.pending is not None:
            pending, self.pending = self.pending, None
            approved, self.decision = self.decision is True, None
            if approved:
                verdict, action = self._recheck(pending, snapshot)
                if verdict == "run":
                    return action
                if verdict == "ask":
                    tool, args = action
                    return self._ask(tool, args, snapshot, self.risk(tool, args, snapshot) or pending["what"],
                                     prefix="the screen changed since the last check; ")
                # Target gone: tell the wrapped policy instead of tapping whatever is there now.
                if history and history[-1].asked_user:
                    history = history[:-1] + [replace(history[-1], observation=(
                        "USER_REPLY: approved, but the screen changed and the target is gone; "
                        "the action was NOT performed"))]
            # Declined: the wrapped policy sees the confirmation and the answer in history.
        tool, args = self.policy(task, snapshot, history)
        args = dict(args or {})
        what = self.risk(tool, args, snapshot)
        if what:
            return self._ask(tool, args, snapshot, what)
        return (tool, args)


class _SessionCancelled(PolicyTransportError):
    """Raised between steps once iphone_cancel was called (re-raised by _run_state)."""


class _Cancellable:
    """Policy wrapper: checks the session's cancel flag before every step."""

    def __init__(self, policy: Any, event: threading.Event) -> None:
        self.policy = policy
        self.event = event

    def __call__(self, task: str, snapshot, history):
        if self.event.is_set():
            raise _SessionCancelled("cancelled")
        return self.policy(task, snapshot, history)


ACTIVE = ("running", "waiting_for_user")
FINISHED = ("completed", "failed", "cancelled")


@dataclass
class _Session:
    session_id: str
    task: str
    state: _RunnerState
    gate: SafetyGate | None = None
    status: str = "running"  # running | waiting_for_user | completed | failed | cancelled
    lock: threading.Lock = field(default_factory=threading.Lock)
    cancel: threading.Event = field(default_factory=threading.Event)
    pending_question: str = ""
    confirmation: bool = False
    result: EpisodeResult | None = None
    last_seen: float = field(default_factory=time.monotonic)

    @property
    def active(self) -> bool:
        return self.status in ACTIVE and not self.cancel.is_set()


class _RPCError(Exception):
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


class _ToolError(Exception):
    """Tool-level failure: returned as a result with isError=true so the model can react."""

    def __init__(self, message: str, **data: Any) -> None:
        super().__init__(message)
        self.data = data


class _BodyError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _err(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    e: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        e["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": e}


def _default_allowed_origins() -> list[str]:
    raw = os.environ.get("PHONEREF_MCP_ALLOWED_ORIGINS", "")
    return [o.strip().rstrip("/").lower() for o in raw.split(",") if o.strip()]


def _default_public_hosts() -> list[str]:
    raw = os.environ.get("PHONEREF_MCP_PUBLIC_HOST", "")
    return [h.strip().lower() for h in raw.split(",") if h.strip()]


def osascript_confirmer(timeout_s: float = DEFAULT_LOCAL_CONFIRM_TIMEOUT_S) -> Callable[[str], bool]:
    """Native dialog on the host Mac; only its Allow button approves. Timeout, Deny or any error deny.

    The text goes in as an argv item, never spliced into AppleScript source (screen labels are untrusted).
    """
    import subprocess

    script = [
        "on run argv",
        f'display dialog (item 1 of argv) with title "phoneref: approve phone action" '
        f'buttons {{"Deny", "Allow"}} default button "Deny" cancel button "Deny" with icon caution '
        f"giving up after {max(1, int(timeout_s))}",
        'if gave up of result then return "timeout"',
        "return button returned of result",
        "end run",
    ]

    def confirm(text: str) -> bool:
        args = ["osascript"]
        for line in script:
            args += ["-e", line]
        try:
            out = subprocess.run(args + ["--", text[:900]], capture_output=True, text=True,
                                 timeout=timeout_s + 10)
        except Exception:  # noqa: BLE001
            return False
        return out.returncode == 0 and out.stdout.strip() == "Allow"

    return confirm


class _QuietHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    max_connections = DEFAULT_MAX_CONNECTIONS

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._conn_slots = threading.BoundedSemaphore(self.max_connections)

    def process_request(self, request, client_address):  # noqa: ANN001
        # Cap concurrent connections (one thread each): slow or idle clients can't exhaust threads.
        if not self._conn_slots.acquire(blocking=False):
            try:
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._conn_slots.release()
            raise

    def process_request_thread(self, request, client_address):  # noqa: ANN001
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._conn_slots.release()

    def handle_error(self, request, client_address):  # noqa: ANN001
        import sys

        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, BrokenPipeError, TimeoutError, OSError)):
            return  # client closed / timed out a keep-alive connection: normal for remote MCP clients
        super().handle_error(request, client_address)


class PhonerefMCPServer:
    """ThreadingHTTPServer-based MCP server; bind port 0 for ephemeral tests."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8787,
        token: str | None = None,
        *,
        allow_no_auth: bool = False,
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
        confirm_mode: str | None = None,
        local_confirmer: Callable[[str], bool] | None = None,
        allowed_origins: list[str] | None = None,
        public_hosts: list[str] | None = None,
        request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
        max_connections: int = DEFAULT_MAX_CONNECTIONS,
        transport_ttl_s: float = SESSION_IDLE_TTL_S,
        access_log: bool = False,
    ) -> None:
        if not token:
            if not allow_no_auth:
                raise ValueError("refusing to start without a bearer token (pass allow_no_auth=True for loopback-only)")
            if host not in ("127.0.0.1", "::1"):
                raise ValueError(f"no-auth mode is loopback-only (127.0.0.1 or ::1), not {host!r}")
            token = None
        self.host = host
        self._requested_port = port
        self.token = token
        self.backend_factory = backend_factory or make_backend
        self._backend_instance = backend
        self._shared_backend: Any = None
        self._backend_lock = threading.Lock()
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
        confirm_mode = (confirm_mode or os.environ.get("PHONEREF_MCP_CONFIRM", "") or "remote").strip().lower()
        if confirm_mode not in ("remote", "local"):
            raise ValueError(f"PHONEREF_MCP_CONFIRM must be 'remote' or 'local', not {confirm_mode!r}")
        self.confirm_mode = confirm_mode
        self.local_confirmer = local_confirmer or osascript_confirmer(
            _env_float("PHONEREF_MCP_CONFIRM_TIMEOUT_S", DEFAULT_LOCAL_CONFIRM_TIMEOUT_S))
        self.allowed_origins = [o.rstrip("/").lower() for o in (
            allowed_origins if allowed_origins is not None else _default_allowed_origins())]
        self.public_hosts = [h.lower() for h in (public_hosts if public_hosts is not None else _default_public_hosts())]
        self.transport_ttl_s = transport_ttl_s
        self.access_log = access_log
        self.sessions: dict[str, _Session] = {}
        self._sessions_lock = threading.Lock()
        # Transport sessions (Mcp-Session-Id) -> [negotiated protocol version, last_seen].
        self.transport_sessions: dict[str, list[Any]] = {}
        # One physical phone: never interleave two sessions' steps.
        self._device_lock = threading.Lock()
        server_self = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            server_version = "phoneref-mcp/" + SERVER_VERSION
            timeout = request_timeout_s  # socket timeout: slow headers/bodies and idle keep-alives get dropped

            def log_message(self, format, *args):  # noqa: A002
                pass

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

            def _reject(self, status: int, obj: Any, headers: dict[str, str] | None = None) -> None:
                """Answer without trusting the body: drain at most the cap, then close the connection.

                Closing (rather than keeping alive) means an unread body can never be parsed as the next
                request on a pooled connection (cloudflared reuses origin connections across clients).
                """
                try:
                    self._read_body()
                except (_BodyError, OSError, ValueError):
                    pass
                self.close_connection = True
                self._send_json(status, obj, {**(headers or {}), "Connection": "close"})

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

            def _host_ok(self) -> bool:
                """DNS-rebinding guard: Host must be loopback (bound port) or a configured public hostname."""
                raw = (self.headers.get("Host") or "").strip().lower()
                if not raw:
                    return False
                m = re.fullmatch(r"\[([0-9a-f:]+)\](?::(\d+))?|([^:\[\]]+)(?::(\d+))?", raw)
                if not m:
                    return False
                name = m.group(1) or m.group(3)
                port = m.group(2) or m.group(4)
                if name in LOOPBACK_HOSTS:
                    return port is None or port == str(server_self.port)
                if name in server_self.public_hosts:
                    return port in (None, "443", "80")
                return False

            def _origin_ok(self) -> bool:
                origin = self.headers.get("Origin")
                if not origin:
                    return True  # non-browser clients (server-to-server) send none
                o = origin.rstrip("/").lower()
                if o in server_self.allowed_origins or "*" in server_self.allowed_origins:
                    return True
                host = (urlparse(o).hostname or "")
                return host in LOOPBACK_HOSTS or (host in server_self.public_hosts and o.startswith("https://"))

            def _auth_ok(self) -> bool:
                token = server_self.token
                if token is None:
                    return True  # explicit --no-auth, loopback-only (enforced in __init__)
                scheme, _, cred = self.headers.get("Authorization", "").strip().partition(" ")
                return scheme.lower() == "bearer" and hmac.compare_digest(
                    cred.strip().encode("utf-8"), token.encode("utf-8"))

            def _guard(self) -> bool:
                """Host (421), Origin (403), bearer auth (401), all before the body is read."""
                if not self._host_ok():
                    self._reject(421, {"error": "misdirected request: unknown Host"})
                    return False
                if not self._origin_ok():
                    self._reject(403, {"error": "forbidden origin"})
                    return False
                if not self._auth_ok():
                    self._reject(401, {"error": "unauthorized"},
                                 {"WWW-Authenticate": 'Bearer realm="phoneref", error="invalid_token"'})
                    return False
                return True

            def _read_body(self, cap: int = MAX_BODY_BYTES) -> bytes:
                """Read a request body of at most `cap` bytes. Raises _BodyError(400/413/501)."""
                te = self.headers.get("Transfer-Encoding")
                if te is not None:
                    if te.strip().lower() != "chunked":
                        raise _BodyError(501, "unsupported Transfer-Encoding")
                    chunks, total = [], 0
                    while True:
                        line = self.rfile.readline(66)
                        if not line.endswith(b"\n"):
                            raise _BodyError(400, "bad chunk size line")
                        size_s = line.split(b";", 1)[0].strip()
                        if not re.fullmatch(rb"[0-9A-Fa-f]{1,8}", size_s):
                            raise _BodyError(400, "bad chunk size")
                        size = int(size_s, 16)
                        if size == 0:
                            for _ in range(64):  # trailers, bounded
                                if self.rfile.readline(1024) in (b"\r\n", b"\n", b""):
                                    break
                            else:
                                raise _BodyError(400, "too many trailers")
                            return b"".join(chunks)
                        if size > cap - total:
                            raise _BodyError(413, "payload too large")
                        data = self.rfile.read(size)
                        if len(data) != size:
                            raise _BodyError(400, "truncated chunk")
                        total += size
                        chunks.append(data)
                        if self.rfile.readline(3) not in (b"\r\n", b"\n"):
                            raise _BodyError(400, "bad chunk terminator")
                raw = (self.headers.get("Content-Length") or "0").strip()
                if not re.fullmatch(r"\d{1,12}", raw):
                    raise _BodyError(400, "invalid Content-Length")
                length = int(raw)
                if length > cap:
                    raise _BodyError(413, "payload too large")
                data = self.rfile.read(length) if length else b""
                if len(data) != length:
                    raise _BodyError(400, "truncated body")
                return data

            def _body_or_reject(self) -> bytes | None:
                try:
                    return self._read_body()
                except _BodyError as exc:
                    self.close_connection = True
                    self._send_json(exc.status, _err(None, -32600, exc.message), {"Connection": "close"})
                    return None

            # -- routes --------------------------------------------------
            def do_OPTIONS(self):
                # No CORS: browser pages are not supported clients. Answer cleanly instead of 501.
                self._reject(405, {"error": "method not allowed"}, {"Allow": "GET, POST, DELETE"})

            def do_GET(self):
                path = self._path()
                if path == "/health":
                    if self._body_or_reject() is not None:
                        self._send_json(200, {"status": "ok"})
                    return
                if path != "/mcp":
                    self._reject(404, {"error": "not found"})
                    return
                if not self._guard() or self._body_or_reject() is None:
                    return
                # No server-initiated SSE stream: spec allows 405 here.
                self._send_json(405, {"error": "method not allowed"}, {"Allow": "POST, DELETE"})

            def do_DELETE(self):
                if self._path() != "/mcp":
                    self._reject(404, {"error": "not found"})
                    return
                if not self._guard() or self._body_or_reject() is None:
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
                path = self._path()
                if path == "/health":
                    if self._body_or_reject() is not None:
                        self._send_json(200, {"status": "ok"})
                    return
                if path != "/mcp":
                    self._reject(404, {"error": "not found"})
                    return
                if not self._guard():
                    return
                raw = self._body_or_reject()
                if raw is None:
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
                req_id = first.get("id") if isinstance(first, dict) else None
                if hdr_version and hdr_version not in SUPPORTED_PROTOCOL_VERSIONS and not is_init:
                    self._send_json(400, _err(req_id, UNSUPPORTED_PROTOCOL_VERSION,
                                              f"unsupported protocol version {hdr_version}",
                                              {"supported": list(SUPPORTED_PROTOCOL_VERSIONS), "requested": hdr_version}))
                    return

                # Transport session: optional for us, but an unknown/terminated id MUST get 404.
                sid = self.headers.get("Mcp-Session-Id")
                negotiated = None
                if sid and not is_init:
                    negotiated = server_self._touch_transport(sid)
                    if negotiated is None:
                        self._send_json(404, _err(None, -32001, "session not found; re-initialize"))
                        return
                    if hdr_version and hdr_version != negotiated:
                        self._send_json(400, _err(req_id, -32600,
                                                  f"MCP-Protocol-Version {hdr_version} does not match the "
                                                  f"negotiated version {negotiated}"))
                        return

                if isinstance(payload, list):  # JSON-RPC batch: 2025-03-26 only
                    if not payload:
                        self._send_json(400, _err(None, -32600, "empty batch"))
                        return
                    version = negotiated or hdr_version or (
                        first.get("params", {}).get("protocolVersion") if is_init and isinstance(first.get("params"), dict) else None
                    ) or LATEST_PROTOCOL_VERSION
                    if str(version) >= BATCHLESS_PROTOCOL:
                        self._send_json(400, _err(None, -32600, f"JSON-RPC batches are not supported in protocol {version}"))
                        return
                    results, batch_headers = [], {}
                    for item in payload:
                        r, h = server_self._handle(item)
                        batch_headers.update(h)
                        if r is not None:
                            results.append(r)
                    if not results:
                        self._send(202, headers=batch_headers)
                        return
                    self._send_rpc(results, batch_headers)
                    return
                result, extra_headers = server_self._handle(payload)
                if result is None:  # notification or client response: 202, no body
                    self._send(202)
                    return
                self._send_rpc(result, extra_headers)

        self._httpd = _QuietHTTPServer((host, port), Handler)
        self._httpd._conn_slots = threading.BoundedSemaphore(max(1, max_connections))
        self._thread: threading.Thread | None = None
        self._serving = False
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
        self._serving = True
        try:
            self._httpd.serve_forever()
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        for s in list(self.sessions.values()):
            s.cancel.set()
        if self._thread is not None or self._serving:  # BaseServer.shutdown() hangs if never served
            try:
                self._httpd.shutdown()
            except Exception:
                pass
        self._serving = False
        try:
            self._httpd.server_close()
        except Exception:
            pass
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        self._close_backend()

    close = shutdown
    stop = shutdown

    def __enter__(self) -> "PhonerefMCPServer":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.shutdown()

    # ------------------------------------------------------------------
    def _backend(self):
        """The one backend for the device, created on first use and shared by every session."""
        if self._backend_instance is not None:
            return self._backend_instance
        with self._backend_lock:
            if self._shared_backend is None:
                factory = self.backend_factory or _default_backend_factory
                self._shared_backend = factory()
            return self._shared_backend

    def _close_backend(self) -> None:
        with self._backend_lock:
            backend, self._shared_backend = self._shared_backend, None
        close = getattr(backend, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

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
    def _purge_transport(self, now: float) -> None:
        """Caller holds _sessions_lock."""
        ts = self.transport_sessions
        for sid, (_v, seen) in list(ts.items()):
            if now - seen > self.transport_ttl_s:
                del ts[sid]
        if len(ts) >= MAX_TRANSPORT_SESSIONS:  # evict least recently used
            for sid, _ in sorted(ts.items(), key=lambda kv: kv[1][1])[: len(ts) - MAX_TRANSPORT_SESSIONS + 1]:
                del ts[sid]

    def _touch_transport(self, sid: str) -> str | None:
        now = time.monotonic()
        with self._sessions_lock:
            self._purge_transport(now)
            entry = self.transport_sessions.get(sid)
            if entry is None:
                return None
            entry[1] = now
            return entry[0]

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
                now = time.monotonic()
                with self._sessions_lock:
                    self._purge_transport(now)
                    self.transport_sessions[sid] = [version, now]
                headers["Mcp-Session-Id"] = sid
                result: Any = {
                    "protocolVersion": version,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "phoneref", "title": "phoneref iPhone control", "version": SERVER_VERSION},
                    "instructions": (
                        "Drive the user's iPhone with iphone_do. When a result has status waiting_for_user, ask the "
                        "user the question and pass their answer to iphone_reply. A confirmation (confirmation: true) "
                        "is approved only by iphone_reply with confirm: true and its confirmation_id, after the user "
                        "agreed. When it has status running, call iphone_status to continue."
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
            msg = {"error": str(exc), **exc.data}
            return {"content": [{"type": "text", "text": json.dumps(msg)}], "structuredContent": msg, "isError": True}
        return {"content": [{"type": "text", "text": json.dumps(payload)}], "structuredContent": payload, "isError": False}

    # ------------------------------------------------------------------
    @staticmethod
    def _steps_payload(steps: list[StepRecord]) -> list[dict[str, Any]]:
        return [s.to_dict() for s in steps]

    def _base_payload(self, session: _Session, new_from: int) -> dict[str, Any]:
        return {
            "session_id": session.session_id,
            "steps": self._steps_payload(session.state.steps[new_from:]),
            "total_steps": len(session.state.steps),
            "max_steps": session.state.max_steps,
            "last_screen": session.state.snapshot.screen if session.state.snapshot else "",
        }

    def _result_payload(self, session: _Session, result: EpisodeResult, new_from: int) -> dict[str, Any]:
        base = self._base_payload(session, new_from)
        if session.cancel.is_set() and session.status != "completed":
            session.status = "cancelled"
            return {**base, "status": "cancelled", "summary": "cancelled"}
        if result.waiting_for_user:
            session.status = "waiting_for_user"
            session.pending_question = result.pending_question
            session.confirmation = bool(session.gate and session.gate.pending)
            out = {**base, "status": "waiting_for_user", "question": result.pending_question,
                   "confirmation": session.confirmation}
            if session.confirmation:
                if self.confirm_mode == "local":
                    out["approval"] = "local"
                    out["next"] = ("this action can only be approved on the host Mac: call iphone_reply with this "
                                   "session_id and a native dialog will ask there")
                else:
                    out["confirmation_id"] = session.gate.confirmation_id  # type: ignore[union-attr]
                    out["next"] = ("ask the user; if they agree call iphone_reply with confirm: true and this "
                                   "confirmation_id, otherwise with confirm: false")
            return out
        if result.paused:
            session.status = "running"
            return {**base, "status": "running", "summary": result.summary,
                    "next": "call iphone_status with this session_id to continue"}
        if result.completed:
            session.status = "completed"
            return {**base, "status": "completed", "summary": result.summary}
        session.status = "failed"
        return {**base, "status": "failed", "summary": result.summary, "loop_detected": result.loop_detected}

    def _deadline(self) -> float:
        return time.monotonic() + (self.step_budget_s if self.step_budget_s > 0 else 30.0)

    def _advance(self, session: _Session, deadline: float | None = None) -> dict[str, Any]:
        """Run the session until `deadline` (lock wait included). Caller holds session.lock."""
        t0 = time.monotonic()
        start = len(session.state.steps)
        deadline = deadline if deadline is not None else self._deadline()
        session.state.deadline = deadline if self.step_budget_s > 0 else None
        if not self._device_lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            session.last_seen = time.monotonic()
            return {**self._base_payload(session, start), "status": session.status,
                    "note": "the phone is still finishing another call; call iphone_status to continue"}
        try:
            # Always act on the current screen: it may have changed while the session was waiting.
            session.state.snapshot = None
            result = _run_state(session.state)
        except _SessionCancelled:
            session.status = "cancelled"
            return {**self._base_payload(session, start), "status": "cancelled", "summary": "cancelled"}
        except PolicyTransportError as exc:
            session.status = "running"  # transient: the same session can be resumed with iphone_status
            if self.access_log:
                print(
                    f"{time.strftime('%H:%M:%S')} mcp-turn sid={session.session_id[:8]} "
                    f"status=transport_error dt={time.monotonic() - t0:.2f}s",
                    flush=True,
                )
            raise _ToolError(f"model endpoint error (retry with iphone_status): {exc}",
                             session_id=session.session_id, status="running")
        except Exception as exc:  # noqa: BLE001
            session.status = "failed"
            if self.access_log:
                print(
                    f"{time.strftime('%H:%M:%S')} mcp-turn sid={session.session_id[:8]} "
                    f"status=internal_error dt={time.monotonic() - t0:.2f}s err={type(exc).__name__}",
                    flush=True,
                )
            raise _ToolError(f"internal error: {exc}", session_id=session.session_id, status="failed")
        finally:
            self._device_lock.release()
            session.last_seen = time.monotonic()
        session.result = result
        payload = self._result_payload(session, result, start)
        if self.access_log:
            step_tools = [s.tool + (":err" if s.error else "") for s in session.state.steps[start:]]
            print(
                f"{time.strftime('%H:%M:%S')} mcp-turn sid={session.session_id[:8]} "
                f"status={session.status} steps={len(step_tools)} total={len(session.state.steps)} "
                f"dt={time.monotonic() - t0:.2f}s tools={step_tools}",
                flush=True,
            )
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
        if session is None or session.status == "cancelled" or session.cancel.is_set():
            raise _ToolError(f"unknown or cancelled session: {session_id}", session_id=session_id)
        return session

    def _purge_sessions(self) -> None:
        """Caller holds _sessions_lock."""
        now = time.monotonic()
        for sid, s in list(self.sessions.items()):
            idle = now - s.last_seen
            if (s.status in FINISHED or s.cancel.is_set()) and idle > 60:
                self.sessions.pop(sid, None)
            elif idle > SESSION_IDLE_TTL_S and not s.lock.locked():
                s.cancel.set()
                s.status = "cancelled"
                self.sessions.pop(sid, None)

    def _lock_session(self, session: _Session) -> None:
        if not session.lock.acquire(timeout=self.step_budget_s + 5 if self.step_budget_s > 0 else 30):
            raise _ToolError("another call is driving this session; try iphone_status again shortly",
                             session_id=session.session_id, status=session.status)

    def _iphone_do(self, args: dict[str, Any]) -> dict[str, Any]:
        deadline = self._deadline()
        task = args.get("task")
        if not isinstance(task, str) or not task.strip():
            raise _RPCError(-32602, "iphone_do requires non-empty 'task'")
        max_steps = args.get("max_steps", DEFAULT_MAX_STEPS)
        try:
            max_steps = int(max_steps)
        except Exception:
            raise _RPCError(-32602, "max_steps must be an integer")
        max_steps = max(1, min(max_steps, self.max_steps_cap))
        policy = self._make_policy(task)
        gate = policy if isinstance(policy, SafetyGate) else None
        session_id = uuid.uuid4().hex
        backend = self._backend()
        with self._sessions_lock:  # busy check, cap and insert are one atomic step
            self._purge_sessions()
            active = [s for s in self.sessions.values() if s.active]
            if active:
                busy = active[0]
                raise _ToolError(
                    f"phone busy: session {busy.session_id} is {busy.status}; continue it (iphone_status / "
                    "iphone_reply) or cancel it with iphone_cancel first",
                    busy=True, active_session_id=busy.session_id, active_status=busy.status)
            if len(self.sessions) >= max(1, self.max_sessions):
                raise _ToolError(f"too many open sessions ({len(self.sessions)}); try again in a minute")
            cancel = threading.Event()
            state = _RunnerState(backend=backend, task=task, policy_fn=_Cancellable(policy, cancel),
                                 max_steps=max_steps)
            session = _Session(session_id=session_id, task=task, state=state, gate=gate, cancel=cancel)
            self.sessions[session_id] = session
            session.lock.acquire()  # nobody else can see the session before its first run starts
        try:
            return self._advance(session, deadline)
        finally:
            session.lock.release()

    def _iphone_reply(self, args: dict[str, Any]) -> dict[str, Any]:
        session = self._get_session(args, "iphone_reply")
        self._lock_session(session)
        try:
            if session.status != "waiting_for_user" or session.cancel.is_set():
                hint = " (use iphone_status to continue it)" if session.status == "running" else ""
                raise _ToolError(f"session {session.session_id} is not waiting for the user: {session.status}{hint}",
                                 session_id=session.session_id, status=session.status)
            if session.confirmation and session.gate is not None and session.gate.pending:
                if self.confirm_mode == "local":
                    # Only the human at the host Mac can approve; remote confirm is ignored.
                    try:
                        approved = bool(self.local_confirmer(
                            f"The phone agent wants to {session.gate.pending['what']}.\n\nTask: {session.task[:200]}"))
                    except Exception:  # noqa: BLE001
                        approved = False
                else:
                    cid = args.get("confirmation_id")
                    approved = (args.get("confirm") is True and isinstance(cid, str)
                                and hmac.compare_digest(cid.encode(), session.gate.confirmation_id.encode()))
                session.gate.decision = approved
                observation = "USER_REPLY: approved" if approved else "USER_REPLY: declined; do not do that"
            else:
                reply = args.get("reply")
                if reply is None:
                    raise _ToolError("iphone_reply needs 'reply' with the user's answer",
                                     session_id=session.session_id, status=session.status)
                if not isinstance(reply, str):
                    reply = json.dumps(reply)
                observation = f"USER_REPLY: {reply}"
            # Feed the answer into the last ask_user observation for the policy.
            if session.state.steps and session.state.steps[-1].asked_user:
                session.state.steps[-1].observation = observation
            return self._advance(session)
        finally:
            session.lock.release()

    def _iphone_status(self, args: dict[str, Any]) -> dict[str, Any]:
        deadline = self._deadline()
        session = self._get_session(args, "iphone_status")
        if not session.lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            return {"session_id": session.session_id, "status": session.status, "steps": [],
                    "total_steps": len(session.state.steps), "note": "another call is driving this session"}
        try:
            if session.status == "running":
                return self._advance(session, deadline)
            if session.result is None:
                raise _ToolError(f"session {session.session_id} has no result yet", session_id=session.session_id)
            return self._result_payload(session, session.result, len(session.result.steps))
        finally:
            session.lock.release()

    def _iphone_cancel(self, args: dict[str, Any]) -> dict[str, Any]:
        session_id = args.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            raise _RPCError(-32602, "iphone_cancel requires 'session_id'")
        with self._sessions_lock:
            session = self.sessions.get(session_id)
        if session is None:
            raise _ToolError(f"unknown session: {session_id}", session_id=session_id)
        if session.status in ("completed", "failed"):
            return {"session_id": session_id, "status": session.status, "cancelled": False}
        session.cancel.set()  # a run in flight stops before its next step
        if session.lock.acquire(timeout=self.step_budget_s + 5 if self.step_budget_s > 0 else 30):
            try:
                if session.status != "completed":
                    session.status = "cancelled"
                session.last_seen = time.monotonic()
            finally:
                session.lock.release()
        return {"session_id": session_id, "status": "cancelled", "cancelled": True}


def serve(host: str = "127.0.0.1", port: int = 8787, token: str | None = None, **kwargs: Any) -> None:
    server = PhonerefMCPServer(host=host, port=port, token=token, **kwargs)
    server.serve_forever()
