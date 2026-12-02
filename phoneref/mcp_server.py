"""Stdlib Streamable HTTP MCP server for phoneref (`phoneref mcp`)."""

from __future__ import annotations

from dataclasses import dataclass, field
import hmac
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import uuid
from typing import Any, Callable

from phoneref.runner import (
    EpisodeResult,
    ScriptedPolicy,
    StepRecord,
    _RunnerState,
    _run_state,
    write_trace_jsonl,
)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "iphone_do",
        "description": "Start a phone task session and run it until completion or until the agent asks the user a question.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "Task to perform on the phone."},
                "max_steps": {"type": "integer", "description": "Maximum steps.", "default": 20},
            },
            "required": ["task"],
        },
    },
    {
        "name": "iphone_reply",
        "description": "Deliver the user's answer to a waiting session and resume execution.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "reply": {"type": "string"},
            },
            "required": ["session_id", "reply"],
        },
    },
    {
        "name": "iphone_cancel",
        "description": "Cancel an active or waiting session cleanly.",
        "inputSchema": {
            "type": "object",
            "properties": {"session_id": {"type": "string"}},
            "required": ["session_id"],
        },
    },
]


def _default_backend_factory():
    from phoneref.cli import _make_backend

    return _make_backend("sim")


def _default_policy(task: str):
    calls = {"n": 0}

    def policy(task_: str, snapshot, history):
        calls["n"] += 1
        if calls["n"] == 1:
            return ("snapshot", {})
        text = (snapshot.text or "")[:200].replace("\n", " | ")
        return ("done", {"summary": f"Snapshot: {text}"})

    return policy


@dataclass
class _Session:
    session_id: str
    task: str
    state: _RunnerState
    status: str = "running"  # running | waiting_for_user | completed | failed | cancelled
    lock: threading.Lock = field(default_factory=threading.Lock)
    pending_question: str = ""
    result: EpisodeResult | None = None


class _RPCError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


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
    ) -> None:
        self.host = host
        self._requested_port = port
        self.token = token
        self.backend_factory = backend_factory or make_backend
        self._backend_instance = backend
        self.policy_fn = policy_fn
        self.policy_factory = policy_factory or make_policy
        self.record_path = record_path
        self.sessions: dict[str, _Session] = {}
        self._sessions_lock = threading.Lock()
        self._cancelled: set[str] = set()
        server_self = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):  # noqa: A002
                pass

            # -- helpers -------------------------------------------------
            def _send_json(self, status: int, obj: Any) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _auth_ok(self) -> bool:
                token = server_self.token
                if not token:
                    return True
                auth = self.headers.get("Authorization", "")
                expected = f"Bearer {token}"
                return hmac.compare_digest(auth, expected)

            def _reject_unauth(self) -> None:
                body = json.dumps({"error": "unauthorized"}).encode("utf-8")
                self.send_response(401)
                self.send_header("WWW-Authenticate", "Bearer")
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            # -- routes --------------------------------------------------
            def do_GET(self):
                if self.path.split("?", 1)[0] == "/health":
                    self._send_json(200, {"status": "ok"})
                    return
                if self.path.split("?", 1)[0] == "/mcp":
                    self._send_json(405, {"error": "method not allowed"})
                    return
                self._send_json(404, {"error": "not found"})

            def do_POST(self):
                path = self.path.split("?", 1)[0]
                if path == "/health":
                    self._send_json(200, {"status": "ok"})
                    return
                if path != "/mcp":
                    self._send_json(404, {"error": "not found"})
                    return
                if not self._auth_ok():
                    self._reject_unauth()
                    return
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    self._send_json(400, {"error": "invalid content-length"})
                    return
                if length < 0:
                    self._send_json(400, {"error": "invalid content-length"})
                    return
                if length > 1_048_576:
                    self._send_json(413, {"error": "payload too large"})
                    return
                raw = self.rfile.read(length) if length else b""
                try:
                    payload = json.loads(raw.decode("utf-8") or "{}")
                except Exception:
                    self._send_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
                    return
                # Batch support: respond to each, join as list.
                if isinstance(payload, list):
                    results = [server_self._handle(item) for item in payload]
                    results = [r for r in results if r is not None]
                    if not results:
                        self.send_response(202)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    self._send_json(200, results if len(results) != 1 else results[0])
                    return
                result = server_self._handle(payload)
                if result is None:
                    self.send_response(202)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self._send_json(200, result)

        self._httpd = ThreadingHTTPServer((host, port), Handler)
        self._httpd.daemon_threads = True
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
                return self.policy_factory(task)  # type: ignore[operator]
            except TypeError:
                return self.policy_factory()  # type: ignore[operator]
        if self.policy_fn is not None:
            if isinstance(self.policy_fn, ScriptedPolicy):
                # Fresh replay per session: copy actions.
                return ScriptedPolicy(list(self.policy_fn.actions))
            return self.policy_fn
        return _default_policy(task)

    # ------------------------------------------------------------------
    def _handle(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(payload, dict):
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "invalid request"}}
        req_id = payload.get("id")
        method = payload.get("method", "")
        params = payload.get("params") or {}
        is_notification = "id" not in payload
        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": params.get("protocolVersion") or "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "phoneref", "version": "0.1.0"},
                }
            elif method == "notifications/initialized":
                return None
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                result = self._call_tool(params)
            elif method and method.startswith("notifications/"):
                return None
            elif method == "ping":
                result = {}
            else:
                raise _RPCError(-32601, f"method not found: {method}")
        except _RPCError as exc:
            if is_notification:
                return None
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": exc.code, "message": exc.message}}
        except Exception as exc:  # noqa: BLE001
            if is_notification:
                return None
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": str(exc)}}
        if is_notification:
            return None
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def _call_tool(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        args = params.get("arguments") or {}
        if name not in ("iphone_do", "iphone_reply", "iphone_cancel"):
            raise _RPCError(-32602, f"unknown tool: {name}")
        if name == "iphone_do":
            payload = self._iphone_do(args)
        elif name == "iphone_reply":
            payload = self._iphone_reply(args)
        else:
            payload = self._iphone_cancel(args)
        return {"content": [{"type": "text", "text": json.dumps(payload)}], "isError": False}

    @staticmethod
    def _steps_payload(steps: list[StepRecord]) -> list[dict[str, Any]]:
        return [s.to_dict() for s in steps]

    def _result_payload(self, session: _Session, result: EpisodeResult) -> dict[str, Any]:
        steps = self._steps_payload(result.steps)
        if result.waiting_for_user:
            session.status = "waiting_for_user"
            session.pending_question = result.pending_question
            return {
                "session_id": session.session_id,
                "status": "waiting_for_user",
                "question": result.pending_question,
                "steps": steps,
            }
        if result.completed:
            session.status = "completed"
            return {
                "session_id": session.session_id,
                "status": "completed",
                "summary": result.summary,
                "steps": steps,
            }
        session.status = "failed"
        return {
            "session_id": session.session_id,
            "status": "failed",
            "summary": result.summary,
            "loop_detected": result.loop_detected,
            "steps": steps,
        }

    def _iphone_do(self, args: dict[str, Any]) -> dict[str, Any]:
        task = args.get("task")
        if not isinstance(task, str) or not task.strip():
            raise _RPCError(-32602, "iphone_do requires non-empty 'task'")
        max_steps = args.get("max_steps", 20)
        try:
            max_steps = int(max_steps)
        except Exception:
            raise _RPCError(-32602, "max_steps must be an integer")
        session_id = uuid.uuid4().hex
        backend = self._make_backend()
        policy = self._make_policy(task)
        state = _RunnerState(backend=backend, task=task, policy_fn=policy, max_steps=max_steps)
        session = _Session(session_id=session_id, task=task, state=state)
        with self._sessions_lock:
            self.sessions[session_id] = session
        with session.lock:
            result = _run_state(state)
            session.result = result
            payload = self._result_payload(session, result)
        if self.record_path is not None:
            try:
                write_trace_jsonl(self.record_path, result)
            except Exception:
                pass
        return payload

    def _iphone_reply(self, args: dict[str, Any]) -> dict[str, Any]:
        session_id = args.get("session_id")
        reply = args.get("reply", "")
        if not isinstance(session_id, str) or not session_id:
            raise _RPCError(-32602, "iphone_reply requires 'session_id'")
        with self._sessions_lock:
            session = self.sessions.get(session_id)
            cancelled = session_id in self._cancelled
        if session is None or cancelled:
            raise _RPCError(-32602, f"unknown or cancelled session: {session_id}")
        with session.lock:
            if session.status == "completed":
                raise _RPCError(-32602, f"session already completed: {session_id}")
            if session.status != "waiting_for_user":
                raise _RPCError(-32602, f"session is not waiting for user: {session_id} ({session.status})")
            # Feed the reply into the last ask_user observation for the policy.
            if session.state.steps and session.state.steps[-1].asked_user:
                session.state.steps[-1].observation = f"USER_REPLY: {reply}"
            result = _run_state(session.state)
            session.result = result
            return self._result_payload(session, result)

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
            raise _RPCError(-32602, f"unknown session: {session_id}")
        return {"session_id": session_id, "status": "cancelled", "cancelled": True}


def serve(host: str = "127.0.0.1", port: int = 8787, token: str | None = None, **kwargs: Any) -> None:
    server = PhonerefMCPServer(host=host, port=port, token=token, **kwargs)
    server.serve_forever()
