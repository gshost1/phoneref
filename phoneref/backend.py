"""Swappable PhoneBackend interface + real iOS `Derrors/iphone-control` adapter."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

from phoneref.schema import resolve_bundle_id, validate_tool_call
from phoneref.tree import INPUT_KINDS, Snapshot, render_snapshot

DEFAULT_IPHONE_CONTROL_BIN = (
    os.environ.get("IPHONE_CONTROL_BIN")
    or shutil.which("iphone-control")
    or str(Path.home() / ".local/bin/iphone-control")
)


class BackendError(RuntimeError):
    """Raised when a backend action fails."""


@dataclass
class StepOutcome:
    """Result of executing one validated @eN tool call on a backend."""

    tool: str
    arguments: dict[str, Any]
    observation: str
    snapshot: Snapshot | None = None
    done: bool = False
    summary: str = ""
    asked_user: bool = False
    question: str = ""
    error: str = ""


class PhoneBackend(ABC):
    """Common interface implemented by both iPhoneSimulator and IphoneControlBackend."""

    @abstractmethod
    def snapshot(self, *, filter_text: str = "") -> Snapshot:
        """Return the current screen as a compact @eN Snapshot."""

    @abstractmethod
    def tap(self, ref: str) -> Snapshot:
        """Tap an interactive element by @eN ref and return the updated Snapshot."""

    @abstractmethod
    def type_text(
        self,
        ref: str,
        text: str,
        *,
        clear: bool = False,
        submit: bool = False,
    ) -> Snapshot:
        """Type text into an input element by @eN ref and return the updated Snapshot."""

    @abstractmethod
    def swipe(self, direction: str) -> Snapshot:
        self._last_typed_sig = None
        """Swipe in one of ('up', 'down', 'left', 'right') and return updated Snapshot."""

    @abstractmethod
    def open_app(self, app: str) -> Snapshot:
        """Launch an app by name or bundle ID and return the updated Snapshot."""

    @abstractmethod
    def back(self) -> Snapshot:
        """Navigate back within the current app and return the updated Snapshot."""

    @abstractmethod
    def home(self) -> Snapshot:
        """Return to the Home Screen and return the updated Snapshot."""

    def execute(
        self,
        tool: str,
        arguments: dict[str, Any] | None = None,
        *,
        user_reply_fn: Any = None,
    ) -> StepOutcome:
        """Validate and dispatch any of the 9 phoneref @eN tools."""
        args = validate_tool_call(tool, arguments)
        if tool == "snapshot":
            snap = self.snapshot(filter_text=args.get("filter", ""))
            return StepOutcome(tool=tool, arguments=args, observation=snap.text, snapshot=snap)
        if tool == "tap":
            snap = self.tap(args["ref"])
            return StepOutcome(tool=tool, arguments=args, observation=snap.text, snapshot=snap)
        if tool == "type":
            snap = self.type_text(
                args["ref"],
                args["text"],
                clear=args.get("clear", False),
                submit=args.get("submit", False),
            )
            return StepOutcome(tool=tool, arguments=args, observation=snap.text, snapshot=snap)
        if tool == "swipe":
            snap = self.swipe(args["direction"])
            return StepOutcome(tool=tool, arguments=args, observation=snap.text, snapshot=snap)
        if tool == "open_app":
            snap = self.open_app(args["app"])
            return StepOutcome(tool=tool, arguments=args, observation=snap.text, snapshot=snap)
        if tool == "back":
            snap = self.back()
            return StepOutcome(tool=tool, arguments=args, observation=snap.text, snapshot=snap)
        if tool == "home":
            snap = self.home()
            return StepOutcome(tool=tool, arguments=args, observation=snap.text, snapshot=snap)
        if tool == "ask_user":
            question = args["question"]
            reply = user_reply_fn(question) if callable(user_reply_fn) else ""
            return StepOutcome(
                tool=tool,
                arguments=args,
                observation=f"USER_REPLY: {reply}" if reply else "WAITING_FOR_USER",
                asked_user=True,
                question=question,
            )
        if tool == "done":
            summary = args["summary"]
            return StepOutcome(
                tool=tool,
                arguments=args,
                observation=f"DONE: {summary}",
                done=True,
                summary=summary,
            )
        raise BackendError(f"Unhandled tool {tool!r}")


class IphoneControlBackend(PhoneBackend):
    """Real iPhone backend wrapping `Derrors/iphone-control mcp` over stdio."""

    def __init__(
        self,
        binary: str = DEFAULT_IPHONE_CONTROL_BIN,
        *,
        lang: str = "en",
        element_limit: int = 150,
        screen_w: int = 393,
        screen_h: int = 852,
    ) -> None:
        self.binary = binary
        self.lang = lang
        self.element_limit = element_limit
        self.screen_w = screen_w
        self.screen_h = screen_h
        self._proc: subprocess.Popen[str] | None = None
        self._next_id = 1
        self._last_snapshot: Snapshot | None = None
        self._keyboard_visible = False
        self._last_typed_sig: tuple[str, str, str, str] | None = None

    def __enter__(self) -> "IphoneControlBackend":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def start(self) -> None:
        if self._proc is not None:
            return
        env = os.environ.copy()
        env["IPHONE_CONTROL_LANG"] = self.lang
        self._proc = subprocess.Popen(
            [self.binary, "mcp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "phoneref", "version": "0.1.0"},
            },
        )
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
            finally:
                self._proc = None

    def _send(self, payload: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            self.start()
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()

    def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        self._send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}})
        assert self._proc is not None and self._proc.stdout is not None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                raise BackendError(f"iphone-control mcp exited unexpectedly: {err.strip()}")
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise BackendError(f"iphone-control error: {msg['error']}")
                return msg["result"]

    def _call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        res = self._request("tools/call", {"name": name, "arguments": arguments or {}})
        texts = [c.get("text", "") for c in res.get("content", []) if c.get("type") == "text"]
        combined = "\n".join(t for t in texts if t)
        if res.get("isError"):
            raise BackendError(f"{name} failed: {combined}")
        return combined

    def _foreground_bundle(self) -> str:
        raw = self._call_tool("iphone_status")
        for line in raw.splitlines():
            if line.lower().startswith("foreground app:"):
                return line.split(":", 1)[1].strip()
        return "unknown"

    def snapshot(self, *, filter_text: str = "") -> Snapshot:
        fg = self._foreground_bundle()
        args: dict[str, Any] = {"limit": self.element_limit}
        if filter_text:
            args["filter"] = filter_text
        raw = self._call_tool("iphone_list_elements", args)
        has_keys = any(line.lstrip().startswith("Key ") for line in raw.splitlines())
        if not filter_text or has_keys:
            self._keyboard_visible = has_keys
        snap = render_snapshot(raw, bundle_id=fg, filter_text=filter_text)
        self._last_snapshot = snap
        return snap

    def _resolve_ref(self, ref: str):
        if self._last_snapshot is None:
            self.snapshot()
        assert self._last_snapshot is not None
        return self._last_snapshot.get(ref)

    def tap(self, ref: str) -> Snapshot:
        el = self._resolve_ref(ref)
        self._last_typed_sig = None
        self._call_tool("iphone_tap", {"x": el.x, "y": el.y})
        time.sleep(0.5)
        return self.snapshot()

    def type_text(
        self,
        ref: str,
        text: str,
        *,
        clear: bool = False,
        submit: bool = False,
    ) -> Snapshot:
        el = self._resolve_ref(ref)
        snap = self._last_snapshot
        inputs_on_screen = [e for e in (snap.elements if snap else []) if e.kind in INPUT_KINDS]
        sig = (snap.bundle_id if snap else "", el.kind, el.label, el.element_id)
        already_focused = (
            not clear
            and self._keyboard_visible
            and el.kind in INPUT_KINDS
            and (len(inputs_on_screen) == 1 or self._last_typed_sig == sig)
        )
        tap_x, tap_y = el.x, el.y
        if not clear and el.value and el.w >= 40:
            # Avoid tapping dead center on non-empty fields: in rich-text composers (Slack @mentions,
            # Mail replies) a center tap selects an existing pill/word so the subsequent paste overwrites it.
            if el.kind in ("SearchField", "TextField"):
                # Single-line fields show a clear (x) button at the right edge; tap left of center instead.
                tap_x = el.x - int(el.w * 0.25)
            else:
                tap_x = el.x + min(el.w // 2 - 12, int(el.w * 0.42))

        # iphone-control has no key-press tool; replace=True empties the field first, submit=True presses Return.
        if already_focused:
            try:
                self._call_tool("iphone_type_text", {"text": text, "replace": False, "submit": submit})
            except BackendError:
                self._call_tool("iphone_tap", {"x": tap_x, "y": tap_y})
                time.sleep(0.3)
                self._call_tool("iphone_type_text", {"text": text, "replace": False, "submit": submit})
        else:
            # Tap to focus: iphone_type_text types into the focused field and fails when no keyboard is up.
            self._call_tool("iphone_tap", {"x": tap_x, "y": tap_y})
            time.sleep(0.3)
            self._call_tool("iphone_type_text", {"text": text, "replace": clear, "submit": submit})
        self._last_typed_sig = None if submit else sig
        time.sleep(0.4)
        return self.snapshot()

    def swipe(self, direction: str) -> Snapshot:
        self._last_typed_sig = None
        cx, cy = self.screen_w // 2, self.screen_h // 2
        if direction == "up":
            coords = (cx, int(self.screen_h * 0.72), cx, int(self.screen_h * 0.28))
        elif direction == "down":
            coords = (cx, int(self.screen_h * 0.28), cx, int(self.screen_h * 0.72))
        elif direction == "left":
            coords = (int(self.screen_w * 0.82), cy, int(self.screen_w * 0.18), cy)
        else:
            coords = (int(self.screen_w * 0.18), cy, int(self.screen_w * 0.82), cy)
        self._call_tool(
            "iphone_swipe",
            {
                "from_x": coords[0],
                "from_y": coords[1],
                "to_x": coords[2],
                "to_y": coords[3],
                "seconds": 0.35,
            },
        )
        time.sleep(0.5)
        return self.snapshot()

    def open_app(self, app: str) -> Snapshot:
        if not isinstance(app, str):
            raise ValueError("app must be a non-empty app name or bundle ID")
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in app):
            raise ValueError("app must not contain control characters")
        cleaned = app.strip()
        if not cleaned or cleaned in (".", ".."):
            raise ValueError("app must be a non-empty app name or bundle ID")
        try:
            target = resolve_bundle_id(cleaned)
        except ValueError:
            # Third-party or non-simulated iOS apps (e.g. Slack, Gmail, News):
            # iphone_launch_app resolves display names natively on the device.
            target = cleaned
        if target == "com.apple.springboard":
            return self.home()
        self._last_typed_sig = None
        self._call_tool("iphone_launch_app", {"app": target, "then": "none", "then_settle": 1.2})
        time.sleep(0.4)
        return self.snapshot()

    def back(self) -> Snapshot:
        self._last_typed_sig = None
        if self._last_snapshot is None:
            self.snapshot()
        assert self._last_snapshot is not None
        for el in self._last_snapshot.refs.values():
            if el.element_id == "BackButton" or el.label in ("Back", "Cancel", "close"):
                self._call_tool("iphone_tap", {"x": el.x, "y": el.y})
                time.sleep(0.5)
                return self.snapshot()
        # Fallback: iOS left-edge swipe back
        self._call_tool(
            "iphone_swipe",
            {"from_x": 10, "from_y": self.screen_h // 2, "to_x": 260, "to_y": self.screen_h // 2, "seconds": 0.3},
        )
        time.sleep(0.5)
        return self.snapshot()

    def home(self) -> Snapshot:
        self._last_typed_sig = None
        self._call_tool("iphone_press_button", {"button": "home"})
        time.sleep(0.5)
        return self.snapshot()
