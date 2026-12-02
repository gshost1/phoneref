#!/usr/bin/env python3
"""Reusable stdio MCP wrapper and snapshot helper for Derrors/iphone-control.

Stdlib-only helper that spawns `iphone-control mcp` with `IPHONE_CONTROL_LANG=en`,
exposes JSON-RPC tool calls, captures accessibility-tree element dumps, applies
generic PII scrubbing, and maintains `data/real_ios/snapshots/manifest.json`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any


DEFAULT_BIN = (
    os.environ.get("IPHONE_CONTROL_BIN")
    or shutil.which("iphone-control")
    or str(Path.home() / ".local/bin/iphone-control")
)
DEFAULT_IOS_VERSION = "27.2.1"
DEFAULT_SCREEN_POINTS = "393x852"

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(
    r"(?:(?<!\d)\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)"
)
MAC_ADDR_RE = re.compile(r"\b(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\b")
UUID_RE = re.compile(r"\b[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}\b")
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
UDID_RE = re.compile(r"\b[0-9A-Fa-f]{8}-[0-9A-Fa-f]{16}\b")


class MCPError(RuntimeError):
    """Raised when an iphone-control MCP call fails."""


class IphoneControlMCP:
    """Context-managed stdio JSON-RPC client for `iphone-control mcp`."""

    def __init__(self, binary: str = DEFAULT_BIN, lang: str = "en") -> None:
        self.binary = binary
        self.lang = lang
        self._proc: subprocess.Popen[str] | None = None
        self._next_id = 1

    def __enter__(self) -> "IphoneControlMCP":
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
        self.initialize()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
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
                stderr_out = self._proc.stderr.read() if self._proc.stderr else ""
                raise MCPError(f"iphone-control mcp exited unexpectedly: {stderr_out.strip()}")
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise MCPError(f"MCP error for {method}: {msg['error']}")
                return msg["result"]

    def initialize(self) -> dict[str, Any]:
        res = self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "phoneref-snapshot-capture", "version": "0.1.0"},
            },
        )
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return res

    def list_tools(self) -> list[dict[str, Any]]:
        return self._request("tools/list", {}).get("tools", [])

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        res = self._request("tools/call", {"name": name, "arguments": arguments or {}})
        texts = [c.get("text", "") for c in res.get("content", []) if c.get("type") == "text"]
        combined = "\n".join(t for t in texts if t)
        if res.get("isError"):
            raise MCPError(f"Tool {name} failed: {combined}")
        return combined

    def status(self) -> dict[str, str]:
        raw = self.call_tool("iphone_status")
        parsed: dict[str, str] = {"raw": raw}
        for line in raw.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                parsed[k.strip().lower().replace(" ", "_")] = v.strip()
        return parsed

    def list_elements(self, limit: int = 150, filter_text: str = "") -> str:
        args: dict[str, Any] = {"limit": limit}
        if filter_text:
            args["filter"] = filter_text
        return self.call_tool("iphone_list_elements", args)

    def launch_app(self, app: str, settle: float = 1.5) -> str:
        res = self.call_tool("iphone_launch_app", {"app": app, "then": "none", "then_settle": settle})
        time.sleep(0.5)
        return res

    def terminate_app(self, app: str) -> str:
        return self.call_tool("iphone_terminate_app", {"app": app})

    def tap_element(
        self,
        text: str,
        *,
        kind: str | None = None,
        match: str = "auto",
        index: int = 0,
        scroll: str | None = None,
        max_scrolls: int = 6,
    ) -> str:
        args: dict[str, Any] = {"text": text, "match": match, "index": index}
        if kind:
            args["kind"] = kind
        if scroll:
            args["scroll"] = scroll
            args["max_scrolls"] = max_scrolls
        res = self.call_tool("iphone_tap_element", args)
        time.sleep(0.7)
        return res

    def tap(self, x: float, y: float) -> str:
        res = self.call_tool("iphone_tap", {"x": x, "y": y})
        time.sleep(0.7)
        return res

    def swipe(self, from_x: float, from_y: float, to_x: float, to_y: float, seconds: float = 0.4) -> str:
        res = self.call_tool(
            "iphone_swipe",
            {"from_x": from_x, "from_y": from_y, "to_x": to_x, "to_y": to_y, "seconds": seconds},
        )
        time.sleep(0.6)
        return res

    def press_button(self, button: str = "home") -> str:
        res = self.call_tool("iphone_press_button", {"button": button})
        time.sleep(0.6)
        return res

    def open_url(self, url: str) -> str:
        res = self.call_tool("iphone_open_url", {"url": url})
        time.sleep(0.8)
        return res


def scrub_generic_pii(text: str, replacements: list[tuple[str, str]] | None = None) -> str:
    """Replace common PII patterns and optional explicit strings in element dumps."""
    out = text
    if replacements:
        for old, new in sorted(replacements, key=lambda kv: len(kv[0]), reverse=True):
            if old:
                out = out.replace(old, new)
    out = EMAIL_RE.sub("alex@example.com", out)
    out = PHONE_RE.sub("(555) 010-0199", out)
    out = MAC_ADDR_RE.sub("00:00:00:00:00:00", out)
    out = UUID_RE.sub("00000000-0000-0000-0000-000000000000", out)
    out = IPV4_RE.sub("192.0.2.10", out)
    out = UDID_RE.sub("00000000-0000000000000000", out)
    return out


def count_elements(snapshot_text: str) -> int:
    """Count non-empty element lines (excluding trailing truncation notices)."""
    count = 0
    for line in snapshot_text.splitlines():
        s = line.strip()
        if not s or s.startswith("[") or s.startswith("(") and "more" in s:
            continue
        if "@(" in s:
            count += 1
    return count


def update_manifest(
    manifest_path: Path,
    *,
    filename: str,
    bundle_id: str,
    screen: str,
    element_count: int,
    ios_version: str = DEFAULT_IOS_VERSION,
    screen_points: str = DEFAULT_SCREEN_POINTS,
) -> None:
    """Insert or update an entry in manifest.json sorted by file name."""
    entries: list[dict[str, Any]] = []
    if manifest_path.exists():
        entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_file = {e["file"]: e for e in entries}
    by_file[filename] = {
        "file": filename,
        "bundle_id": bundle_id,
        "screen": screen,
        "element_count": element_count,
        "captured_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "iOS": ios_version,
        "screen_points": screen_points,
    }
    sorted_entries = [by_file[k] for k in sorted(by_file)]
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(sorted_entries, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Capture iOS accessibility-tree snapshots via iphone-control MCP.")
    parser.add_argument("--bin", default=DEFAULT_BIN, help="Path to iphone-control binary")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Print iphone_status output")
    sub.add_parser("tools", help="List available MCP tools")
    sub.add_parser("home", help="Press the Home button")

    el_p = sub.add_parser("elements", help="Print current foreground bundle ID and element tree")
    el_p.add_argument("--limit", type=int, default=150)

    cap_p = sub.add_parser("capture", help="Capture current screen (or launch bundle_id) to a sanitized .txt file")
    cap_p.add_argument("output", type=Path, help="Destination .txt path")
    cap_p.add_argument("--bundle-id", default="", help="Optional bundle ID to launch before capturing")
    cap_p.add_argument("--terminate-first", action="store_true", help="Terminate bundle_id before launching")
    cap_p.add_argument("--screen", required=True, help="Logical screen name for manifest.json")
    cap_p.add_argument("--limit", type=int, default=150)
    cap_p.add_argument("--scrub-json", type=Path, help="Optional JSON file mapping sensitive strings -> placeholders")

    args = parser.parse_args(argv)
    with IphoneControlMCP(binary=args.bin) as client:
        if args.cmd == "status":
            print(client.status()["raw"])
            return 0
        if args.cmd == "tools":
            for t in client.list_tools():
                print(t["name"])
            return 0
        if args.cmd == "home":
            print(client.press_button("home"))
            return 0
        if args.cmd == "elements":
            st = client.status()
            print(f"# foreground: {st.get('foreground_app', 'unknown')}")
            print(client.list_elements(limit=args.limit))
            return 0
        if args.cmd == "capture":
            if args.bundle_id:
                if args.terminate_first:
                    try:
                        client.terminate_app(args.bundle_id)
                        time.sleep(0.4)
                    except MCPError:
                        pass
                client.launch_app(args.bundle_id)
            st = client.status()
            fg = st.get("foreground_app", args.bundle_id or "unknown")
            screen_pts = st.get("screen", DEFAULT_SCREEN_POINTS).replace(" points", "").strip()
            raw = client.list_elements(limit=args.limit)
            replacements: list[tuple[str, str]] = []
            if args.scrub_json and args.scrub_json.exists():
                mapping = json.loads(args.scrub_json.read_text(encoding="utf-8"))
                replacements = list(mapping.items())
            sanitized = scrub_generic_pii(raw, replacements)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(sanitized.rstrip() + "\n", encoding="utf-8")
            update_manifest(
                args.output.parent / "manifest.json",
                filename=args.output.name,
                bundle_id=fg,
                screen=args.screen,
                element_count=count_elements(sanitized),
                screen_points=screen_pts,
            )
            print(f"Saved {args.output} ({count_elements(sanitized)} elements, bundle={fg})")
            return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
