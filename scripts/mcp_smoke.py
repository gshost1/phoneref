#!/usr/bin/env python3
"""End-to-end check of a running `phoneref mcp --policy dummy` with the official MCP Python SDK.

Usage (needs `pip install mcp`, Python >= 3.10):
    PHONEREF_MCP_TOKEN=... python scripts/mcp_smoke.py https://host/mcp [--mode auto|legacy] [--long]

Runs: connect (initialize) -> tools/list -> iphone_do("... ask ...") -> waiting_for_user ->
iphone_reply -> completed, then iphone_do + a busy second iphone_do + iphone_cancel, and with --long a 24-step task
continued through iphone_status. Also checks that a request without the token gets 401.
Prints one line per check; never prints the token. Exit code 0 means every check passed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any


def _payload(result: Any) -> dict[str, Any]:
    if result.is_error:
        raise AssertionError(f"tool error: {result.content[0].text}")
    data = json.loads(result.content[0].text)
    assert result.structured_content == data, "structuredContent differs from text content"
    return data


def check_unauthorized(url: str) -> int:
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode()
    req = urllib.request.Request(url, data=body, method="POST", headers={
        "Content-Type": "application/json", "Accept": "application/json, text/event-stream",
        "User-Agent": "phoneref-mcp-smoke"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status
    except urllib.error.HTTPError as e:
        return e.code


async def run(url: str, token: str, mode: str = "auto", long: bool = False, log=print) -> None:
    from mcp.client import Client
    from mcp.client.streamable_http import streamable_http_client
    from mcp.shared._httpx_utils import create_mcp_http_client

    headers = {"Authorization": f"Bearer {token}"} if token else {}
    http = create_mcp_http_client(headers=headers)
    async with http, Client(streamable_http_client(url, http_client=http), mode=mode) as client:
        log(f"connected: mode={mode} protocol={client.session.protocol_version}")
        tools = [t.name for t in (await client.list_tools()).tools]
        log(f"tools/list: {tools}")
        assert {"iphone_do", "iphone_reply", "iphone_status", "iphone_cancel"} <= set(tools), tools

        p = _payload(await client.call_tool("iphone_do", {"task": "open settings and ask me which toggle"}))
        log(f"iphone_do: status={p['status']} question={p.get('question')!r} steps={p['total_steps']}")
        assert p["status"] == "waiting_for_user", p
        sid = p["session_id"]
        p = _payload(await client.call_tool("iphone_reply", {"session_id": sid, "reply": "Wi-Fi"}))
        log(f"iphone_reply: status={p['status']} summary={p['summary'][:60]!r}")
        assert p["status"] == "completed" and "Wi-Fi" in p["summary"], p

        p = _payload(await client.call_tool("iphone_do", {"task": "ask me something, then wait"}))
        busy = await client.call_tool("iphone_do", {"task": "a second task while one is waiting"})
        info = json.loads(busy.content[0].text)
        log(f"second iphone_do while active: busy={info.get('busy')}")
        assert busy.is_error and info.get("active_session_id") == p["session_id"], info
        p = _payload(await client.call_tool("iphone_cancel", {"session_id": p["session_id"]}))
        log(f"iphone_cancel: status={p['status']}")
        assert p["status"] == "cancelled", p

        if long:
            p = _payload(await client.call_tool("iphone_do", {"task": "scroll steps=24", "max_steps": 40}))
            calls = 1
            while p["status"] == "running":
                p = _payload(await client.call_tool("iphone_status", {"session_id": p["session_id"]}))
                calls += 1
                assert calls < 50
            log(f"long task: status={p['status']} total_steps={p['total_steps']} tool_calls={calls}")
            assert p["status"] == "completed" and p["total_steps"] == 26 and calls > 1, p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--mode", default="auto", choices=["auto", "legacy"])
    ap.add_argument("--long", action="store_true", help="also run a 26-step task through iphone_status")
    args = ap.parse_args()
    token = os.environ.get("PHONEREF_MCP_TOKEN", "")
    print(f"token length: {len(token)}")
    status = check_unauthorized(args.url)
    print(f"no-token request: HTTP {status}")
    if token and status != 401:
        print("FAIL: expected 401 without the token")
        return 1
    asyncio.run(run(args.url, token, args.mode, args.long))
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
