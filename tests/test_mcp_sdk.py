"""Official MCP Python SDK client against a real `phoneref mcp --backend sim --policy dummy` process.

Skipped unless the `mcp` package is importable (it needs Python >= 3.10; use the worktree .venv).
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import secrets
import socket
import subprocess
import sys
import time
import unittest
import urllib.request
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("mcp") is None, reason="mcp SDK not installed")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestOfficialSDKClient(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.token = secrets.token_hex(24)
        cls.port = _free_port()
        env = dict(os.environ, PHONEREF_MCP_TOKEN=cls.token, PHONEREF_DUMMY_STEP_DELAY_S="0.1",
                   PHONEREF_MCP_STEP_BUDGET_S="1", PYTHONPATH=str(ROOT))
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "phoneref.cli", "mcp", "--backend", "sim", "--policy", "dummy",
             "--port", str(cls.port)],
            cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        cls.url = f"http://127.0.0.1:{cls.port}/mcp"
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{cls.port}/health", timeout=1).read()
                break
            except Exception:
                time.sleep(0.1)

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        cls.proc.wait(timeout=10)

    def test_unauthorized_without_token(self):
        import mcp_smoke

        self.assertEqual(mcp_smoke.check_unauthorized(self.url), 401)

    def test_full_flow_auto_mode(self):
        import mcp_smoke

        lines: list[str] = []
        asyncio.run(mcp_smoke.run(self.url, self.token, "auto", long=True, log=lines.append))
        self.assertTrue(any("protocol=2025-11-25" in ln for ln in lines), lines)

    def test_full_flow_legacy_mode(self):
        import mcp_smoke

        asyncio.run(mcp_smoke.run(self.url, self.token, "legacy", long=False, log=lambda _l: None))
