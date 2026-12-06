"""scripts/mac_local_qwen.sh: syntax check and --dry-run output (no model, no server, no network)."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "mac_local_qwen.sh"


def _run(*args: str, **env: str) -> subprocess.CompletedProcess:
    base = {k: v for k, v in os.environ.items() if not k.startswith("PHONEREF_") and k != "LLAMA_SERVER"}
    base.update(env)
    return subprocess.run(["bash", str(SCRIPT), *args], cwd=ROOT, env=base, capture_output=True, text=True, timeout=60)


@unittest.skipUnless(shutil.which("bash"), "bash required")
class MacLocalQwen(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.models = str(Path(self._tmp.name) / "models")
        self.state = str(Path(self._tmp.name) / "state")

    def _dry(self, *args: str, **env: str) -> subprocess.CompletedProcess:
        return _run(*args, "--dry-run", PHONEREF_MODELS_DIR=self.models, PHONEREF_STATE_DIR=self.state, **env)

    def test_bash_syntax(self) -> None:
        r = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_start_dry_run_downloads_then_serves_loopback_only(self) -> None:
        r = self._dry("start")
        self.assertEqual(r.returncode, 0, r.stderr)
        out = r.stdout
        self.assertIn("cioran123/phoneref-qwen35-4b-sft-gguf phoneref-qwen35-4b-sft-IQ4_XS.gguf", out)
        self.assertIn("--local-dir " + self.models, out)
        self.assertIn("llama-server -m " + self.models + "/phoneref-qwen35-4b-sft-IQ4_XS.gguf", out)
        for flag in ("--alias phoneref-4b", "-ngl 99", "-ctk q8_0", "-ctv q8_0", "--jinja", "--reasoning off",
                     "--host 127.0.0.1", "--port 8089"):
            self.assertIn(flag, out)
        self.assertNotIn("0.0.0.0", out)
        self.assertIn("export OPENAI_BASE_URL=http://127.0.0.1:8089/v1", out)
        self.assertIn("export OPENAI_MODEL=phoneref-4b", out)
        self.assertFalse(Path(self.models).exists(), "dry run must not create the models dir")
        self.assertFalse(Path(self.state).exists(), "dry run must not create the state dir")

    def test_start_dry_run_skips_download_when_gguf_present(self) -> None:
        Path(self.models).mkdir(parents=True)
        (Path(self.models) / "phoneref-qwen35-4b-sft-Q4_K_M.gguf").write_bytes(b"x")
        r = self._dry("start", "--quant", "Q4_K_M", "--port", "9123")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("download", r.stdout)
        self.assertIn("phoneref-qwen35-4b-sft-Q4_K_M.gguf", r.stdout)
        self.assertIn("--port 9123", r.stdout)
        self.assertIn("http://127.0.0.1:9123/v1", r.stdout)

    def test_stop_dry_run_only_kills_own_server(self) -> None:
        r = self._dry("stop")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("kill", r.stdout)
        self.assertIn("--port 8089", r.stdout)

    def test_stop_without_pidfile_is_a_noop(self) -> None:
        r = _run("stop", PHONEREF_STATE_DIR=self.state)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("not running", r.stdout)

    def test_env_subcommand_prints_client_env(self) -> None:
        r = _run("env", "--port", "9000")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("OPENAI_BASE_URL=http://127.0.0.1:9000/v1", r.stdout)
        self.assertIn("phoneref mcp", r.stdout)

    def test_bad_arguments(self) -> None:
        self.assertEqual(_run().returncode, 2)
        self.assertEqual(_run("start", "--quant", "bogus", "--dry-run").returncode, 2)
        self.assertEqual(_run("start", "--port", "x", "--dry-run").returncode, 2)
        self.assertEqual(_run("frobnicate").returncode, 2)


if __name__ == "__main__":
    unittest.main()
