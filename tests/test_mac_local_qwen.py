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
        self.mlx = str(Path(self._tmp.name) / "mlx-4bit")
        self.venv = str(Path(self._tmp.name) / "venv")

    def _dry(self, *args: str, **env: str) -> subprocess.CompletedProcess:
        return _run(*args, "--dry-run", PHONEREF_MODELS_DIR=self.models, PHONEREF_MLX_DIR=self.mlx,
                    PHONEREF_STATE_DIR=self.state, PHONEREF_MLX_VENV=self.venv, **env)

    def test_bash_syntax(self) -> None:
        r = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_start_defaults_to_mlx_loopback_only(self) -> None:
        r = self._dry("start")
        self.assertEqual(r.returncode, 0, r.stderr)
        out = r.stdout
        self.assertIn("cioran123/phoneref-qwen35-4b-sft-mlx --local-dir " + self.mlx, out)
        self.assertIn("uv venv --clear " + self.venv, out)
        self.assertIn("uv pip install --python " + self.venv + "/bin/python mlx-lm", out)
        self.assertIn(self.venv + "/bin/mlx_lm.server --model " + self.mlx, out)
        for flag in ("--host 127.0.0.1", "--port 8089", "--prompt-cache-bytes 600000000",
                     "--prefill-step-size 512", "enable_thinking"):
            self.assertIn(flag, out)
        self.assertNotIn("0.0.0.0", out)
        self.assertIn("export OPENAI_BASE_URL=http://127.0.0.1:8089/v1", out)
        self.assertIn("export OPENAI_MODEL=default_model", out)  # mlx_lm.server only knows this name
        for d in (self.mlx, self.models, self.state, self.venv):
            self.assertFalse(Path(d).exists(), f"dry run must not create {d}")

    def test_mlx_skips_download_and_venv_when_present(self) -> None:
        Path(self.mlx).mkdir(parents=True)
        (Path(self.mlx) / "model.safetensors").write_bytes(b"x")
        (Path(self.venv) / "bin").mkdir(parents=True)
        server = Path(self.venv) / "bin" / "mlx_lm.server"
        server.write_text("#!/bin/sh\n")
        server.chmod(0o755)
        r = self._dry("start", "--port", "9123")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("download", r.stdout)
        self.assertNotIn("uv venv", r.stdout)
        self.assertIn("--port 9123", r.stdout)
        self.assertIn("http://127.0.0.1:9123/v1", r.stdout)

    def test_llama_runtime_downloads_then_serves_loopback_only(self) -> None:
        r = self._dry("start", "--runtime", "llama")
        self.assertEqual(r.returncode, 0, r.stderr)
        out = r.stdout
        self.assertIn("cioran123/phoneref-qwen35-4b-sft-gguf phoneref-qwen35-4b-sft-IQ4_XS.gguf", out)
        self.assertIn("--local-dir " + self.models, out)
        self.assertIn("llama-server -m " + self.models + "/phoneref-qwen35-4b-sft-IQ4_XS.gguf", out)
        for flag in ("--alias phoneref-4b", "-ngl 99", "-ctk q8_0", "-ctv q8_0", "--jinja", "--reasoning off",
                     "--host 127.0.0.1", "--port 8089"):
            self.assertIn(flag, out)
        self.assertNotIn("0.0.0.0", out)
        self.assertIn("export OPENAI_MODEL=phoneref-4b", out)
        self.assertFalse(Path(self.models).exists(), "dry run must not create the models dir")

    def test_llama_quant_selection_and_present_gguf(self) -> None:
        Path(self.models).mkdir(parents=True)
        (Path(self.models) / "phoneref-qwen35-4b-sft-Q4_K_M.gguf").write_bytes(b"x")
        r = self._dry("start", "--runtime", "llama", "--quant", "Q4_K_M")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("download", r.stdout)
        self.assertIn("phoneref-qwen35-4b-sft-Q4_K_M.gguf", r.stdout)

    def test_stop_dry_run_only_kills_own_server(self) -> None:
        r = self._dry("stop")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("kill", r.stdout)
        self.assertIn("--port 8089", r.stdout)
        self.assertIn("mlx_lm", r.stdout)

    def test_stop_without_pidfile_is_a_noop(self) -> None:
        r = _run("stop", PHONEREF_STATE_DIR=self.state)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("not running", r.stdout)

    def test_env_subcommand_prints_client_env(self) -> None:
        r = _run("env", "--port", "9000")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("OPENAI_BASE_URL=http://127.0.0.1:9000/v1", r.stdout)
        self.assertIn("phoneref mcp", r.stdout)

    def test_env_follows_runtime_of_running_server(self) -> None:
        Path(self.state).mkdir(parents=True)
        (Path(self.state) / "server-9000.runtime").write_text("llama\n")
        r = _run("env", "--port", "9000", PHONEREF_STATE_DIR=self.state)
        self.assertIn("OPENAI_MODEL=phoneref-4b", r.stdout)
        r = _run("env", "--port", "9000", "--runtime", "mlx", PHONEREF_STATE_DIR=self.state)
        self.assertIn("OPENAI_MODEL=default_model", r.stdout)

    def test_stop_leaves_foreign_pid_alone(self) -> None:
        sleeper = subprocess.Popen(["sleep", "30"])
        self.addCleanup(sleeper.kill)
        Path(self.state).mkdir(parents=True)
        (Path(self.state) / "server-8089.pid").write_text(str(sleeper.pid))
        r = _run("stop", PHONEREF_STATE_DIR=self.state)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("left it alone", r.stdout)
        self.assertIsNone(sleeper.poll(), "stop must not kill a process that is not our server")
        self.assertFalse((Path(self.state) / "server-8089.pid").exists())

    def test_bad_arguments(self) -> None:
        self.assertEqual(_run().returncode, 2)
        self.assertEqual(_run("start", "--quant", "bogus", "--dry-run").returncode, 2)
        self.assertEqual(_run("start", "--port", "x", "--dry-run").returncode, 2)
        self.assertEqual(_run("start", "--runtime", "bogus", "--dry-run").returncode, 2)
        self.assertEqual(_run("start", "--port", "0", "--dry-run").returncode, 2)
        self.assertEqual(_run("start", "--port", "70000", "--dry-run").returncode, 2)
        self.assertEqual(_run("start", "--port").returncode, 2)
        self.assertEqual(_run("start", "--runtime").returncode, 2)
        self.assertEqual(_run("frobnicate").returncode, 2)


if __name__ == "__main__":
    unittest.main()
