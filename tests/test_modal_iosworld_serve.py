import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SERVE_PATH = ROOT / "scripts" / "modal_iosworld_serve.py"
APP_PATH = ROOT / "scripts" / "modal_iosworld_app.py"
BUILD_PATH = ROOT / "scripts" / "modal_iosworld_build.py"

spec = importlib.util.spec_from_file_location("modal_iosworld_serve", SERVE_PATH)
m = importlib.util.module_from_spec(spec)
sys.modules["modal_iosworld_serve"] = m
spec.loader.exec_module(m)


class ModalPresetAndSafetyTests(unittest.TestCase):
    def test_six_models_with_safe_names_and_valid_gpus(self):
        self.assertEqual(len(m.MODAL_PRESETS), 6)
        ready = [p.label for p in m.MODAL_PRESETS.values() if p.ready_without_cioran]
        self.assertEqual(
            sorted(ready),
            ["inkling-base", "inkling-v2-iq4-xs-gguf", "inkling-v2-nvfp4", "qwen35-4b-base"],
        )
        for p in m.MODAL_PRESETS.values():
            m.check_served_name(p.served_name)
            self.assertIn(p.gpu, m.GPU_RATE_PER_HOUR)
            self.assertIn(p.gpu, m.CONTAINER_OVERHEAD_PER_HOUR)
            self.assertFalse(p.requires_hf_token)

    def test_forbidden_model_names_rejected(self):
        for bad in ("Qwen3.5-4B", "qwen-vl-test", "my-qwen2.5-vl"):
            with self.assertRaises(SystemExit):
                m.check_served_name(bad)

    def test_reasoning_guards(self):
        for p in m.MODAL_PRESETS.values():
            if "inkling" in p.label:
                self.assertEqual(p.reasoning_effort, "none")
            else:
                self.assertEqual(json.loads(p.extra_body), {"chat_template_kwargs": {"enable_thinking": False}})

    def test_serve_argv_never_uses_tunnels_or_cli_api_key(self):
        for p in m.MODAL_PRESETS.values():
            argv = m.build_serve_argv(p, llama_bin="/app/llama-server")
            joined = " ".join(argv).lower()
            self.assertNotIn("cloudflared", joined)
            self.assertNotIn("trycloudflare", joined)
            self.assertNotIn("ngrok", joined)
            self.assertNotIn("--api-key", joined)
            self.assertIn("--host 0.0.0.0 --port 8000", " ".join(argv))
        bad_preset = m.ModalPreset(
            label="bad", model_source="x", server="vllm", image="img", gpu="L4",
            cpu=4, memory_mib=32768, served_name="phoneref-4b", args="--api-key-file=/tmp/k",
        )
        with self.assertRaises(SystemExit):
            m.build_serve_argv(bad_preset)

    def test_no_tunnel_code_and_guards_in_modal_apps(self):
        app_src = APP_PATH.read_text(encoding="utf-8")
        build_src = BUILD_PATH.read_text(encoding="utf-8")
        for label, src in (("app", app_src), ("build", build_src)):
            low = src.lower()
            for bad in ("cloudflared", "trycloudflare", "ngrok", "shell=true"):
                self.assertNotIn(bad, low, f"unexpected {bad!r} in {label}")
        self.assertIn("min_containers=0", app_src)
        self.assertIn("max_containers=1", app_src)
        self.assertIn("scaledown_window=300", app_src)
        self.assertIn("@modal.concurrent(max_inputs=32)", app_src)
        self.assertIn("@modal.web_server(port=8000", app_src)
        self.assertIn(".entrypoint([])", app_src)
        self.assertIn("_wait_for_port_or_crash", app_src)
        # Build app must stay decoupled from secrets so rebuild-inkling works before first deploy.
        self.assertNotIn("modal.Secret", build_src)
        self.assertNotIn("phoneref-iosworld-serve", build_src)
        self.assertIn("phoneref-iosworld-build", build_src)

    def test_validate_modal_url_strict(self):
        self.assertEqual(
            m.validate_modal_url("https://gshost1--phoneref-iosworld-serve-serve.modal.run"),
            "https://gshost1--phoneref-iosworld-serve-serve.modal.run/v1",
        )
        self.assertEqual(
            m.validate_modal_url("https://gshost1--phoneref-iosworld-serve-serve.modal.run/v1/"),
            "https://gshost1--phoneref-iosworld-serve-serve.modal.run/v1",
        )
        for bad in (
            "https://foo-bar.trycloudflare.com/v1",
            "https://6b17815bd4e4160c7620174f--8000.hf.jobs/v1",
            "http://gshost1--phoneref-iosworld-serve-serve.modal.run/v1",
            "https://modal.run/v1",
            "https://gshost1--x.modal.run/evil",
            "https://gshost1--x.modal.run/v1?foo=bar",
            "https://gshost1--x.modal.run/v1#frag",
            "https://user:pass@gshost1--x.modal.run/v1",
            "https://gshost1--x.modal.run:8443/v1",
        ):
            with self.assertRaises(SystemExit, msg=f"should reject {bad}"):
                m.validate_modal_url(bad)

    def test_parse_modal_deploy_url(self):
        sample = (
            "✓ Initialized.\n"
            "Created web function serve => https://gshost1--phoneref-iosworld-serve-serve.modal.run\n"
            "✓ App deployed in 2.4s!\n"
        )
        self.assertEqual(
            m.parse_modal_deploy_url(sample),
            "https://gshost1--phoneref-iosworld-serve-serve.modal.run/v1",
        )
        regional = (
            "└── ✓ Created Function serve\n"
            "    └── https://gshost1--phoneref-iosworld-serve-serve.us-east.modal.run\n"
        )
        self.assertEqual(
            m.parse_modal_deploy_url(regional),
            "https://gshost1--phoneref-iosworld-serve-serve.us-east.modal.run/v1",
        )

    def test_push_modal_serve_secret_uses_temp_json_never_argv(self):
        captured: dict[str, object] = {}

        def fake_run(cmd, **kwargs):
            captured["cmd"] = list(cmd)
            idx = cmd.index("--from-json") + 1
            tmp_path = Path(cmd[idx])
            captured["mode"] = tmp_path.stat().st_mode & 0o777
            captured["data"] = json.loads(tmp_path.read_text())
            captured["tmp_path"] = tmp_path
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with mock.patch.object(m, "modal_bin", return_value="/usr/bin/modal"), mock.patch.object(
            subprocess, "run", side_effect=fake_run
        ):
            m.push_modal_serve_secret("a" * 48)

        self.assertNotIn("a" * 48, " ".join(captured["cmd"]))
        self.assertEqual(captured["mode"], 0o600)
        self.assertEqual(captured["data"], {"SERVE_TOKEN": "a" * 48})
        self.assertFalse(captured["tmp_path"].exists())

    def test_cmd_check_probes_wrong_token_on_chat_completions(self):
        calls: list[tuple[str, str, object]] = []

        def fake_http(url, token, body=None, timeout=60):
            calls.append((url, token, body))
            if url.endswith("/models"):
                return 200, {"data": [{"id": "phoneref-inkling"}]}
            if token == "wrong-token":
                return 401, {"error": "unauthorized"}
            return 200, {
                "choices": [{"message": {"content": None, "tool_calls": [
                    {"function": {"name": "open_app", "arguments": '{"app": "Clock"}'}}
                ]}}]
            }

        with tempfile.TemporaryDirectory() as td:
            args = type("A", (), {"state_dir": td, "model": "inkling-v2-iq4-xs-gguf", "repeat": 1, "wait": 5})()
            m.save_state(args, "inkling-v2-iq4-xs-gguf", {
                "base_url": "https://gshost1--phoneref-iosworld-serve-serve.modal.run/v1",
                "token": "t" * 48,
            })
            with mock.patch.object(m, "http", side_effect=fake_http):
                rc = m.cmd_check(args)
        self.assertEqual(rc, 0)
        self.assertTrue(any(u.endswith("/chat/completions") and tok == "wrong-token" for u, tok, _ in calls))

    def test_cmd_stop_verifies_app_is_stopped(self):
        with tempfile.TemporaryDirectory() as td:
            args = type("A", (), {"state_dir": td, "model": "inkling-base", "all": False})()
            m.save_state(args, "inkling-base", {"deployed": 100.0, "stopped": None, "gpu": "RTX-PRO-6000"})

            def fake_ok(cmd, **kwargs):
                if cmd[1:3] == ["app", "stop"]:
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=json.dumps([{"description": "other", "state": "deployed", "tasks": "0"}]), stderr=""
                )

            with mock.patch.object(m, "modal_bin", return_value="/usr/bin/modal"), mock.patch.object(
                subprocess, "run", side_effect=fake_ok
            ):
                self.assertEqual(m.cmd_stop(args), 0)
            self.assertIsNotNone(m.load_state(args, "inkling-base")["stopped"])

            def fake_still_running(cmd, **kwargs):
                if cmd[1:3] == ["app", "stop"]:
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                return subprocess.CompletedProcess(
                    cmd, 0,
                    stdout=json.dumps([{"description": m.APP_NAME, "state": "deployed", "tasks": "1"}]),
                    stderr="",
                )

            with mock.patch.object(m, "modal_bin", return_value="/usr/bin/modal"), mock.patch.object(
                subprocess, "run", side_effect=fake_still_running
            ):
                with self.assertRaises(SystemExit):
                    m.cmd_stop(args)

    def test_dispatch_inputs_and_check_request(self):
        d = m.dispatch_inputs(m.MODAL_PRESETS["inkling-v2-nvfp4"])
        self.assertEqual((d["base_url"], d["shards"], d["task_limit"], d["max_steps"]), ("secret", "5", "0", "35"))
        self.assertEqual(d["model_name"], "phoneref-inkling")
        self.assertEqual(d["reasoning_effort"], "none")
        body = m.check_request(m.MODAL_PRESETS["qwen35-4b-base"])
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})

    def test_active_deployed_models_guard(self):
        with tempfile.TemporaryDirectory() as td:
            args = type("A", (), {"state_dir": td})()
            m.save_state(args, "inkling-base", {"deployed": 100.0, "stopped": None})
            m.save_state(args, "qwen35-4b-base", {"deployed": 100.0, "stopped": 200.0})
            self.assertEqual(m.active_deployed_models(args), ["inkling-base"])

    def test_build_imatrix_calibration_text(self):
        text = m.build_imatrix_calibration_text(count=4, seed=42)
        self.assertIn("Task:", text)
        self.assertIn("[tool_call]", text)
        self.assertGreater(len(text), 1000)


class ModalEvaluateCheckTests(unittest.TestCase):
    def _payload(self, calls, content=None):
        return {"choices": [{"message": {"content": content, "tool_calls": calls}}]}

    def test_structured_call_passes(self):
        ok, _ = m.evaluate_check(self._payload([{"function": {"name": "open_app", "arguments": '{"app": "Clock"}'}}]))
        self.assertTrue(ok)

    def test_content_only_fails(self):
        ok, _ = m.evaluate_check(self._payload([], '{{{"name": "open_app"}'))
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
