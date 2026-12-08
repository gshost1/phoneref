import importlib.util
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("hf_iosworld_serve", ROOT / "scripts" / "hf_iosworld_serve.py")
m = importlib.util.module_from_spec(spec)
sys.modules["hf_iosworld_serve"] = m
spec.loader.exec_module(m)


class PresetTests(unittest.TestCase):
    def test_six_models_with_safe_names(self):
        self.assertEqual(len(m.PRESETS), 6)
        for p in m.PRESETS.values():
            m.check_served_name(p.served_name)
            self.assertIn(p.flavor, m.PRICE_PER_HOUR)

    def test_forbidden_name_rejected(self):
        with self.assertRaises(SystemExit):
            m.check_served_name("Qwen3.5-4B")

    def test_reasoning_guards(self):
        for p in m.PRESETS.values():
            if "inkling" in p.label:
                self.assertEqual(p.reasoning_effort, "none")
            else:
                self.assertEqual(json.loads(p.extra_body), {"chat_template_kwargs": {"enable_thinking": False}})

    def test_container_scripts_parse_and_keep_token_off_argv(self):
        for p in m.PRESETS.values():
            script = m.container_script(p)
            subprocess.run(["bash", "-n"], input=script, text=True, check=True)
            self.assertNotIn("--api-key", script)
            self.assertIn("env -i", script)  # cloudflared never sees the tokens
            self.assertIn("TUNNEL_URL=", script)

    def test_job_command_passes_secrets_by_name(self):
        cmd = m.job_command(m.PRESETS["inkling-base"], "3h")
        self.assertIn("SERVE_TOKEN", cmd)
        self.assertIn("HF_TOKEN", cmd)
        self.assertFalse(any(a.startswith(("SERVE_TOKEN=", "HF_TOKEN=")) for a in cmd))

    def test_dispatch_inputs(self):
        d = m.dispatch_inputs(m.PRESETS["qwen35-4b-sft-bf16"])
        self.assertEqual((d["base_url"], d["shards"], d["task_limit"], d["max_steps"]), ("secret", "5", "0", "35"))
        self.assertEqual(d["model_name"], "phoneref-4b")

    def test_check_request_matches_adapter_shape(self):
        body = m.check_request(m.PRESETS["inkling-base"])
        self.assertEqual(body["chat_template_kwargs"], {"reasoning_effort": "none"})
        self.assertEqual([x["role"] for x in body["messages"]], ["system", "user"])
        body = m.check_request(m.PRESETS["qwen35-4b-base"])
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})


class EvaluateCheckTests(unittest.TestCase):
    def _payload(self, calls, content=None):
        return {"choices": [{"message": {"content": content, "tool_calls": calls}}]}

    def test_structured_call_passes(self):
        ok, _ = m.evaluate_check(self._payload([{"function": {"name": "open_app", "arguments": '{"app": "Clock"}'}}]))
        self.assertTrue(ok)

    def test_content_only_fails(self):
        ok, _ = m.evaluate_check(self._payload([], '{{{"name": "open_app"}'))
        self.assertFalse(ok)

    def test_unknown_tool_fails(self):
        ok, _ = m.evaluate_check(self._payload([{"function": {"name": "launch", "arguments": "{}"}}]))
        self.assertFalse(ok)

    def test_leaked_template_text_fails(self):
        ok, _ = m.evaluate_check(self._payload([{"function": {"name": "home", "arguments": "{}"}}], "{{{ junk"))
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
