import importlib.util
import json
import subprocess
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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

    def test_container_scripts_have_no_tunnels_and_parse(self):
        for p in m.PRESETS.values():
            script = m.container_script(p)
            subprocess.run(["bash", "-n"], input=script, text=True, check=True)
            low = script.lower()
            self.assertNotIn("cloudflared", low)
            self.assertNotIn("trycloudflare", low)
            self.assertNotIn("tunnel_url", low)
            self.assertNotIn("--api-key", low)
            self.assertIn("--host 0.0.0.0 --port 8000", script)
            self.assertIn("SERVER_READY=1", script)

    def test_job_command_uses_native_expose_and_secret_by_name(self):
        cmd = m.job_command(m.PRESETS["inkling-base"], "3h")
        self.assertIn("--expose", cmd)
        self.assertEqual(cmd[cmd.index("--expose") + 1], "8000")
        self.assertNotIn("--expose-public", cmd)
        self.assertIn("HF_TOKEN", cmd)
        self.assertNotIn("SERVE_TOKEN", cmd)
        self.assertFalse(any(a.startswith("HF_TOKEN=") for a in cmd))

    def test_expose_public_uses_serve_token_and_repo_owner_override(self):
        p = m.preset("inkling-v2-nvfp4", repo_owner="Sberm")
        self.assertEqual(p.repo, "Sberm/phoneref-inkling-2-mini-v2-nvfp4")
        pub = m.preset("inkling-base", repo_owner="Sberm")
        self.assertEqual(pub.repo, "thinkingmachines/Inkling-2-Mini")
        cmd = m.job_command(p, "3h", expose_public=True)
        self.assertIn("--expose-public", cmd)
        self.assertEqual(cmd[cmd.index("--expose-public") + 1], "8000")
        self.assertNotIn("--expose", cmd)
        self.assertIn("SERVE_TOKEN", cmd)
        self.assertFalse(any(a.startswith("SERVE_TOKEN=") for a in cmd))
        script = cmd[-1]
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)
        compile(m.AUTH_PROXY_SCRIPT, "auth_proxy.py", "exec")
        self.assertIn("--host 127.0.0.1 --port 8001", script)
        self.assertIn('--api-key "$SERVE_TOKEN"', script)
        self.assertIn("headers={'Authorization': 'Bearer ' + os.environ['SERVE_TOKEN']}", script)
        self.assertIn("headers={'X-Api-Key': os.environ['SERVE_TOKEN']}", script)
        self.assertIn("python3 /tmp/auth_proxy.py", script)
        self.assertNotIn("cloudflared", script.lower())
        self.assertEqual(
            m.validate_hf_public_url("https://6b17815bd4e4160c7620174f--8000.hf.jobs/v1/"),
            "https://6b17815bd4e4160c7620174f--8000.hf.jobs/v1",
        )
        for bad in (
            "https://foo-bar.trycloudflare.com/v1",
            "https://hf.jobs/v1",
            "https://6b17815bd4e4160c7620174f--8000.hf.jobs/evil",
            "http://6b17815bd4e4160c7620174f--8000.hf.jobs/v1",
        ):
            with self.assertRaises(SystemExit, msg=f"should reject {bad}"):
                m.validate_hf_public_url(bad)

    def test_validate_public_relay_url(self):
        self.assertEqual(m.validate_public_relay_url("https://eval.etiage.dev/v1/"), "https://eval.etiage.dev/v1")
        for bad in (
            "https://6b17815bd4e4160c7620174f--8000.hf.jobs/v1",
            "https://foo-bar.trycloudflare.com/v1",
            "http://eval.etiage.dev/v1",
            "https://127.0.0.1:8780/v1",
            "https://localhost:8780/v1",
            "https://eval.etiage.dev",
        ):
            with self.assertRaises(SystemExit, msg=f"should reject {bad}"):
                m.validate_public_relay_url(bad)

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


class RelayTests(unittest.TestCase):
    def setUp(self):
        self.seen: list[tuple[str, str, str, bytes]] = []
        seen = self.seen

        class FakeUpstream(BaseHTTPRequestHandler):
            def _reply(self, method: str) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                seen.append((method, self.path, self.headers.get("Authorization") or "", body))
                payload = json.dumps({"ok": True, "path": self.path}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):  # noqa: N802
                self._reply("GET")

            def do_POST(self):  # noqa: N802
                self._reply("POST")

            def log_message(self, fmt, *args):
                pass

        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
        self.up_port = self.upstream.server_address[1]
        threading.Thread(target=self.upstream.serve_forever, daemon=True).start()

        handler = m.make_relay_handler(f"http://127.0.0.1:{self.up_port}", "hf-upstream-secret", "client-ephemeral-tok")
        self.relay = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.relay_port = self.relay.server_address[1]
        threading.Thread(target=self.relay.serve_forever, daemon=True).start()

    def tearDown(self):
        self.relay.shutdown()
        self.relay.server_close()
        self.upstream.shutdown()
        self.upstream.server_close()

    def _call(self, method: str, path: str, token: str | None = "client-ephemeral-tok", body: dict | None = None):
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(f"http://127.0.0.1:{self.relay_port}{path}", data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_valid_get_models_swaps_bearer_token(self):
        code, body = self._call("GET", "/v1/models")
        self.assertEqual(code, 200)
        self.assertTrue(body["ok"])
        self.assertEqual(len(self.seen), 1)
        self.assertEqual(self.seen[0][2], "Bearer hf-upstream-secret")

    def test_valid_post_chat_completions_forwards_body(self):
        code, body = self._call("POST", "/v1/chat/completions", body={"model": "phoneref-inkling", "messages": []})
        self.assertEqual(code, 200)
        self.assertEqual(body["path"], "/v1/chat/completions")
        self.assertEqual(json.loads(self.seen[0][3]), {"model": "phoneref-inkling", "messages": []})

    def test_wrong_or_missing_token_returns_401_without_calling_upstream(self):
        for tok in ("wrong", None):
            code, _ = self._call("GET", "/v1/models", token=tok)
            self.assertEqual(code, 401)
        self.assertEqual(self.seen, [])

    def test_disallowed_routes_and_queries_return_404(self):
        for method, path in (("GET", "/v1/files"), ("GET", "/v1/models?x=1"), ("POST", "/v1/models")):
            code, _ = self._call(method, path, body={} if method == "POST" else None)
            self.assertEqual(code, 404)
        self.assertEqual(self.seen, [])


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
