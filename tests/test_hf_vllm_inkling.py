"""Pure-logic tests for scripts/hf_vllm_inkling.py and serve_inkling_vllm.sh (no GPU, no network, no HF calls)."""

from __future__ import annotations

import ast
import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("hf_vllm_inkling", ROOT / "scripts" / "hf_vllm_inkling.py")
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)
SH = ROOT / "scripts" / "serve_inkling_vllm.sh"


# -------------------------------------------------------------- stage selection

def test_parse_stages_all_and_canonical_order():
    assert mod.parse_stages("all") == list(mod.STAGES)
    assert mod.parse_stages("eval-base, parity ,merge") == ["merge", "parity", "eval-base"]
    assert mod.parse_stages("merge,merge") == ["merge"]


@pytest.mark.parametrize("bad", ["nope", "merge,typo", ","])
def test_parse_stages_rejects_unknown(bad):
    with pytest.raises(SystemExit):
        mod.parse_stages(bad)


def test_parse_parts():
    assert mod.parse_parts("ifeval,seeds") == ["seeds", "ifeval"]
    with pytest.raises(SystemExit):
        mod.parse_parts("seeds,swe")


# ------------------------------------------------------------ command building

def test_job_command_exact_shape():
    cmd = mod.build_job_command(stages=["parity", "eval-v2"], run_tag="t1")
    assert cmd[:7] == ["uvx", "--from", "huggingface_hub", "hf", "jobs", "run", "--flavor"]
    flat = " ".join(cmd)
    assert "--flavor rtx-pro-6000" in flat and "--timeout 45m" in flat and "--detach" in flat
    assert cmd[cmd.index("-s") + 1] == "HF_TOKEN"  # token by reference, never a value
    assert "STAGES=parity,eval-v2" in cmd and "RUN_TAG=t1" in cmd
    assert "hf://buckets/cioran123/phoneref-v2-eval:/bucket" in cmd
    assert cmd[-3:] == ["vllm/vllm-openai:inkling-2-mini", "bash",
                        "/bucket/inputs/src-overnight/scripts/serve_inkling_vllm.sh"]
    assert not any(a.startswith("HF_TOKEN=") for a in cmd)


def test_default_timeout_is_explicit_45m_and_cost_cap():
    assert mod.DEFAULT_TIMEOUT == "45m"
    assert mod.max_cost_usd("rtx-pro-6000", "45m") == pytest.approx(2.0625)
    assert mod.timeout_seconds("2h") == 7200
    with pytest.raises(SystemExit):
        mod.timeout_seconds("45")  # unit required, no silent default
    with pytest.raises(SystemExit, match="exceeds --max-usd"):
        mod.build_job_command(stages=["merge"], timeout="3h")
    mod.build_job_command(stages=["merge"], timeout="3h", max_usd=9.0)  # raising the cap works, on purpose


def test_launch_dry_run_prints_command_and_never_runs(monkeypatch, capsys):
    called = []
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: called.append(a))
    rc = mod.main(["launch", "--stages", "lora-upload,merge", "--run-tag", "x", "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0 and not called
    assert out.startswith("uvx --from huggingface_hub hf jobs run") and "STAGES=lora-upload,merge" in out


def test_run_tag_is_validated():
    with pytest.raises(SystemExit):
        mod.build_job_command(stages=["merge"], run_tag="bad tag; rm -rf /")


# ------------------------------------------------------ private-only HF repos

class FakeApi:
    def __init__(self, existing_private=True):
        self.calls, self.existing_private = [], existing_private

    def create_repo(self, **kw):
        self.calls.append(("create_repo", kw))

    def repo_info(self, **kw):
        self.calls.append(("repo_info", kw))
        return type("I", (), {"private": self.existing_private})()

    def upload_folder(self, **kw):
        self.calls.append(("upload_folder", kw))


def test_upload_creates_private_first_and_verifies():
    api = FakeApi()
    mod.upload_private(api, "cioran123/x", "/tmp/f")
    assert [c[0] for c in api.calls] == ["create_repo", "repo_info", "upload_folder"]
    assert api.calls[0][1]["private"] is True


def test_upload_refuses_existing_public_repo():
    api = FakeApi(existing_private=False)
    with pytest.raises(RuntimeError, match="not private"):
        mod.upload_private(api, "cioran123/x", "/tmp/f")
    assert all(c[0] != "upload_folder" for c in api.calls)


def test_every_create_repo_is_private_and_uploads_only_via_helper():
    tree = ast.parse((ROOT / "scripts" / "hf_vllm_inkling.py").read_text())
    n_create = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "create_repo":
            n_create += 1
            kw = {k.arg: k.value for k in node.keywords}
            assert isinstance(kw.get("private"), ast.Constant) and kw["private"].value is True
    assert n_create >= 1
    fn_with_upload = {
        fn.name
        for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef)
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "").startswith("upload_")
    }
    assert fn_with_upload == {"upload_private"}
    assert mod.LORA_REPO == "cioran123/phoneref-inkling-2-mini-v2-lora"
    assert mod.MERGED_REPO == "cioran123/phoneref-inkling-2-mini-v2-nvfp4"


def test_shell_never_uploads_or_creates_repos_directly():
    text = SH.read_text()
    code = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
    for banned in ("hf upload", "hf repo create", "huggingface-cli upload", "create_repo", "--public"):
        assert banned not in code
    assert "upload-repo --repo" in code and 'LORA_REPO="cioran123/phoneref-inkling-2-mini-v2-lora"' in text
    assert "trap sync_out EXIT" in text


def test_shell_syntax_and_flags():
    subprocess.run(["bash", "-n", str(SH)], check=True)
    text = SH.read_text()
    for flag in ("--reasoning-parser inkling", "--enable-auto-tool-choice", "--tool-call-parser inkling",
                 "--enable-prefix-caching", "--speculative-config", '"method":"dspark"'):
        assert flag in text
    for stage in mod.STAGES:  # every advertised stage is dispatched by the script
        assert f"want {stage}" in text


def test_stage_plan_has_no_secrets_or_checkpoints():
    plan = mod.stage_plan()
    rels = [rel for _src, rel in plan]
    assert "scripts/merge_inkling_nvfp4.py" in rels and "phoneref/chat.py" in rels
    assert any(r.startswith("data/real_ios/traces/") for r in rels)
    assert not any(r.endswith((".safetensors", ".pt", ".bin", ".pth")) or Path(r).name.startswith(".e") for r in rels)
    assert all(src.exists() for src, _ in plan)


# ---------------------------------------------------------------- pure helpers

def test_percentile_and_summary():
    assert mod.percentile([1, 2, 3, 4, 5], 50) == 3
    assert mod.percentile([1, 2, 3, 4, 5], 95) == pytest.approx(4.8)
    assert mod.percentile([], 50) is None
    rows = [{"ttft": 0.1, "total": 0.6, "completion_tokens": 51}, {"ttft": 0.2, "total": 1.2, "completion_tokens": 101}]
    s = mod.summarize_requests(rows, wall=2.0)
    assert s["decode_tok_s_mean"] == pytest.approx(100.0)
    assert s["aggregate_tok_s"] == pytest.approx(76.0)
    assert s["step_latency_p50_s"] == pytest.approx(0.9)


def test_compare_answers():
    ref = [{"task": "a", "step": 1, "tool": "tap", "args": {"ref": "@e1"}},
           {"task": "b", "step": 1, "tool": "done", "args": {"summary": "x"}}]
    got = [{"task": "a", "step": 1, "tool": "tap", "args": {"ref": "@e1"}},
           {"task": "b", "step": 1, "tool": "done", "args": {"summary": "y"}}]
    rep = mod.compare_answers(ref, got)
    assert (rep["tool_match"], rep["args_match"], rep["pass"]) == (2, 1, True)
    assert mod.compare_answers(ref, [got[0], {"error": "boom"}])["pass"] is False
    assert mod.compare_answers(ref, got[:1])["pass"] is False  # length mismatch


def test_action_matches():
    assert mod.action_matches("tap", {"ref": "@e3"}, "tap", {"ref": "@e3"}) == (True, True)
    assert mod.action_matches("tap", {"ref": "@e3"}, "tap", {"ref": "@e4"}) == (True, False)
    assert mod.action_matches("tap", {"ref": "@e3"}, "swipe", {}) == (False, False)
    assert mod.action_matches("type", {"ref": "@e2", "text": "hi"}, "type", {"ref": "@e2", "text": "hello"}) == (True, True)
    assert mod.action_matches("open_app", {"app": "Mail"}, "open_app", {"app": "mail"}) == (True, True)


def test_collect_prompts_are_real_phoneref_requests():
    prompts = mod.collect_prompts(5)
    assert len(prompts) == 5
    for p in prompts:
        body = p["body"]
        assert body["messages"][0]["role"] == "system" and body["tools"] and body["temperature"] == 0.0
    assert len({p["task"] for p in prompts}) >= 3
    assert prompts == mod.collect_prompts(5)  # deterministic: reference and vLLM see identical prompts


def test_real_trace_replay_requests():
    traces = mod.load_real_traces(ROOT / "data" / "real_ios" / "traces")
    assert len(traces) >= 20
    rows = next(r for r in traces.values() if len(r) > 1)
    b0 = mod.replay_request_bodies(rows, 0)
    assert [m["role"] for m in b0["messages"]] == ["system", "user"]
    b1 = mod.replay_request_bodies(rows, 1)
    assert [m["role"] for m in b1["messages"]] == ["system", "user", "assistant", "tool"]
    assert b1["messages"][1] == b0["messages"][1]  # initial snapshot pinned, prefix-cache friendly


# ------------------------------------------- client code against a fake server

@pytest.fixture()
def fake_server():
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            call = {"name": "tap", "arguments": json.dumps({"ref": "@e1"})}
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = [
                    {"choices": [{"delta": {"role": "assistant"}}]},
                    {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": call}]}}]},
                    {"choices": [], "usage": {"completion_tokens": 12}},
                ]
                for c in chunks:
                    self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                return
            out = json.dumps({"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [{"function": call}]}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


def test_query_bench_and_replay_against_fake_server(fake_server):
    prompts = mod.collect_prompts(5)
    ans = mod.query_tool_call(fake_server, prompts[0]["body"], "m")
    assert ans == {"tool": "tap", "args": {"ref": "@e1"}}
    rep = mod.run_bench(fake_server, "m", prompts, concurrencies=(1, 4), label="t")
    one = rep["by_concurrency"]["1"]
    assert one["requests"] >= 16 and one["completion_tokens"] == 12 * one["requests"]
    assert one["step_latency_p50_s"] is not None and rep["by_concurrency"]["4"]["aggregate_tok_s"] > 0
    rp = mod.run_replay(fake_server, "m", ROOT / "data" / "real_ios" / "traces", workers=4, limit=20)
    assert rp["steps"] == 20 and rp["errors"] == 0 and 0.0 <= rp["step_accuracy"] <= 1.0


def test_shell_python_shim_ablate_and_parity_gate():
    text = SH.read_text()
    assert 'command -v python >/dev/null 2>&1 || ln -sf "$(command -v python3)"' in text  # image has python3 only
    assert "PIP_BREAK_SYSTEM_PACKAGES=1" in text
    assert "PHONEREF_COMPACT_AX" in text and "PHONEREF_LOOP_RECOVERY" in text
    assert "parity_gate || return 1" in text and "REQUIRE_PARITY" in text
    assert mod.parse_stages("ablate,parity") == ["parity", "ablate"]
    assert mod.PRICE_PER_HOUR["cpu-xl"] == 1.0


def test_extra_env_src_prefix_and_v2_parts():
    cmd = mod.build_job_command(stages=["bench"], run_tag="t", extra_env=["BENCH_DSPARK_ONLY=1"],
                                src_prefix="inputs/src-x", eval_parts_v2=["bfcl", "ifeval"])
    assert "BENCH_DSPARK_ONLY=1" in cmd and "EVAL_PARTS_V2=bfcl,ifeval" in cmd
    assert "SRC=/bucket/inputs/src-x" in cmd and cmd[-1] == "/bucket/inputs/src-x/scripts/serve_inkling_vllm.sh"
    with pytest.raises(SystemExit):
        mod.build_job_command(stages=["bench"], extra_env=["X=$(rm -rf /)"])


def test_requests_pin_reasoning_effort_none():
    assert mod.REASONING_EFFORT == "none"
    text = SH.read_text()
    assert text.count("--reasoning-effort none") == 3  # bfcl + ifeval + official replay
    src = Path(mod.__file__).read_text()
    assert src.count("reasoning_effort=REASONING_EFFORT") == 2  # parity prompts + replay requests


def test_env_cannot_override_launcher_controlled_vars():
    for kv in ("HF_TOKEN=x", "RUN_TAG=../../x", "STAGES=all", "SRC=/x", "BUCKET_OUT_PREFIX=x"):
        with pytest.raises(SystemExit):
            mod.build_job_command(stages=["bench"], extra_env=[kv])
    mod.build_job_command(stages=["bench"], extra_env=["BFCL_LIMIT=200", "CUDA_LAUNCH_BLOCKING=1"])


def test_parity_gate_has_no_stale_fallback_when_parity_ran():
    text = SH.read_text()
    assert "never fall back to another run's result" in text
    assert "nothing to run" in text  # BENCH_DSPARK_ONLY with BENCH_DSPARK=0 is an error, not a green no-op
