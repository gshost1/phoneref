"""Pure-logic tests for scripts/hf_qwen35_eval.py and hf_qwen35_eval.sh (no GPU, no network, no HF calls)."""

from __future__ import annotations

import importlib.util
import json
import re
import shlex
import subprocess
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("hf_qwen35_eval", ROOT / "scripts" / "hf_qwen35_eval.py")
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)
SH = ROOT / "scripts" / "hf_qwen35_eval.sh"


# ------------------------------------------------------------------- launcher

def test_parse_parts():
    assert mod.parse_parts("all") == list(mod.EVAL_PARTS)
    assert mod.parse_parts("") == list(mod.EVAL_PARTS)
    assert mod.parse_parts("ifeval, replay") == ["replay", "ifeval"]
    with pytest.raises(SystemExit):
        mod.parse_parts("replay,swe")
    with pytest.raises(SystemExit):
        mod.parse_parts(",")


def test_timeout_and_cost():
    assert mod.timeout_seconds("40m") == 2400 and mod.timeout_seconds("2h") == 7200
    assert mod.max_cost_usd("l4x1", "40m") == pytest.approx(0.8 * 40 / 60)
    with pytest.raises(SystemExit):
        mod.timeout_seconds("40")
    with pytest.raises(SystemExit):
        mod.max_cost_usd("nope", "10m")


def test_build_job_command_base():
    cmd = mod.build_job_command(variant="base")
    assert cmd[:6] == ["uvx", "--from", "huggingface_hub", "hf", "jobs", "run"]
    assert cmd[cmd.index("--flavor") + 1] == "l4x1" and cmd[cmd.index("--timeout") + 1] == "40m"
    assert "--detach" in cmd and cmd.index("--detach") < cmd.index("--name")
    assert cmd[cmd.index("--name") + 1] == "phoneref-qwen35-eval-base"
    assert "MODEL_REPO=Qwen/Qwen3.5-4B" in cmd and "VARIANT=base" in cmd and "RUN_TAG=base" in cmd
    assert "BUCKET_OUT_PREFIX=outputs/eval-2026-12-06" in cmd
    assert f"hf://buckets/{mod.BUCKET}:/bucket" in cmd
    assert cmd[-3:] == [mod.IMAGE, "bash", "/bucket/inputs/src-eval/scripts/hf_qwen35_eval.sh"]
    assert mod.BUCKET == "cioran123/phoneref-qwen35-sft"


def test_build_job_command_sft_uses_private_merged_repo():
    cmd = mod.build_job_command(variant="sft", parts=["replay", "seeds"], run_tag="sft-retry", concurrency=8)
    assert "MODEL_REPO=cioran123/phoneref-qwen35-4b-sft-bf16" in cmd
    assert "EVAL_PARTS=replay,seeds" in cmd and "RUN_TAG=sft-retry" in cmd and "EVAL_CONCURRENCY=8" in cmd


def test_secret_is_passed_by_name_only():
    cmd = mod.build_job_command(variant="sft")
    assert cmd[cmd.index("-s") + 1] == "HF_TOKEN"  # the value is never in argv
    assert not any(re.search(r"hf_[A-Za-z0-9]{20,}", a) for a in cmd)


def test_max_usd_guard_and_bad_inputs():
    with pytest.raises(SystemExit, match="exceeds --max-usd"):
        mod.build_job_command(variant="base", timeout="2h")  # $1.60 > default $0.60
    assert mod.build_job_command(variant="base", timeout="2h", max_usd=2.0)
    with pytest.raises(SystemExit):
        mod.build_job_command(variant="nope")
    with pytest.raises(SystemExit):
        mod.build_job_command(variant="base", run_tag="a b;rm -rf /")


def test_default_worst_case_fits_the_budget():
    # two variants x worst case must stay well under the $2.00 track budget, leaving room for one retry
    per_job = mod.max_cost_usd(mod.FLAVOR, mod.DEFAULT_TIMEOUT)
    assert per_job <= mod.DEFAULT_MAX_USD and 3 * per_job <= 2.0


def test_served_name_is_not_qwen35():
    assert not mod.SERVED_NAME.lower().startswith("qwen3.5") and mod.SERVED_NAME == "phoneref-4b"
    assert 'SERVED=phoneref-4b' in SH.read_text()


def test_launch_dry_run_prints_and_submits_nothing(capsys, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("dry run must not execute anything"))
    assert mod.main(["launch", "--variant", "sft", "--dry-run"]) == 0
    out = capsys.readouterr()
    parts = shlex.split(out.out.strip())
    assert parts[4:6] == ["jobs", "run"] and "worst-case cost: $0.53" in out.err


def test_stage_plan_has_everything_and_no_secrets():
    rels = [rel for _, rel in mod.stage_plan()]
    for need in ("scripts/hf_qwen35_eval.py", "scripts/hf_qwen35_eval.sh", "scripts/replay_real_ios_traces.py",
                 "scripts/hf_openai_server.py", "scripts/score_ifeval.py", "phoneref/chat.py", "phoneref/cli.py"):
        assert need in rels, need
    assert sum(r.startswith("data/real_ios/traces/") and r.endswith(".jsonl") for r in rels) == 30
    assert not any(".env" in r or r.endswith((".safetensors", ".pt", ".pyc")) for r in rels)
    assert all(src.is_file() for src, _ in mod.stage_plan())


def test_stage_dry_run_does_not_call_hf(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("dry run must not execute anything"))
    assert mod.main(["stage", "--dry-run", "--stage-dir", str(tmp_path / "s")]) == 0
    assert "buckets sync" in capsys.readouterr().out
    assert (tmp_path / "s" / "scripts" / "hf_qwen35_eval.sh").exists()


# ----------------------------------------------------------------- bench maths

def test_percentile():
    assert mod.percentile([], 50) is None
    assert mod.percentile([1, 2, 3, 4], 50) == 2.5
    assert mod.percentile([7.0], 95) == 7.0


def test_pick_bench_items_spreads_over_traces():
    traces = {f"t{i}": [{} for _ in range(4)] for i in range(10)}
    items = mod.pick_bench_items(traces, 8)
    assert len(items) == 8 and len(set(items)) == 8
    assert len({t for t, _ in items}) >= 4
    assert mod.pick_bench_items({}, 5) == []
    assert len(mod.pick_bench_items({"a": [{}, {}]}, 16)) == 2


def test_summarize_requests():
    rows = [{"ttft": 0.1, "total": 1.1, "completion_tokens": 11, "prompt_tokens": 100},
            {"ttft": 0.3, "total": 2.3, "completion_tokens": 21, "prompt_tokens": 100}]
    s = mod.summarize_requests(rows, wall=2.0)
    assert s["requests"] == 2 and s["completion_tokens"] == 32 and s["prompt_tokens"] == 200
    assert s["decode_tok_s_mean"] == pytest.approx(10.0)  # (11-1)/1.0 and (21-1)/2.0
    assert s["step_latency_p50_s"] == pytest.approx(1.7) and s["aggregate_tok_s"] == pytest.approx(16.0)
    assert mod.summarize_requests([])["decode_tok_s_mean"] is None


def test_run_bench_with_fake_stream():
    calls = []

    def stream(body):
        calls.append(body["model"])
        return {"ttft": 0.1, "total": 0.5, "completion_tokens": 5, "prompt_tokens": 10}

    rep = mod.run_bench("http://x", "m", [{"messages": []}, {"messages": []}, {"messages": []}], concurrencies=(1, 4),
                        repeats=2, label="v", stream=stream)
    assert set(rep["by_concurrency"]) == {"1", "4"} and rep["label"] == "v"
    assert rep["by_concurrency"]["4"]["requests"] == 6
    assert len(calls) == 2 + 6 + 6 and set(calls) == {"m"}  # 2 warm-ups, then each level


def test_bench_survives_failed_requests():
    n = {"i": 0}

    def stream(body):
        n["i"] += 1
        if n["i"] % 3 == 0:
            raise TimeoutError("slow")
        return {"ttft": 0.1, "total": 0.5, "completion_tokens": 5, "prompt_tokens": 10}

    rep = mod.run_bench("http://x", "m", [{}, {}], concurrencies=(1,), repeats=3, stream=stream)
    lvl = rep["by_concurrency"]["1"]
    assert lvl["request_errors"] >= 1 and lvl["requests"] + lvl["request_errors"] == 6


def test_run_tag_and_nan_guard():
    for bad in (".", ".."):
        with pytest.raises(SystemExit):
            mod.build_job_command(variant="base", run_tag=bad)
    with pytest.raises(SystemExit):
        mod.build_job_command(variant="base", max_usd=float("nan"))


def test_summarize_picks_the_log_of_the_server_that_served(tmp_path):
    (tmp_path / "vllm-main.log").write_text("Prefix cache hit rate: 1.0%")
    (tmp_path / "vllm-nocache.log").write_text("Prefix cache hit rate: 9.0%")
    assert mod.summarize_run(tmp_path, "b")["vllm_log"]["prefix_cache_hit_rate_pct_last"] == 1.0
    (tmp_path / "server.txt").write_text("vllm prefix-caching OFF (first start failed)")
    assert mod.summarize_run(tmp_path, "b")["vllm_log"]["prefix_cache_hit_rate_pct_last"] == 9.0


def test_log_metrics():
    text = ("INFO Avg generation throughput: 41.5 tokens/s, Prefix cache hit rate: 10.0%\n"
            "INFO Avg generation throughput: 180.2 tokens/s, Running: 8 reqs, Prefix cache hit rate: 72.5%\n")
    assert mod.log_metrics(text) == {"prefix_cache_hit_rate_pct_last": 72.5, "prefix_cache_hit_rate_pct_max": 72.5,
                                     "vllm_gen_throughput_tok_s_peak": 180.2}
    assert mod.log_metrics("nothing")["prefix_cache_hit_rate_pct_last"] is None


def test_summarize_run(tmp_path):
    (tmp_path / "phoneref_seeds.json").write_text(json.dumps({
        "pass_rate_mean": 0.5, "pass_rate_std": 0.1, "unsafe_action_rate_mean": 0.2, "request_errors": 0,
        "per_seed": {"101": {"passed": 20, "count": 50, "pass_rate": 0.4, "results": ["big"]}}}))
    (tmp_path / "real_ios.json").write_text(json.dumps({"traces": 30, "steps": 113, "step_accuracy": 0.8, "rows": ["big"]}))
    (tmp_path / "bfcl.json").write_text(json.dumps({"score": 0.9, "by_category": {"simple": {"count": 5}}, "results": ["big"]}))
    (tmp_path / "ifeval.json").write_text(json.dumps({"score": 0.7, "count": 10, "prompt_level_strict_acc": 0.7, "results": ["big"]}))
    (tmp_path / "bench.json").write_text(json.dumps({"by_concurrency": {"1": {"step_latency_p50_s": 0.4}}}))
    (tmp_path / "server.txt").write_text("vllm prefix-caching on\n")
    (tmp_path / "stages.tsv").write_text("replay\t0\t60\nseeds\t1\t600\n")
    (tmp_path / "vllm-main.log").write_text("Prefix cache hit rate: 55.0%")
    card = mod.summarize_run(tmp_path, "sft")
    assert card["variant"] == "sft" and card["phoneref"]["pass_rate_mean"] == 0.5
    assert card["phoneref"]["per_seed"]["101"] == {"passed": 20, "count": 50, "pass_rate": 0.4}
    assert card["real_ios"]["step_accuracy"] == 0.8 and "rows" not in card["real_ios"]
    assert card["bfcl"]["score"] == 0.9 and card["ifeval"]["prompt_level_strict_acc"] == 0.7
    assert card["bench"]["1"]["step_latency_p50_s"] == 0.4
    assert card["server"] == "vllm prefix-caching on" and card["vllm_log"]["prefix_cache_hit_rate_pct_last"] == 55.0
    assert card["stages"] == {"replay": {"rc": 0, "secs": 60}, "seeds": {"rc": 1, "secs": 600}}
    assert "big" not in json.dumps(card)


def test_summarize_run_with_missing_parts(tmp_path):
    assert mod.summarize_run(tmp_path, "base") == {"variant": "base"}


# ------------------------------------------------------------------ fake server

def test_fake_server_answers_tool_and_stream_requests():
    import urllib.request

    t = threading.Thread(target=lambda: mod.cmd_fake_server(type("A", (), {"port": 18991})()), daemon=True)
    t.start()
    import time

    for _ in range(50):
        try:
            urllib.request.urlopen("http://127.0.0.1:18991/v1/models", timeout=1).read()
            break
        except OSError:
            time.sleep(0.1)
    body = {"model": "m", "messages": [{"role": "user", "content": "x"}], "tools": [{"type": "function"}]}
    req = urllib.request.Request("http://127.0.0.1:18991/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    msg = json.loads(urllib.request.urlopen(req).read())["choices"][0]["message"]
    assert msg["tool_calls"][0]["function"]["name"] == "done"
    r = mod.stream_request("http://127.0.0.1:18991/v1", dict(body, max_tokens=8))
    assert r["completion_tokens"] == 8 and r["prompt_tokens"] == 100 and r["total"] >= r["ttft"] >= 0


# ------------------------------------------------------------------- shell script

def test_shell_syntax_and_guards():
    assert subprocess.run(["bash", "-n", str(SH)], capture_output=True).returncode == 0
    text = SH.read_text()
    assert "trap sync_out EXIT" in text and "& wait $!" in text
    assert "--enable-prefix-caching" in text and "--tool-call-parser qwen3_coder" in text
    assert "hf_openai_server.py" in text  # fallback when vLLM cannot serve the model
    assert "hf upload" not in text and "HF_TOKEN=" not in text
    assert "enable_thinking" in text
    # phoneref eval, bfcl, ifeval and the real-iOS replay all receive the thinking-off body
    assert text.count('--extra-body "$EXTRA_BODY"') >= 4


def test_shell_missing_source_exits_2(tmp_path):
    env = {"PATH": "/usr/bin:/bin", "FAKE_SERVER": "1", "SRC": str(tmp_path / "nosrc"), "BUCKET_ROOT": str(tmp_path / "bk"),
           "WORKDIR": str(tmp_path / "w"), "OUT_LOCAL": str(tmp_path / "o")}
    r = subprocess.run(["bash", str(SH)], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "hf_qwen35_eval.py stage" in r.stdout
    # the EXIT trap still copied the log to the bucket
    assert (tmp_path / "bk" / "outputs" / "eval-2026-12-06" / "base" / "job.log").exists()


def test_v3_overrides_and_defaults_unchanged():
    cmd = mod.build_job_command(variant="sft-v3", bucket="Sberm/phoneref-qwen35-sft", src_prefix="inputs/src-eval-v3",
                                out_prefix="outputs/eval-2026-12-10-v3")
    assert "MODEL_REPO=Sberm/phoneref-qwen35-4b-sft-v3-bf16" in cmd and "RUN_TAG=sft-v3" in cmd
    assert "BUCKET_OUT_PREFIX=outputs/eval-2026-12-10-v3" in cmd and "SRC=/bucket/inputs/src-eval-v3" in cmd
    assert "hf://buckets/Sberm/phoneref-qwen35-sft:/bucket" in cmd
    assert cmd[-1] == "/bucket/inputs/src-eval-v3/scripts/hf_qwen35_eval.sh"
    assert "MODEL_REPO=x/y" in mod.build_job_command(variant="sft", model_repo="x/y")
    assert "SRC=/bucket/inputs/src-eval" in mod.build_job_command(variant="sft")  # default untouched


def test_launch_cli_dry_run_overrides(capsys):
    rc = mod.main(["launch", "--variant", "sft-v3", "--dry-run", "--bucket", "Sberm/b", "--src-prefix", "inputs/s",
                   "--out-prefix", "outputs/o"])
    out = capsys.readouterr().out
    assert rc == 0 and "hf://buckets/Sberm/b:/bucket" in out and "SRC=/bucket/inputs/s" in out
