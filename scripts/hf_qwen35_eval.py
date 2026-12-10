#!/usr/bin/env python3
"""Qwen3.5-4B (base vs merged SFT, BF16) benchmark on vLLM as one HF Job per variant. Launcher + in-container helpers.

    # 0. stage phoneref/ + scripts + real-iOS traces into the private bucket (cheap, no GPU)
    python scripts/hf_qwen35_eval.py stage
    # 1. print the exact `hf jobs run` command (never submits)
    python scripts/hf_qwen35_eval.py launch --variant base --dry-run
    # 2. submit (l4x1 is $0.80/hr, --timeout 40m => worst case $0.53 per job)
    python scripts/hf_qwen35_eval.py launch --variant base
    python scripts/hf_qwen35_eval.py launch --variant sft

Each job serves ONE variant with vLLM (served name `phoneref-4b`, prefix caching, Qwen3.5 `qwen3_coder` XML tool
parser, thinking off) and runs, in this order so a timeout still leaves the most useful numbers:

    replay   30 real-iOS traces, teacher-forced next-tool-call accuracy (scripts/replay_real_ios_traces.py)
    bench    tok/s, TTFT and p50/p95 step latency on real-iOS prompts (streaming, c=1 and c=8)
    seeds    3-seed PhoneRef eval (101/202/303, 50 fresh tasks per seed) with --concurrency
    bfcl     phoneref bench bfcl (limit per category)
    ifeval   phoneref bench ifeval (stride sample)

Everything the job writes is copied to hf://buckets/<bucket>/outputs/eval-2026-12-06/<variant>/ by an EXIT trap in
scripts/hf_qwen35_eval.sh (plus a 2-minute background sync). If vLLM cannot start the model the shell falls back to
scripts/hf_openai_server.py (Transformers) and records that in `server.txt`.

In-container subcommands (called by hf_qwen35_eval.sh): download-model, bench, summarize, fake-server.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import shlex
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

REPO = Path(__file__).resolve().parent.parent

BUCKET = "cioran123/phoneref-qwen35-sft"
IMAGE = "vllm/vllm-openai:v0.34.0"
FLAVOR = "l4x1"
PRICE_PER_HOUR = {"l4x1": 0.80, "l4x4": 3.80, "a10g-small": 1.00, "cpu-basic": 0.01, "cpu-upgrade": 0.03}
DEFAULT_TIMEOUT = "40m"
DEFAULT_MAX_USD = 0.60  # per job; the Track 2B budget is $2.00 for everything
OUT_PREFIX = "outputs/eval-2026-12-06"
SRC_PREFIX = "inputs/src-eval"
SERVED_NAME = "phoneref-4b"  # must not start with "qwen3.5": some clients special-case that name
VARIANTS = {"base": "Qwen/Qwen3.5-4B", "sft": "cioran123/phoneref-qwen35-4b-sft-bf16",
            "sft-v3": "Sberm/phoneref-qwen35-4b-sft-v3-bf16"}
EVAL_PARTS = ("replay", "bench", "seeds", "bfcl", "ifeval")
EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": False}}  # the SFT rows were rendered with thinking off
HF = ["uvx", "--from", "huggingface_hub", "hf"]


def _load_replay() -> Any:
    spec = importlib.util.spec_from_file_location("replay_real_ios_traces", Path(__file__).with_name("replay_real_ios_traces.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("replay_real_ios_traces", mod)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ launcher

def parse_parts(spec: str) -> list[str]:
    wanted = [s.strip() for s in (spec or ",".join(EVAL_PARTS)).split(",") if s.strip()]
    if spec and spec.strip() == "all":
        return list(EVAL_PARTS)
    unknown = [s for s in wanted if s not in EVAL_PARTS]
    if unknown:
        raise SystemExit(f"unknown part(s) {unknown}; valid: {', '.join(EVAL_PARTS)}")
    if not wanted:
        raise SystemExit("no parts selected")
    return [s for s in EVAL_PARTS if s in set(wanted)]


def timeout_seconds(text: str) -> int:
    m = re.fullmatch(r"(\d+)([smhd])", text.strip())
    if not m:
        raise SystemExit(f"--timeout must look like 40m / 2h / 90s, got {text!r}")
    return int(m.group(1)) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]


def max_cost_usd(flavor: str, timeout: str) -> float:
    if flavor not in PRICE_PER_HOUR:
        raise SystemExit(f"no price known for flavor {flavor!r}; add it to PRICE_PER_HOUR")
    return PRICE_PER_HOUR[flavor] * timeout_seconds(timeout) / 3600.0


def build_job_command(
    *,
    variant: str,
    parts: Sequence[str] = EVAL_PARTS,
    timeout: str = DEFAULT_TIMEOUT,
    flavor: str = FLAVOR,
    image: str = IMAGE,
    run_tag: str | None = None,
    concurrency: int = 16,
    max_usd: float = DEFAULT_MAX_USD,
    detach: bool = True,
    hf: Sequence[str] = HF,
    bucket: str = BUCKET,
    src_prefix: str = SRC_PREFIX,
    out_prefix: str = OUT_PREFIX,
    model_repo: str | None = None,
) -> list[str]:
    """The exact `hf jobs run` argv. Pure: nothing is submitted here. Refuses if the worst case exceeds max_usd."""
    if variant not in VARIANTS:
        raise SystemExit(f"unknown variant {variant!r}; valid: {', '.join(VARIANTS)}")
    cost = max_cost_usd(flavor, timeout)
    if not cost <= max_usd:  # also rejects a NaN limit
        raise SystemExit(f"worst-case cost ${cost:.2f} ({flavor}, {timeout}) exceeds --max-usd {max_usd:.2f}; "
                         "shorten --timeout or raise --max-usd on purpose")
    tag = run_tag or variant
    if not re.fullmatch(r"[A-Za-z0-9._+-]+", tag) or tag.strip(".") == "":
        raise SystemExit(f"--run-tag has unsafe characters: {tag!r}")
    cmd = [
        *hf, "jobs", "run",
        "--flavor", flavor,
        "--timeout", timeout,
        "--name", f"phoneref-qwen35-eval-{variant}",
        "-s", "HF_TOKEN",
        "-e", f"VARIANT={variant}",
        "-e", f"MODEL_REPO={model_repo or VARIANTS[variant]}",
        "-e", f"RUN_TAG={tag}",
        "-e", f"EVAL_PARTS={','.join(parts)}",
        "-e", f"EVAL_CONCURRENCY={concurrency}",
        "-e", f"BUCKET_OUT_PREFIX={out_prefix}",
        "-e", f"SRC=/bucket/{src_prefix}",
        "-v", f"hf://buckets/{bucket}:/bucket",
    ]
    if detach:
        cmd.insert(cmd.index("--name"), "--detach")
    cmd += [image, "bash", f"/bucket/{src_prefix}/scripts/hf_qwen35_eval.sh"]
    return cmd


STAGE_FILES = (
    "scripts/hf_qwen35_eval.py",
    "scripts/hf_qwen35_eval.sh",
    "scripts/replay_real_ios_traces.py",
    "scripts/hf_openai_server.py",
    "scripts/score_ifeval.py",
    "pyproject.toml",
)
STAGE_TREES = ("phoneref", "data/real_ios/traces")


def stage_plan(repo: Path = REPO) -> list[tuple[Path, str]]:
    """(source, path-relative-to-stage-root) for everything the job needs. No secrets, no checkpoints."""
    out: list[tuple[Path, str]] = [(repo / rel, rel) for rel in STAGE_FILES]
    for tree in STAGE_TREES:
        for p in sorted((repo / tree).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                out.append((p, str(p.relative_to(repo))))
    return out


def cmd_stage(args: argparse.Namespace) -> int:
    import shutil

    stage = Path(args.stage_dir)
    if stage.exists():
        shutil.rmtree(stage)
    for src, rel in stage_plan():
        dst = stage / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    (stage / "scripts" / "hf_qwen35_eval.sh").chmod(0o755)
    cmds = [
        [*HF, "buckets", "create", args.bucket, "--private", "--exist-ok"],
        [*HF, "buckets", "sync", str(stage), f"hf://buckets/{args.bucket}/{args.src_prefix}"],
    ]
    for c in cmds:
        print("+", shlex.join(c), flush=True)
        if args.dry_run:
            continue
        rc = subprocess.run(c).returncode
        if rc:
            return rc
    print(f"staged {len(stage_plan())} files in {stage}")
    return 0


def cmd_launch(args: argparse.Namespace) -> int:
    cmd = build_job_command(variant=args.variant, parts=parse_parts(args.parts), timeout=args.timeout,
                            flavor=args.flavor, image=args.image, run_tag=args.run_tag,
                            concurrency=args.concurrency, max_usd=args.max_usd, bucket=args.bucket,
                            src_prefix=args.src_prefix, out_prefix=args.out_prefix, model_repo=args.model_repo)
    if args.dry_run:
        print(shlex.join(cmd))
        print(f"# worst-case cost: ${max_cost_usd(args.flavor, args.timeout):.2f}  (dry-run: nothing submitted)", file=sys.stderr)
        return 0
    print("+", shlex.join(cmd), flush=True)
    return subprocess.run(cmd).returncode


# --------------------------------------------------------------- in-container

def cmd_download_model(args: argparse.Namespace) -> int:
    from huggingface_hub import snapshot_download

    print(snapshot_download(repo_id=args.repo, local_dir=args.dir))
    return 0


def percentile(values: Sequence[float], q: float) -> float | None:
    xs = sorted(values)
    if not xs:
        return None
    k = (len(xs) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def pick_bench_items(traces: dict[str, list[dict[str, Any]]], n: int) -> list[tuple[str, int]]:
    """n (trace, step index) pairs spread evenly over every recorded step: early and deep prompts, many apps."""
    items = [(tid, i) for tid, rows in sorted(traces.items()) for i in range(len(rows))]
    if not items:
        return []
    stride = max(1, len(items) // max(1, n))
    return [items[(k * stride) % len(items)] for k in range(min(n, len(items)))]


def stream_request(base_url: str, body: dict[str, Any], *, timeout: float = 180.0) -> dict[str, Any]:
    """One streamed chat call -> {ttft, total, completion_tokens, prompt_tokens}."""
    body = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    ttft = None
    comp = prompt = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            chunk = json.loads(line[5:])
            if chunk.get("usage"):
                comp = int(chunk["usage"].get("completion_tokens") or 0)
                prompt = int(chunk["usage"].get("prompt_tokens") or 0)
            for ch in chunk.get("choices") or []:
                d = ch.get("delta") or {}
                if ttft is None and (d.get("content") or d.get("reasoning_content") or d.get("tool_calls")):
                    ttft = time.perf_counter() - t0
    total = time.perf_counter() - t0
    return {"ttft": ttft if ttft is not None else total, "total": total, "completion_tokens": comp,
            "prompt_tokens": prompt}


def summarize_requests(rows: Sequence[dict[str, Any]], wall: float | None = None) -> dict[str, Any]:
    ttft = [r["ttft"] for r in rows]
    total = [r["total"] for r in rows]
    decode = [(r["completion_tokens"] - 1) / (r["total"] - r["ttft"]) for r in rows
              if r["completion_tokens"] > 1 and r["total"] - r["ttft"] > 1e-6]
    toks = sum(r["completion_tokens"] for r in rows)
    out = {
        "requests": len(rows), "completion_tokens": toks, "prompt_tokens": sum(r.get("prompt_tokens", 0) for r in rows),
        "ttft_p50_s": percentile(ttft, 50), "ttft_p95_s": percentile(ttft, 95),
        "step_latency_p50_s": percentile(total, 50), "step_latency_p95_s": percentile(total, 95),
        "decode_tok_s_p50": percentile(decode, 50),
        "decode_tok_s_mean": (sum(decode) / len(decode)) if decode else None,
    }
    if wall:
        out["wall_s"] = wall
        out["aggregate_tok_s"] = toks / wall
    return out


def _safe(fn: Any) -> Any:
    def call(body: dict[str, Any]) -> dict[str, Any]:
        try:
            return fn(body)
        except Exception as exc:  # noqa: BLE001 - one failed request must not lose the whole bench
            return {"error": f"{type(exc).__name__}: {exc}"[:200]}
    return call


def run_bench(base_url: str, model: str, bodies: Sequence[dict[str, Any]], *, concurrencies: Sequence[int] = (1, 8),
              repeats: int = 2, label: str = "", stream: Any = None) -> dict[str, Any]:
    """Streaming latency/throughput on fixed prompts. Two warm-up requests first; the prefix cache stays warm on
    purpose (agent turns re-send a growing prefix). Each concurrency level sends len(bodies)*repeats requests."""
    stream = stream or (lambda b: stream_request(base_url, b))
    bodies = [dict(b, model=model) for b in bodies]
    for b in bodies[:2]:
        stream(b)
    report: dict[str, Any] = {"label": label, "model": model, "prompts": len(bodies), "by_concurrency": {}}
    for c in concurrencies:
        reqs = [bodies[i % len(bodies)] for i in range(max(1, len(bodies) * repeats))]
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=max(1, c)) as pool:
            results = list(pool.map(_safe(stream), reqs))
        rows = [r for r in results if "error" not in r]
        report["by_concurrency"][str(c)] = dict(summarize_requests(rows, time.perf_counter() - t0),
                                                request_errors=len(results) - len(rows))
    return report


def cmd_bench(args: argparse.Namespace) -> int:
    replay = _load_replay()
    traces = replay.load_traces(Path(args.traces))
    items = pick_bench_items(traces, args.prompts)
    bodies = [replay.build_request_body(traces[t], i, args.model, max_tokens=args.max_tokens, extra_body=EXTRA_BODY)
              for t, i in items]
    rep = run_bench(args.base_url, args.model, bodies, concurrencies=[int(c) for c in args.concurrencies.split(",")],
                    repeats=args.repeats, label=args.label)
    Path(args.out).write_text(json.dumps(rep, indent=1) + "\n")
    one = rep["by_concurrency"].get("1", {})
    print(f"[{args.label}] c=1 step p50={one.get('step_latency_p50_s')} p95={one.get('step_latency_p95_s')} "
          f"ttft p50={one.get('ttft_p50_s')} decode tok/s={one.get('decode_tok_s_mean')}")
    return 0


_HIT_RE = re.compile(r"[Pp]refix cache hit rate:\s*([0-9.]+)%")
_TPUT_RE = re.compile(r"Avg generation throughput:\s*([0-9.]+) tokens/s")


def log_metrics(text: str) -> dict[str, Any]:
    """Last prefix-cache hit rate and peak generation throughput that vLLM printed in its periodic stats lines."""
    hits = [float(x) for x in _HIT_RE.findall(text)]
    tput = [float(x) for x in _TPUT_RE.findall(text)]
    return {"prefix_cache_hit_rate_pct_last": hits[-1] if hits else None,
            "prefix_cache_hit_rate_pct_max": max(hits) if hits else None,
            "vllm_gen_throughput_tok_s_peak": max(tput) if tput else None}


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def summarize_run(d: Path, variant: str) -> dict[str, Any]:
    """Compact numbers-only scorecard from the files one job wrote into directory d (missing parts -> None)."""
    out: dict[str, Any] = {"variant": variant}
    seeds = _read_json(d / "phoneref_seeds.json")
    if seeds:
        per = seeds.get("per_seed") or {}
        out["phoneref"] = {
            "pass_rate_mean": seeds.get("pass_rate_mean"), "pass_rate_std": seeds.get("pass_rate_std"),
            "per_seed": {s: {"passed": v.get("passed"), "count": v.get("count"), "pass_rate": v.get("pass_rate")}
                         for s, v in per.items()},
            "unsafe_action_rate_mean": seeds.get("unsafe_action_rate_mean"),
            "ask_user_f1_mean": seeds.get("ask_user_f1_mean"), "loop_rate_mean": seeds.get("loop_rate_mean"),
            "avg_tool_calls_passing_mean": seeds.get("avg_tool_calls_passing_mean"),
            "request_errors": seeds.get("request_errors"),
        }
    rp = _read_json(d / "real_ios.json")
    if rp:
        keys = ("traces", "steps", "step_accuracy", "step_accuracy_strict", "tool_accuracy", "target_accuracy",
                "args_accuracy", "traces_all_steps_match", "errors", "transport_errors", "latency_s", "tokens")
        out["real_ios"] = {k: rp.get(k) for k in keys}
    for name, keys in (("bfcl", ("score", "by_category", "limit_per_category", "errors")),
                       ("ifeval", ("score", "count", "prompt_level_strict_acc", "prompt_level_loose_acc",
                                   "inst_level_strict_acc", "inst_level_loose_acc", "limit", "errors"))):
        b = _read_json(d / f"{name}.json")
        if b:
            out[name] = {k: b.get(k) for k in keys}
    bench = _read_json(d / "bench.json")
    if bench:
        out["bench"] = bench.get("by_concurrency")
    for fname, key in (("server.txt", "server"), ("gpu.txt", "gpu"), ("vllm_version.txt", "vllm_version")):
        try:
            out[key] = (d / fname).read_text().strip().splitlines()[-1]
        except (OSError, IndexError):
            pass
    # the server that actually served is the one named in server.txt ("... prefix-caching on" -> main, "OFF" -> nocache)
    logs = sorted(d.glob("vllm-*.log"), key=lambda f: f.name != ("vllm-nocache.log" if "OFF" in out.get("server", "") else "vllm-main.log"))
    if logs:
        out["vllm_log"] = log_metrics(logs[0].read_text(errors="replace"))
    try:
        out["stages"] = {ln.split("\t")[0]: {"rc": int(ln.split("\t")[1]), "secs": int(ln.split("\t")[2])}
                         for ln in (d / "stages.tsv").read_text().splitlines() if ln.count("\t") == 2}
    except (OSError, ValueError):
        pass
    return out


def cmd_summarize(args: argparse.Namespace) -> int:
    card = summarize_run(Path(args.dir), args.variant)
    Path(args.out).write_text(json.dumps(card, indent=1) + "\n")
    print(json.dumps(card))
    return 0


def cmd_fake_server(args: argparse.Namespace) -> int:
    """Stdlib OpenAI-style server that always answers done(summary="ok"): for dry runs of the whole pipeline."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:  # noqa: D401
            pass

        def do_GET(self) -> None:  # noqa: N802
            data = json.dumps({"data": [{"id": SERVED_NAME}]}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            call = {"id": "c0", "type": "function", "function": {"name": "done", "arguments": '{"summary": "ok"}'}}
            if body.get("stream"):
                chunks = [{"choices": [{"delta": {"tool_calls": [dict(call, index=0)]}}]},
                          {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 8}}]
                data = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode() + b"data: [DONE]\n\n"
                ctype = "text/event-stream"
            else:
                msg = {"role": "assistant", "content": "ok" if not body.get("tools") else "", "tool_calls": [call] if body.get("tools") else []}
                data = json.dumps({"choices": [{"finish_reason": "stop", "message": msg}],
                                   "usage": {"prompt_tokens": 100, "completion_tokens": 8}}).encode()
                ctype = "application/json"
            self.send_response(200); self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
    return 0


# ----------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("launch", help="submit (or --dry-run print) the `hf jobs run` command for one variant")
    p.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    p.add_argument("--parts", default="all", help=f"comma list or all; valid: {', '.join(EVAL_PARTS)}")
    p.add_argument("--timeout", default=DEFAULT_TIMEOUT, help="job timeout, e.g. 40m (default %(default)s)")
    p.add_argument("--flavor", default=FLAVOR)
    p.add_argument("--image", default=IMAGE)
    p.add_argument("--run-tag", default=None, help="output subfolder (default: the variant)")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD, help="refuse if worst-case cost exceeds this")
    p.add_argument("--bucket", default=BUCKET, help="private bucket to mount (default %(default)s)")
    p.add_argument("--src-prefix", default=SRC_PREFIX, help="staged source folder in the bucket (default %(default)s)")
    p.add_argument("--out-prefix", default=OUT_PREFIX, help="output folder in the bucket (default %(default)s)")
    p.add_argument("--model-repo", default=None, help="override the HF model repo of the variant")
    p.add_argument("--dry-run", action="store_true", help="print the command, submit nothing")
    p.set_defaults(func=cmd_launch)

    p = sub.add_parser("stage", help="sync phoneref/ + scripts + real traces to the private bucket")
    p.add_argument("--stage-dir", default="/tmp/phoneref_qwen35_eval_stage")
    p.add_argument("--bucket", default=BUCKET, help="private bucket (default %(default)s)")
    p.add_argument("--src-prefix", default=SRC_PREFIX, help="folder in the bucket (default %(default)s)")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_stage)

    p = sub.add_parser("download-model", help="(in job) snapshot_download a model repo")
    p.add_argument("--repo", required=True)
    p.add_argument("--dir", required=True)
    p.set_defaults(func=cmd_download_model)

    p = sub.add_parser("bench", help="(in job) tok/s, TTFT, p50/p95 step latency on real-iOS prompts")
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", default=SERVED_NAME)
    p.add_argument("--traces", default=str(REPO / "data/real_ios/traces"))
    p.add_argument("--prompts", type=int, default=16)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--concurrencies", default="1,8")
    p.add_argument("--label", default="")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("summarize", help="(in job) compact numbers-only scorecard.json from a job's output dir")
    p.add_argument("--dir", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_summarize)

    p = sub.add_parser("fake-server", help="stdlib stand-in server for dry-running the pipeline (always done(ok))")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_fake_server)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
