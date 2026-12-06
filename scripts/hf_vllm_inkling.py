#!/usr/bin/env python3
"""Inkling-2-Mini (NVFP4) + v2 SFT LoRA on vLLM, as one HF Job. Launcher plus in-container helpers.

    # 0. stage phoneref/ + scripts + real-iOS traces into the private bucket (cheap, no GPU)
    python scripts/hf_vllm_inkling.py stage
    # 1. print the exact `hf jobs run` command (never submits)
    python scripts/hf_vllm_inkling.py launch --dry-run
    # 2. submit (only when you mean to spend money; ~$2.75/hr on rtx-pro-6000)
    python scripts/hf_vllm_inkling.py launch --stages lora-upload,merge,merged-upload,parity-ref
    python scripts/hf_vllm_inkling.py launch --stages parity,eval-v2,bench,eval-base

Stages (canonical order; pick any subset with --stages, or `all`):

    lora-upload    upload the v2 LoRA to a PRIVATE model repo
    merge          download base NVFP4, dry-run key mapping, surgical merge (scripts/merge_inkling_nvfp4.py)
    merged-upload  upload the merged checkpoint to a PRIVATE model repo
    parity-ref     transformers + PEFT reference answers for 5 prompts (tool name + args), before vLLM owns the GPU
    parity         vLLM on the merged model answers the same 5 prompts; compare to the reference
    eval-v2        phoneref eval (3 seeds, concurrent) + real-iOS replay + BFCL + IFEval on the v2 merged model
    ablate         zero-data inference ablations on the v2 model, one seed: PHONEREF_COMPACT_AX=1, PHONEREF_LOOP_RECOVERY=1
    bench          speed benchmark on the merged model: tok/s, TTFT, p50/p95 step latency, DSpark off then on
    eval-base      same evals as eval-v2 on the unmodified base model
    gguf           (CPU job is enough) llama.cpp convert_hf_to_gguf.py on the merged model (NVFP4 pass-through), CPU smoke
                   generation, and a PRIVATE upload to cioran123/phoneref-inkling-2-mini-v2-gguf only if the smoke passes

Everything the job writes is copied to hf://buckets/<bucket>/outputs/overnight-2026-12-06/<run-tag>/ from an EXIT
trap in scripts/serve_inkling_vllm.sh. Every HF repo this script creates is private (enforced in `ensure_private`).

In-container subcommands (called by serve_inkling_vllm.sh): upload-repo, download-repo, prompts, query, compare,
bench, replay.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

REPO = Path(__file__).resolve().parent.parent

BUCKET = "cioran123/phoneref-v2-eval"
IMAGE = "vllm/vllm-openai:inkling-2-mini"
FLAVOR = "rtx-pro-6000"
PRICE_PER_HOUR = {"cpu-basic": 0.01, "cpu-xl": 1.00, "rtx-pro-6000": 2.75, "h200": 5.00}
DEFAULT_TIMEOUT = "45m"
DEFAULT_MAX_USD = 4.0  # per job; the overnight budget is $10 shared
OUT_PREFIX = "outputs/overnight-2026-12-06"
SRC_PREFIX = "inputs/src-overnight"
ADAPTER_BUCKET_PATH = "inputs/adapter/v2/checkpoint-173"
BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
LORA_REPO = "cioran123/phoneref-inkling-2-mini-v2-lora"
GGUF_REPO = "cioran123/phoneref-inkling-2-mini-v2-gguf"
MERGED_REPO = "cioran123/phoneref-inkling-2-mini-v2-nvfp4"
SERVED_NAME = "phoneref"
REASONING_EFFORT = "none"  # SFT rows and eval_runner pin it; vLLM's template otherwise defaults to 0.9 (thinking)
HF = ["uvx", "--from", "huggingface_hub", "hf"]

# set by the launcher itself (or a secret); never overridable through --env
RESERVED_ENV = frozenset({"HF_TOKEN", "STAGES", "RUN_TAG", "SRC", "BUCKET_OUT_PREFIX", "EVAL_PARTS", "EVAL_PARTS_V2", "EVAL_CONCURRENCY", "BENCH_DSPARK"})
STAGES = ("lora-upload", "merge", "merged-upload", "parity-ref", "parity", "eval-v2", "ablate", "bench", "eval-base", "gguf")
EVAL_PARTS = ("seeds", "replay", "bfcl", "ifeval")


# ------------------------------------------------------------------ launcher

def parse_stages(spec: str) -> list[str]:
    """`all` or a comma list -> stages in canonical order. Unknown names fail loudly."""
    spec = (spec or "all").strip()
    if spec == "all":
        return list(STAGES)
    wanted = [s.strip() for s in spec.split(",") if s.strip()]
    unknown = [s for s in wanted if s not in STAGES]
    if unknown:
        raise SystemExit(f"unknown stage(s) {unknown}; valid: {', '.join(STAGES)}")
    if not wanted:
        raise SystemExit("no stages selected")
    return [s for s in STAGES if s in set(wanted)]


def parse_parts(spec: str) -> list[str]:
    wanted = [s.strip() for s in (spec or ",".join(EVAL_PARTS)).split(",") if s.strip()]
    unknown = [s for s in wanted if s not in EVAL_PARTS]
    if unknown:
        raise SystemExit(f"unknown eval part(s) {unknown}; valid: {', '.join(EVAL_PARTS)}")
    return [s for s in EVAL_PARTS if s in set(wanted)]


def timeout_seconds(text: str) -> int:
    m = re.fullmatch(r"(\d+)([smhd])", text.strip())
    if not m:
        raise SystemExit(f"--timeout must look like 45m / 2h / 90s, got {text!r}")
    return int(m.group(1)) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]


def max_cost_usd(flavor: str, timeout: str) -> float:
    if flavor not in PRICE_PER_HOUR:
        raise SystemExit(f"no price known for flavor {flavor!r}; add it to PRICE_PER_HOUR")
    return PRICE_PER_HOUR[flavor] * timeout_seconds(timeout) / 3600.0


def build_job_command(
    *,
    stages: Sequence[str],
    timeout: str = DEFAULT_TIMEOUT,
    flavor: str = FLAVOR,
    image: str = IMAGE,
    run_tag: str | None = None,
    eval_parts: Sequence[str] = EVAL_PARTS,
    dspark_bench: bool = True,
    eval_concurrency: int = 16,
    max_usd: float = DEFAULT_MAX_USD,
    detach: bool = True,
    hf: Sequence[str] = HF,
    src_prefix: str = SRC_PREFIX,
    eval_parts_v2: Sequence[str] | None = None,
    extra_env: Sequence[str] = (),
) -> list[str]:
    """The exact `hf jobs run` argv. Pure: nothing is submitted here."""
    stages = list(stages)
    cost = max_cost_usd(flavor, timeout)
    if cost > max_usd:
        raise SystemExit(
            f"worst-case cost ${cost:.2f} ({flavor}, {timeout}) exceeds --max-usd {max_usd:.2f}; "
            "shorten --timeout or raise --max-usd on purpose"
        )
    tag = run_tag or time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + "-" + "+".join(stages)
    if not re.fullmatch(r"[A-Za-z0-9._+-]+", tag):
        raise SystemExit(f"--run-tag has unsafe characters: {tag!r}")
    cmd = [
        *hf, "jobs", "run",
        "--flavor", flavor,
        "--timeout", timeout,
        "--name", "phoneref-inkling-vllm",
        "-s", "HF_TOKEN",
        "-e", f"STAGES={','.join(stages)}",
        "-e", f"RUN_TAG={tag}",
        "-e", f"EVAL_PARTS={','.join(eval_parts)}",
        "-e", f"EVAL_CONCURRENCY={eval_concurrency}",
        "-e", f"BENCH_DSPARK={'1' if dspark_bench else '0'}",
        "-e", f"BUCKET_OUT_PREFIX={OUT_PREFIX}",
        "-e", f"SRC=/bucket/{src_prefix}",
        "-v", f"hf://buckets/{BUCKET}:/bucket",
    ]
    for kv in extra_env:
        if kv.split("=", 1)[0] in RESERVED_ENV:
            raise SystemExit(f"--env cannot set {kv.split('=', 1)[0]}: the launcher controls it")
        if not re.fullmatch(r"[A-Z_][A-Z0-9_]*=[A-Za-z0-9._,:/+-]*", kv):
            raise SystemExit(f"--env must be KEY=VALUE with safe characters, got {kv!r}")
        cmd[cmd.index("-v"):cmd.index("-v")] = ["-e", kv]
    if eval_parts_v2:
        cmd[cmd.index("-v"):cmd.index("-v")] = ["-e", f"EVAL_PARTS_V2={','.join(eval_parts_v2)}"]
    if detach:
        cmd.insert(cmd.index("--name"), "--detach")
    cmd += [image, "bash", f"/bucket/{src_prefix}/scripts/serve_inkling_vllm.sh"]
    return cmd


STAGE_FILES = (
    "scripts/hf_vllm_inkling.py",
    "scripts/merge_inkling_nvfp4.py",
    "scripts/serve_inkling_vllm.sh",
    "scripts/hf_openai_server.py",
    "scripts/score_ifeval.py",
    "scripts/replay_real_ios_traces.py",
    "pyproject.toml",
)
STAGE_TREES = ("phoneref", "data/real_ios/traces")
_IGNORE = ("__pycache__", "*.pyc")


def stage_plan(repo: Path = REPO) -> list[tuple[Path, str]]:
    """(source, path-relative-to-stage-root) for everything the job needs. No secrets, no checkpoints."""
    out: list[tuple[Path, str]] = []
    for rel in STAGE_FILES:
        out.append((repo / rel, rel))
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
    (stage / "scripts" / "serve_inkling_vllm.sh").chmod(0o755)
    cmds = [
        [*HF, "buckets", "create", BUCKET, "--private", "--exist-ok"],
        [*HF, "buckets", "sync", str(stage), f"hf://buckets/{BUCKET}/{args.src_prefix}"],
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
    cmd = build_job_command(
        stages=parse_stages(args.stages),
        timeout=args.timeout,
        flavor=args.flavor,
        image=args.image,
        run_tag=args.run_tag,
        eval_parts=parse_parts(args.eval_parts),
        dspark_bench=not args.no_dspark_bench,
        eval_concurrency=args.eval_concurrency,
        max_usd=args.max_usd,
        src_prefix=args.src_prefix,
        eval_parts_v2=parse_parts(args.eval_parts_v2) if args.eval_parts_v2 else None,
        extra_env=args.env,
    )
    if args.dry_run:
        print(shlex.join(cmd))
        print(f"# worst-case cost: ${max_cost_usd(args.flavor, args.timeout):.2f}  (dry-run: nothing submitted)", file=sys.stderr)
        return 0
    print("+", shlex.join(cmd), flush=True)
    return subprocess.run(cmd).returncode


# ------------------------------------------------- private HF repos (in-job)

def ensure_private(api: Any, repo_id: str, *, repo_type: str = "model") -> None:
    """Create *repo_id* as PRIVATE (or confirm an existing repo is) and refuse to continue otherwise."""
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=True, exist_ok=True)
    info = api.repo_info(repo_id=repo_id, repo_type=repo_type)
    if getattr(info, "private", None) is not True:
        raise RuntimeError(f"{repo_type} repo {repo_id} is not private; refusing to upload")


def upload_private(api: Any, repo_id: str, folder: str, *, repo_type: str = "model", message: str = "upload") -> None:
    """The only upload path in this file: create/verify private first, then push *folder*."""
    ensure_private(api, repo_id, repo_type=repo_type)
    api.upload_folder(repo_id=repo_id, repo_type=repo_type, folder_path=folder, commit_message=message)


def cmd_upload_repo(args: argparse.Namespace) -> int:
    from huggingface_hub import HfApi

    upload_private(HfApi(), args.repo, args.folder, message=args.message)
    print(f"uploaded {args.folder} -> private repo {args.repo}")
    return 0


def cmd_download_repo(args: argparse.Namespace) -> int:
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo_id=args.repo, local_dir=args.dir)
    print(path)
    return 0


# --------------------------------------------------------- prompts / client

def collect_prompts(n: int, *, fresh_seed: int = 7, seed: int = 101, solve_pool: int = 24) -> list[dict[str, Any]]:
    """Real PhoneRef chat requests (system + task + snapshot + tool history) taken from oracle trajectories.

    Spread across tasks and episode depth so the set covers first steps and multi-turn prefixes. Deterministic.
    """
    sys.path.insert(0, str(REPO))
    from phoneref.chat import OpenAICompatPolicy
    from phoneref.eval_runner import load_eval_tasks, make_oracle_policy
    from phoneref.runner import run_episode
    from phoneref.sim.simulator import iPhoneSimulator

    tasks = load_eval_tasks(fresh_seed=fresh_seed + seed, eval_count=solve_pool, solve_oracle=True)
    builder = OpenAICompatPolicy("http://unused/v1", SERVED_NAME, temperature=0.0, reasoning_effort=REASONING_EFFORT)
    pool: list[dict[str, Any]] = []
    for task in tasks:
        oracle = make_oracle_policy(task)
        recorded: list[dict[str, Any]] = []

        def policy(instr, snap, hist, _o=oracle, _rec=recorded):
            _rec.append({"task": task.task_id, "step": len(hist) + 1,
                         "body": builder.build_request_body(instr, snap, list(hist))})
            return _o(instr, snap, hist)

        run_episode(iPhoneSimulator(task.initial_state, layout=task.layout), task.instruction, policy,
                    max_steps=25, user_reply_fn=lambda _q, _t=task: _t.user_reply)
        pool.extend(recorded)
    if not pool:
        raise RuntimeError("no oracle prompts collected")
    # even stride over the pool -> distinct tasks and depths
    stride = max(1, len(pool) // n)
    return [pool[i * stride % len(pool)] for i in range(n)]


def chat(base_url: str, body: dict[str, Any], *, timeout: float = 120.0) -> dict[str, Any]:
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def query_tool_call(base_url: str, body: dict[str, Any], model: str) -> dict[str, Any]:
    sys.path.insert(0, str(REPO))
    from phoneref.chat import parse_tool_call_response

    body = dict(body, model=model, max_tokens=512)
    try:
        tool, args = parse_tool_call_response(chat(base_url, body))
        return {"tool": tool, "args": args}
    except Exception as exc:  # noqa: BLE001 - a failed prompt is data, not a crash
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}


def cmd_prompts(args: argparse.Namespace) -> int:
    Path(args.out).write_text(json.dumps(collect_prompts(args.n), indent=1))
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    prompts = json.loads(Path(args.prompts).read_text())
    answers = [{"task": p["task"], "step": p["step"], **query_tool_call(args.base_url, p["body"], args.model)}
               for p in prompts]
    Path(args.out).write_text(json.dumps(answers, indent=1))
    print(json.dumps(answers)[:2000])
    return 0


def compare_answers(ref: Sequence[dict[str, Any]], got: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Tool name + args equality between the transformers+PEFT reference and vLLM-merged answers."""
    rows = []
    for r, g in zip(ref, got):
        name_ok = "tool" in r and r.get("tool") == g.get("tool")
        args_ok = name_ok and r.get("args") == g.get("args")
        rows.append({"task": r.get("task"), "step": r.get("step"), "ref": r, "got": g,
                     "tool_match": bool(name_ok), "args_match": bool(args_ok)})
    n = len(rows)
    return {
        "count": n,
        "length_mismatch": len(ref) != len(got),
        "tool_match": sum(r["tool_match"] for r in rows),
        "args_match": sum(r["args_match"] for r in rows),
        "pass": n > 0 and len(ref) == len(got) and all(r["tool_match"] for r in rows),
        "rows": rows,
    }


def cmd_compare(args: argparse.Namespace) -> int:
    rep = compare_answers(json.loads(Path(args.ref).read_text()), json.loads(Path(args.got).read_text()))
    Path(args.out).write_text(json.dumps(rep, indent=1))
    print(f"parity: tool {rep['tool_match']}/{rep['count']}  args {rep['args_match']}/{rep['count']}  pass={rep['pass']}")
    return 0 if rep["pass"] else 1


# ----------------------------------------------------------------- benchmark

def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile, q in [0, 100]."""
    xs = sorted(values)
    if not xs:
        return None
    k = (len(xs) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def stream_request(base_url: str, body: dict[str, Any], *, timeout: float = 180.0) -> dict[str, Any]:
    """One streamed chat call -> {ttft, total, completion_tokens}."""
    body = dict(body, stream=True, stream_options={"include_usage": True}, max_tokens=body.get("max_tokens", 512))
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    ttft = None
    tokens = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            chunk = json.loads(line[5:])
            if chunk.get("usage"):
                tokens = int(chunk["usage"].get("completion_tokens") or 0)
            for ch in chunk.get("choices") or []:
                d = ch.get("delta") or {}
                if ttft is None and (d.get("content") or d.get("reasoning_content") or d.get("reasoning")
                                     or d.get("tool_calls")):
                    ttft = time.perf_counter() - t0
    total = time.perf_counter() - t0
    return {"ttft": ttft if ttft is not None else total, "total": total, "completion_tokens": tokens}


def summarize_requests(rows: Sequence[dict[str, Any]], wall: float | None = None) -> dict[str, Any]:
    ttft = [r["ttft"] for r in rows]
    total = [r["total"] for r in rows]
    decode = [(r["completion_tokens"] - 1) / (r["total"] - r["ttft"]) for r in rows
              if r["completion_tokens"] > 1 and r["total"] - r["ttft"] > 1e-6]
    toks = sum(r["completion_tokens"] for r in rows)
    out = {
        "requests": len(rows),
        "completion_tokens": toks,
        "ttft_p50_s": percentile(ttft, 50), "ttft_p95_s": percentile(ttft, 95),
        "step_latency_p50_s": percentile(total, 50), "step_latency_p95_s": percentile(total, 95),
        "decode_tok_s_p50": percentile(decode, 50),
        "decode_tok_s_mean": (sum(decode) / len(decode)) if decode else None,
    }
    if wall:
        out["wall_s"] = wall
        out["aggregate_tok_s"] = toks / wall
    return out


def run_bench(base_url: str, model: str, prompts: Sequence[dict[str, Any]], *,
              concurrencies: Sequence[int] = (1, 8, 32), label: str = "") -> dict[str, Any]:
    bodies = [dict(p["body"], model=model) for p in prompts]
    for b in bodies[:2]:  # warmup (CUDA graphs, prefix cache stays warm on purpose: agent turns reuse prefixes)
        stream_request(base_url, b)
    report: dict[str, Any] = {"label": label, "model": model, "prompts": len(bodies), "by_concurrency": {}}
    for c in concurrencies:
        reqs = [bodies[i % len(bodies)] for i in range(max(2 * c, 16))]
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=c) as pool:
            rows = list(pool.map(lambda b: stream_request(base_url, b), reqs))
        report["by_concurrency"][str(c)] = summarize_requests(rows, time.perf_counter() - t0)
    return report


def cmd_bench(args: argparse.Namespace) -> int:
    prompts = json.loads(Path(args.prompts).read_text())
    rep = run_bench(args.base_url, args.model, prompts, label=args.label,
                    concurrencies=[int(c) for c in args.concurrencies.split(",")])
    Path(args.out).write_text(json.dumps(rep, indent=1))
    one = rep["by_concurrency"].get("1", {})
    print(f"[{args.label}] c=1 step p50={one.get('step_latency_p50_s')} p95={one.get('step_latency_p95_s')} "
          f"ttft p50={one.get('ttft_p50_s')} decode tok/s={one.get('decode_tok_s_mean')}")
    return 0


# ----------------------------------------------------- real-iOS trace replay

def load_real_traces(trace_dir: Path) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(trace_dir.glob("*.jsonl")):
        rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        rows = [r for r in rows if "before_elements" in r and "action" in r]
        if rows:
            out[p.stem] = sorted(rows, key=lambda r: r.get("step", 0))
    return out


def action_matches(gold_tool: str, gold_args: dict[str, Any], pred_tool: str, pred_args: dict[str, Any]) -> tuple[bool, bool]:
    """(tool_match, step_match). step_match also needs the same ref / direction / app (free text is not compared)."""
    if gold_tool != pred_tool:
        return False, False
    for key in ("ref", "direction", "app"):
        if gold_args.get(key) not in (None, ""):
            if str(gold_args[key]).strip().lower() != str(pred_args.get(key, "")).strip().lower():
                return True, False
    return True, True


def replay_request_bodies(trace: Sequence[dict[str, Any]], step_index: int) -> dict[str, Any]:
    """Request for step *step_index* with the gold prefix as history (teacher-forced, one request per step)."""
    sys.path.insert(0, str(REPO))
    from types import SimpleNamespace

    from phoneref.chat import OpenAICompatPolicy
    from phoneref.runner import StepRecord

    first = SimpleNamespace(text="\n".join(trace[0]["before_elements"]))
    history = []
    for i in range(step_index):
        row = trace[i]
        nxt = trace[i + 1] if i + 1 < len(trace) else row
        history.append(StepRecord(step=i + 1, tool=row["action"], arguments=dict(row.get("args") or {}),
                                  observation="\n".join(nxt["before_elements"] if i + 1 < len(trace)
                                                        else row.get("after_elements") or [])))
    cur = SimpleNamespace(text="\n".join(trace[step_index]["before_elements"]))
    policy = OpenAICompatPolicy("http://unused/v1", SERVED_NAME, temperature=0.0, reasoning_effort=REASONING_EFFORT)
    body = policy.build_request_body(trace[0]["task"], first, [])  # pins the initial snapshot for this task
    if step_index:
        body = policy.build_request_body(trace[0]["task"], cur, history)
    return body


def run_replay(base_url: str, model: str, trace_dir: Path, *, workers: int = 16, limit: int = 0) -> dict[str, Any]:
    traces = load_real_traces(trace_dir)
    items = [(tid, i) for tid, rows in traces.items() for i in range(len(rows))]
    if limit:
        items = items[:limit]

    def one(item: tuple[str, int]) -> dict[str, Any]:
        tid, i = item
        gold = traces[tid][i]
        body = replay_request_bodies(traces[tid], i)
        ans = query_tool_call(base_url, body, model)
        if "error" in ans:
            return {"trace": tid, "step": i + 1, "gold": [gold["action"], gold.get("args")], "error": ans["error"],
                    "tool_match": False, "step_match": False}
        t_ok, s_ok = action_matches(gold["action"], dict(gold.get("args") or {}), ans["tool"], ans["args"])
        return {"trace": tid, "step": i + 1, "gold": [gold["action"], gold.get("args")],
                "pred": [ans["tool"], ans["args"]], "tool_match": t_ok, "step_match": s_ok}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, items))
    n = len(rows)
    per_trace: dict[str, list[bool]] = {}
    for r in rows:
        per_trace.setdefault(r["trace"], []).append(r["step_match"])
    return {
        "traces": len(per_trace), "steps": n,
        "tool_accuracy": sum(r["tool_match"] for r in rows) / n if n else 0.0,
        "step_accuracy": sum(r["step_match"] for r in rows) / n if n else 0.0,
        "traces_all_steps_match": sum(all(v) for v in per_trace.values()),
        "errors": sum(1 for r in rows if "error" in r),
        "rows": rows,
    }


def cmd_replay(args: argparse.Namespace) -> int:
    rep = run_replay(args.base_url, args.model, Path(args.traces), workers=args.workers, limit=args.limit)
    Path(args.out).write_text(json.dumps(rep, indent=1))
    print(f"replay: {rep['traces']} traces / {rep['steps']} steps  step_acc={rep['step_accuracy']:.3f} "
          f"tool_acc={rep['tool_accuracy']:.3f} errors={rep['errors']}")
    return 0


# ----------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("launch", help="submit (or --dry-run print) the `hf jobs run` command")
    p.add_argument("--stages", default="all", help=f"comma list or all; valid: {', '.join(STAGES)}")
    p.add_argument("--timeout", default=DEFAULT_TIMEOUT, help="job timeout, e.g. 45m (default %(default)s)")
    p.add_argument("--flavor", default=FLAVOR)
    p.add_argument("--image", default=IMAGE)
    p.add_argument("--run-tag", default=None, help="output subfolder under outputs/overnight-2026-12-06/")
    p.add_argument("--eval-parts", default=",".join(EVAL_PARTS), help=f"subset of {', '.join(EVAL_PARTS)}")
    p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE", help="extra job env var (repeatable), e.g. BENCH_DSPARK_ONLY=1")
    p.add_argument("--eval-parts-v2", default="", help="parts for eval-v2 only (default: --eval-parts)")
    p.add_argument("--eval-concurrency", type=int, default=16)
    p.add_argument("--no-dspark-bench", action="store_true", help="skip the DSpark-on pass in `bench`")
    p.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD, help="refuse if worst-case cost exceeds this")
    p.add_argument("--src-prefix", default=SRC_PREFIX, help="bucket folder holding the staged scripts (use a new one when a job is running)")
    p.add_argument("--dry-run", action="store_true", help="print the command, submit nothing")
    p.set_defaults(func=cmd_launch)

    p = sub.add_parser("stage", help="sync phoneref/ + scripts + real traces to the private bucket")
    p.add_argument("--stage-dir", default="/tmp/phoneref_inkling_vllm_stage")
    p.add_argument("--src-prefix", default=SRC_PREFIX)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_stage)

    p = sub.add_parser("upload-repo", help="(in job) upload a folder to a PRIVATE model repo")
    p.add_argument("--repo", required=True)
    p.add_argument("--folder", required=True)
    p.add_argument("--message", default="upload")
    p.set_defaults(func=cmd_upload_repo)

    p = sub.add_parser("download-repo", help="(in job) snapshot_download a repo")
    p.add_argument("--repo", required=True)
    p.add_argument("--dir", required=True)
    p.set_defaults(func=cmd_download_repo)

    p = sub.add_parser("prompts", help="(in job) write N real PhoneRef chat requests as JSON")
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_prompts)

    p = sub.add_parser("query", help="(in job) answer prompts via an OpenAI-compatible server -> tool + args JSON")
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_query)

    p = sub.add_parser("compare", help="(in job) parity: reference vs vLLM answers")
    p.add_argument("--ref", required=True)
    p.add_argument("--got", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("bench", help="(in job) tok/s, TTFT, p50/p95 step latency")
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", default=SERVED_NAME)
    p.add_argument("--prompts", required=True)
    p.add_argument("--label", default="")
    p.add_argument("--concurrencies", default="1,8,32")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("replay", help="(in job) step-level replay of real-iOS traces through the model")
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", default=SERVED_NAME)
    p.add_argument("--traces", default=str(REPO / "data/real_ios/traces"))
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_replay)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
