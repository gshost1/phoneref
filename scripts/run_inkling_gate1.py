#!/usr/bin/env python3
"""Gate 1 (real-iOS 30-trace replay + PhoneRef seed 101 + BFCL) for one Inkling-2-Mini NVFP4 repo, as one HF Job.

    python scripts/run_inkling_gate1.py stage                      # upload source to a PRIVATE Sberm dataset repo
    python scripts/run_inkling_gate1.py launch v3-100 --dry-run    # print the exact `hf jobs run` argv
    python scripts/run_inkling_gate1.py launch v3-100              # SPENDS MONEY (<= $1.38 worst case, 30m cap)
    python scripts/run_inkling_gate1.py launch v3-030
    python scripts/run_inkling_gate1.py unstage                    # delete the temporary source repo

In-container: `python run_inkling_gate1.py job` (downloads the model, starts vLLM exactly as scripts/serve_inkling_vllm.sh:
--reasoning-parser inkling --tool-call-parser inkling, no DSpark, max-model-len 32768, gpu-util 0.90, reasoning_effort=none),
runs the scorers, and prints `GATE1_RESULT <json>` lines to the job log. The HF token is passed as a job secret, never printed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC_REPO = "Sberm/phoneref-gate1-src"  # private dataset, deleted after the run
IMAGE = "vllm/vllm-openai:inkling-2-mini"
FLAVOR = "rtx-pro-6000"
PRICE_PER_HOUR = 2.75
TIMEOUT = "30m"
BASE_MODEL_REPO = "thinkingmachines/Inkling-2-Mini"
VARIANTS = {
    "v3-100": "Sberm/phoneref-inkling-2-mini-v3-nvfp4",
    "v3-030": "Sberm/phoneref-inkling-2-mini-v3-scale03-nvfp4",
    "v4-ckpt72": "Sberm/phoneref-inkling-2-mini-v4-ckpt72-lora",
    "v4-ckpt40": "Sberm/phoneref-inkling-2-mini-v4-ckpt40-lora",
    "v4-ckpt60": "Sberm/phoneref-inkling-2-mini-v4-ckpt60-lora",
    "v4-ckpt72-070": "Sberm/phoneref-inkling-2-mini-v4-ckpt72-lora",
    "v4-1-ckpt110": "Sberm/phoneref-inkling-2-mini-v4-1-ckpt110-lora",
    "v4-1-ckpt80": "Sberm/phoneref-inkling-2-mini-v4-1-ckpt80-lora",
    "v4-1-ckpt60": "Sberm/phoneref-inkling-2-mini-v4-1-ckpt60-lora",
    "v4-1-ckpt40": "Sberm/phoneref-inkling-2-mini-v4-1-ckpt40-lora",
    "v4-1-ckpt110-055": "Sberm/phoneref-inkling-2-mini-v4-1-ckpt110-lora",
}
VARIANT_SCALE_MULT = {
    "v4-ckpt72-070": 0.7,
    "v4-1-ckpt110-055": 0.55,
}
TOKEN_FILE = Path.home() / ".cache" / "huggingface" / "token"
HF = ["uvx", "--from", "huggingface_hub", "hf"]
SERVED = "phoneref"
STAGE_FILES = (
    "scripts/hf_vllm_inkling.py",
    "scripts/replay_real_ios_traces.py",
    "scripts/run_inkling_gate1.py",
    "scripts/merge_inkling_nvfp4.py",
    "pyproject.toml",
)
STAGE_TREES = ("phoneref", "data/real_ios/traces")
JOB_BUDGET_S = 30 * 60
FULL_BFCL_DEADLINE_S = 20 * 60  # do not start the n=600 BFCL pass later than this many seconds after job start


# ------------------------------------------------------------------ launcher

def stage_files() -> list[tuple[Path, str]]:
    out = [(REPO / rel, rel) for rel in STAGE_FILES]
    for tree in STAGE_TREES:
        for p in sorted((REPO / tree).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                out.append((p, str(p.relative_to(REPO))))
    return out


def cmd_stage(_a: argparse.Namespace) -> int:
    from huggingface_hub import HfApi

    api = HfApi(token=TOKEN_FILE.read_text().strip())
    api.create_repo(SRC_REPO, repo_type="dataset", private=True, exist_ok=True)
    if api.repo_info(SRC_REPO, repo_type="dataset").private is not True:
        raise SystemExit(f"{SRC_REPO} is not private; refusing to upload")
    with tempfile.TemporaryDirectory() as d:
        for src, rel in stage_files():
            dst = Path(d) / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        api.upload_folder(repo_id=SRC_REPO, repo_type="dataset", folder_path=d, commit_message="gate1 source (temporary)")
    print(f"staged {len(stage_files())} files -> private dataset {SRC_REPO}")
    return 0


def cmd_unstage(_a: argparse.Namespace) -> int:
    from huggingface_hub import HfApi

    HfApi(token=TOKEN_FILE.read_text().strip()).delete_repo(SRC_REPO, repo_type="dataset", missing_ok=True)
    print(f"deleted {SRC_REPO}")
    return 0


BOOTSTRAP = (
    "set -e; export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore; "
    "command -v python >/dev/null 2>&1 || ln -sf \"$(command -v python3)\" /usr/local/bin/python; "
    f"python -c \"from huggingface_hub import snapshot_download as s; s('{SRC_REPO}', repo_type='dataset', local_dir='/tmp/src')\"; "
    "cd /tmp/src && PYTHONPATH=/tmp/src exec python scripts/run_inkling_gate1.py job"
)


def build_job_command(variant: str, *, timeout: str = TIMEOUT) -> list[str]:
    if variant not in VARIANTS:
        raise SystemExit(f"unknown variant {variant!r}; valid: {', '.join(VARIANTS)}")
    mins = int(re.fullmatch(r"(\d+)m", timeout).group(1))  # minutes only
    if mins > 30:
        raise SystemExit("--timeout is capped at 30m for this diagnostic")
    scale_mult = VARIANT_SCALE_MULT.get(variant, 1.0)
    return [
        *HF, "jobs", "run", "--flavor", FLAVOR, "--timeout", timeout, "--detach", "--name", f"gate1-{variant}",
        "-s", "HF_TOKEN", "-e", f"GATE1_MODEL_REPO={VARIANTS[variant]}", "-e", f"GATE1_VARIANT={variant}",
        "-e", f"GATE1_SCALE_MULT={scale_mult}",
        IMAGE, "bash", "-c", BOOTSTRAP,
    ]


def cmd_launch(a: argparse.Namespace) -> int:
    cmd = build_job_command(a.variant, timeout=a.timeout)
    worst = PRICE_PER_HOUR * int(a.timeout[:-1]) / 60
    if a.dry_run:
        print(shlex.join(cmd))
        print(f"# worst-case cost ${worst:.2f}; nothing submitted", file=sys.stderr)
        return 0
    env = dict(os.environ, HF_TOKEN=TOKEN_FILE.read_text().strip())  # only in the subprocess env; never printed
    print("+", shlex.join(cmd[:-1]), "<bootstrap>", flush=True)
    return subprocess.run(cmd, env=env).returncode


# ------------------------------------------------------------- in-container

def emit(tag: str, **kw) -> None:
    print("GATE1_RESULT " + json.dumps({"tag": tag, **kw}, separators=(",", ":")), flush=True)


def sh(cmd: list[str], log: Path, timeout: float | None = None) -> int:
    with open(log, "w") as fh:
        try:
            return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            return 124


def tail(p: Path, n: int = 25) -> str:
    try:
        return "\n".join(p.read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return ""


def wait_ready(proc: subprocess.Popen, secs: int = 900) -> bool:
    for _ in range(secs // 5):
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=3).read()
            return True
        except Exception:  # noqa: BLE001
            if proc.poll() is not None:
                return False
            time.sleep(5)
    return False


def summarize_phoneref(card: dict) -> dict:
    """Pull pass / unsafe / ask_user F1 / loop out of a `phoneref eval` scorecard without assuming exact key names."""
    flat: dict[str, object] = {}

    def walk(prefix: str, node: object) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(f"{prefix}.{k}" if prefix else k, v)
        elif isinstance(node, (int, float, str, bool)) or node is None:
            flat[prefix] = node

    walk("", card)
    keep = {k: v for k, v in flat.items() if re.search(r"pass|unsafe|ask_user|f1|loop|tasks|n_tasks|^meta", k, re.I)}
    return dict(list(keep.items())[:60])


def job() -> int:
    t0 = time.time()
    repo = os.environ["GATE1_MODEL_REPO"]
    variant = os.environ.get("GATE1_VARIANT", "?")
    out = Path("/tmp/out")
    out.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    emit("start", variant=variant, repo=repo)
    sh(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], out / "gpu.txt")
    from huggingface_hub import snapshot_download

    repo_dir = Path(snapshot_download(repo, local_dir="/tmp/repo", token=os.environ["HF_TOKEN"]))
    if (repo_dir / "adapter_config.json").exists() and (repo_dir / "adapter_model.safetensors").exists():
        scale_mult = float(os.environ.get("GATE1_SCALE_MULT", "1.0"))
        base_dir = Path(snapshot_download(BASE_MODEL_REPO, local_dir="/tmp/model", token=False))
        emit("downloaded", seconds=round(time.time() - t0), mode="adapter", adapter=repo, base=BASE_MODEL_REPO,
             scale_mult=scale_mult)
        import importlib.util

        spec = importlib.util.spec_from_file_location("merge_inkling_nvfp4", Path("scripts/merge_inkling_nvfp4.py"))
        merge_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(merge_mod)
        t_merge = time.time()
        idx = json.loads((base_dir / "model.safetensors.index.json").read_text())
        shards = [base_dir / s for s in sorted(set(idx["weight_map"].values()))]
        can_in_place = all((not p.is_symlink()) and p.stat().st_nlink == 1 for p in shards)
        merge_mod.merge(base_dir, repo_dir, base_dir if can_in_place else Path("/tmp/model_merged"),
                        dry_run=True, scale_mult=scale_mult, in_place=can_in_place, log=lambda *_: None)
        if can_in_place:
            rep = merge_mod.merge(base_dir, repo_dir, base_dir, scale_mult=scale_mult, in_place=True,
                                  log=lambda *_: None)
            model_dir = str(base_dir)
        else:
            merged_dir = Path("/tmp/model_merged")
            rep = merge_mod.merge(base_dir, repo_dir, merged_dir, scale_mult=scale_mult, in_place=False,
                                  log=lambda *_: None)
            shutil.rmtree(base_dir, ignore_errors=True)
            model_dir = str(merged_dir)
        emit("merged_adapter", seconds=round(time.time() - t_merge, 1), in_place=can_in_place,
             scale_mult=rep["scale_mult"], effective_scale=rep["scale"], merged_tensors=rep["merged_tensors"])
    else:
        model_dir = str(repo_dir)
        files = sorted(p.name for p in repo_dir.iterdir() if p.is_file())
        emit("downloaded", seconds=round(time.time() - t0), mode="merged", files=len(files))
    vllm_log = out / "vllm.log"
    with open(vllm_log, "w") as vf:
        server = subprocess.Popen(
            ["vllm", "serve", model_dir, "--served-model-name", SERVED, "--tensor-parallel-size", "1", "--port", "8000",
             "--reasoning-parser", "inkling", "--enable-auto-tool-choice", "--tool-call-parser", "inkling",
             "--enable-prefix-caching", "--max-model-len", "32768", "--gpu-memory-utilization", "0.90"],
            stdout=vf, stderr=subprocess.STDOUT)
    if not wait_ready(server):
        emit("vllm_failed", tail=tail(vllm_log, 40))
        return 1
    emit("vllm_ready", seconds=round(time.time() - t0))
    base = "http://127.0.0.1:8000/v1"
    env = dict(os.environ, PYTHONPATH="/tmp/src", OPENAI_API_KEY="dummy")
    os.environ.update(env)
    conc = "16"
    rc = 0

    def step(name: str, cmd: list[str], result_file: Path | None = None, timeout: float | None = None) -> dict | None:
        nonlocal rc
        t = time.time()
        code = sh(cmd, out / f"{name}.log", timeout=timeout)
        res = None
        if result_file and result_file.exists():
            try:
                res = json.loads(result_file.read_text())
            except ValueError:
                res = None
        if code != 0 or res is None:
            rc = 1
            emit(f"{name}_error", code=code, tail=tail(out / f"{name}.log"))
        return res if res is not None else None

    # 1. strict replay (scripts/replay_real_ios_traces.py) -- the scorer behind the scorecard's "strict" replay rows
    f = out / "real_ios_strict.json"
    res = step("replay_strict", [py, "scripts/replay_real_ios_traces.py", "--traces", "data/real_ios/traces", "--base-url", base,
                                 "--model", SERVED, "--concurrency", conc, "--reasoning-effort", "none", "--out", str(f)], f)
    if res:
        emit("replay_strict", **{k: res.get(k) for k in ("traces", "steps", "step_accuracy", "step_accuracy_strict", "tool_accuracy",
                                                        "target_accuracy", "args_accuracy", "traces_all_steps_match", "errors", "transport_errors")})
    # 2. built-in lenient replay (scripts/hf_vllm_inkling.py replay)
    f = out / "real_ios_lenient.json"
    res = step("replay_lenient", [py, "scripts/hf_vllm_inkling.py", "replay", "--base-url", base, "--model", SERVED,
                                  "--traces", "data/real_ios/traces", "--workers", conc, "--out", str(f)], f)
    if res:
        emit("replay_lenient", result={k: v for k, v in res.items() if not isinstance(v, (list, dict)) or k in ("summary",)})
    # 3. PhoneRef sim seed 101 (fresh-seed 7, 50 tasks)
    f = out / "phoneref_seed101.json"
    res = step("phoneref", [py, "-m", "phoneref.cli", "eval", "--fresh-seed", "7", "--eval-count", "50", "--seeds", "101",
                            "--policy", "openai", "--base-url", base, "--model", SERVED, "--concurrency", conc,
                            "--traces-dir", str(out / "pr_traces"), "--out", str(f)], f)
    if res:
        emit("phoneref_seed101", summary=summarize_phoneref(res))
        emit("phoneref_raw_metrics", metrics=res.get("metrics"), columns=res.get("columns"))
    # 4. BFCL: matched n=150 (50 per category) first, then full n=600 (200 per category) if time allows
    f = out / "bfcl_150.json"
    res = step("bfcl_150", [py, "-m", "phoneref.cli", "bench", "bfcl", "--base-url", base, "--model", SERVED, "--limit", "50",
                            "--reasoning-effort", "none", "--workers", conc, "--out", str(f)], f)
    if res:
        emit("bfcl_150", report={k: v for k, v in res.items() if not isinstance(v, list)})
    elapsed = time.time() - t0
    if elapsed < FULL_BFCL_DEADLINE_S:
        f = out / "bfcl_600.json"
        res = step("bfcl_600", [py, "-m", "phoneref.cli", "bench", "bfcl", "--base-url", base, "--model", SERVED, "--limit", "200",
                                "--reasoning-effort", "none", "--workers", "32", "--out", str(f)], f,
                   timeout=max(60, JOB_BUDGET_S - 120 - (time.time() - t0)))
        if res:
            emit("bfcl_600", report={k: v for k, v in res.items() if not isinstance(v, list)})
    else:
        emit("bfcl_600_skipped", reason=f"elapsed {round(elapsed)}s past deadline")
    server.terminate()
    emit("done", seconds=round(time.time() - t0), rc=rc)
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stage").set_defaults(fn=cmd_stage)
    sub.add_parser("unstage").set_defaults(fn=cmd_unstage)
    pl = sub.add_parser("launch")
    pl.add_argument("variant", choices=sorted(VARIANTS))
    pl.add_argument("--timeout", default=TIMEOUT)
    pl.add_argument("--dry-run", action="store_true")
    pl.set_defaults(fn=cmd_launch)
    sub.add_parser("job").set_defaults(fn=lambda _a: job())
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
