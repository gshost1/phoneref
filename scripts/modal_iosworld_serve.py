#!/usr/bin/env python3
"""Serve the iOSWorld sweep models on Modal via native `@modal.web_server` HTTPS + ephemeral bearer token.

Zero third-party tunnels (`cloudflared`, `ngrok`, etc.) and zero `HF_TOKEN` in `gshost1/phoneref-iosworld-eval`:
  - Each sweep deploys ONLY ONE model container (`min_containers=0`, `max_containers=1`, `scaledown_window=300` s,
    `@modal.concurrent(max_inputs=32)`) on Modal's built-in HTTPS endpoint (`https://*.modal.run`).
  - A fresh 48-hex ephemeral `SERVE_TOKEN` is written to a 0600 temp JSON file, uploaded into Modal Secret
    `phoneref-iosworld-serve` via `--from-json`, and enforced inside the container via `VLLM_API_KEY` or
    `LLAMA_ARG_API_KEY` (never passed on CLI argv).
  - The 4 models already available without `cioran123` (`inkling-base`, `inkling-v2-nvfp4`, `qwen35-4b-base`,
    `inkling-v2-iq4-xs-gguf`) never attach an HF token at all.

Usage:
    python3 scripts/modal_iosworld_serve.py presets                    # list models, GPUs, live rates, readiness
    python3 scripts/modal_iosworld_serve.py rebuild-inkling --dry-run  # print Modal merge (+ optional GGUF) command
    python3 scripts/modal_iosworld_serve.py rebuild-inkling [--with-gguf] # SPENDS CREDITS: rebuild v2 NVFP4 (+ IQ4_XS)
    python3 scripts/modal_iosworld_serve.py deploy MODEL --dry-run     # print exact deploy plan, spend $0
    python3 scripts/modal_iosworld_serve.py deploy MODEL               # SPENDS CREDITS on requests: deploy 1 model
    python3 scripts/modal_iosworld_serve.py check MODEL [--repeat 3]   # mandatory 200 / 401 / real tool_calls gate
    python3 scripts/modal_iosworld_serve.py secrets MODEL              # set IOSWORLD_BASE_URL + ephemeral API key
    python3 scripts/modal_iosworld_serve.py dispatch MODEL [--dry-run] # dispatch 5-shard sweep on public eval repo
    python3 scripts/modal_iosworld_serve.py stop [MODEL | --all]       # stop Modal app and confirm 0 active tasks
    python3 scripts/modal_iosworld_serve.py clear-secrets              # delete GitHub & Modal ephemeral serve secrets

State lives in --state-dir (default ~/.cache/phoneref-iosworld-modal, files 0600). Tokens are never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

APP_NAME = "phoneref-iosworld-serve"
APP_FILE = REPO / "scripts" / "modal_iosworld_app.py"
BUILD_APP_FILE = REPO / "scripts" / "modal_iosworld_build.py"
MODAL_SECRET_NAME = "phoneref-iosworld-serve"
EVAL_REPO = "gshost1/phoneref-iosworld-eval"
WORKFLOW = "iosworld-eval.yml"
FIXTURE = REPO / "eval" / "fixtures" / "iosworld" / "clock-001-state.json"

# Live Modal workspace rates (`modal billing rates`, 2026-12-07) including ~CPU/RAM container overhead.
GPU_RATE_PER_HOUR = {"RTX-PRO-6000": 3.39, "L4": 0.74, "A10G": 0.99}
CONTAINER_OVERHEAD_PER_HOUR = {"RTX-PRO-6000": 0.35, "L4": 0.20, "A10G": 0.25}

FORBIDDEN_NAME_PARTS = ("qwen3.5", "qwen-vl", "qwen2-vl", "qwen2.5-vl", "qwen3-vl")
QWEN_NO_THINK = '{"chat_template_kwargs":{"enable_thinking":false}}'

VLLM_INKLING = (
    "--tensor-parallel-size 1 --reasoning-parser inkling --enable-auto-tool-choice "
    "--tool-call-parser inkling --enable-prefix-caching --max-model-len 32768 --gpu-memory-utilization 0.90"
)
VLLM_QWEN = (
    "--dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.90 --max-num-seqs 32 "
    "--enable-auto-tool-choice --tool-call-parser qwen3_coder --enable-prefix-caching"
)


@dataclass(frozen=True)
class ModalPreset:
    label: str
    model_source: str  # public HF repo ID or /runs/... path on phoneref-runs Modal Volume
    server: str  # "vllm" | "llama"
    image: str
    gpu: str
    cpu: int
    memory_mib: int
    served_name: str
    args: str
    reasoning_effort: str = ""
    extra_body: str = ""
    ready_without_cioran: bool = True
    requires_hf_token: bool = False
    notes: str = ""


MODAL_PRESETS: dict[str, ModalPreset] = {
    p.label: p
    for p in (
        ModalPreset(
            label="inkling-base",
            model_source="thinkingmachines/Inkling-2-Mini",
            server="vllm",
            image="vllm/vllm-openai:inkling-2-mini",
            gpu="RTX-PRO-6000",
            cpu=8,
            memory_mib=65536,
            served_name="phoneref-inkling",
            args=VLLM_INKLING,
            reasoning_effort="none",
            ready_without_cioran=True,
            notes="public; cached on phoneref-hf-cache; DSpark off",
        ),
        ModalPreset(
            label="inkling-v2-nvfp4",
            model_source="/runs/models/inkling-v2-nvfp4",
            server="vllm",
            image="vllm/vllm-openai:inkling-2-mini",
            gpu="RTX-PRO-6000",
            cpu=8,
            memory_mib=65536,
            served_name="phoneref-inkling",
            args=VLLM_INKLING,
            reasoning_effort="none",
            ready_without_cioran=True,
            notes="rebuilt on Modal from checkpoint-173 via rebuild-inkling",
        ),
        ModalPreset(
            label="qwen35-4b-base",
            model_source="Qwen/Qwen3.5-4B",
            server="vllm",
            image="vllm/vllm-openai:v0.34.0",
            gpu="L4",
            cpu=4,
            memory_mib=32768,
            served_name="phoneref-4b",
            args=VLLM_QWEN + ' --limit-mm-per-prompt \'{"image":0,"video":0}\'',
            extra_body=QWEN_NO_THINK,
            ready_without_cioran=True,
            notes="public HF weights",
        ),
        ModalPreset(
            label="inkling-v2-iq4-xs-gguf",
            model_source="/runs/models/inkling-v2-gguf/phoneref-inkling-2-mini-v2-iq4_xs.gguf",
            server="llama",
            image="ghcr.io/ggml-org/llama.cpp:full-cuda12",
            gpu="A10G",
            cpu=4,
            memory_mib=32768,
            served_name="phoneref-inkling",
            args="-ngl 99 -np 5 --kv-unified -c 65536 -ctk q8_0 -ctv q8_0 -fa on --jinja",
            reasoning_effort="none",
            ready_without_cioran=True,
            notes="rebuilt via rebuild-inkling --with-gguf; mandatory tool_calls gate",
        ),
        ModalPreset(
            label="qwen35-4b-sft-bf16",
            model_source="/runs/models/qwen35-4b-sft-bf16",
            server="vllm",
            image="vllm/vllm-openai:v0.34.0",
            gpu="L4",
            cpu=4,
            memory_mib=32768,
            served_name="phoneref-4b",
            args=VLLM_QWEN,
            extra_body=QWEN_NO_THINK,
            ready_without_cioran=False,
            notes="needs upload to phoneref-runs (from Mac/HF once unlocked); text-only",
        ),
        ModalPreset(
            label="qwen35-4b-sft-iq4-xs-gguf",
            model_source="/runs/models/qwen35-4b-sft-gguf/phoneref-qwen35-4b-sft-IQ4_XS.gguf",
            server="llama",
            image="ghcr.io/ggml-org/llama.cpp:full-cuda12",
            gpu="L4",
            cpu=4,
            memory_mib=32768,
            served_name="phoneref-4b",
            args="-ngl 99 -np 5 --kv-unified -c 131072 -ctk q8_0 -ctv q8_0 -fa on --jinja --reasoning off --cache-reuse 256",
            extra_body=QWEN_NO_THINK,
            ready_without_cioran=False,
            notes="needs upload to phoneref-runs (from Mac/HF once unlocked)",
        ),
    )
}


def check_served_name(name: str) -> None:
    low = name.lower()
    bad = [part for part in FORBIDDEN_NAME_PARTS if part in low]
    if bad:
        raise SystemExit(f"served name {name!r} contains {bad}: iOSWorld would switch to its Qwen mobile_use mode")


def hourly_rate_usd(gpu: str) -> float:
    return GPU_RATE_PER_HOUR[gpu] + CONTAINER_OVERHEAD_PER_HOUR[gpu]


def preset(label: str) -> ModalPreset:
    if label not in MODAL_PRESETS:
        raise SystemExit(f"unknown model {label!r}; one of: {', '.join(MODAL_PRESETS)}")
    return MODAL_PRESETS[label]


def build_serve_argv(p: ModalPreset, model_source: str | None = None, llama_bin: str | None = None) -> list[str]:
    """Return the exact container argv list (never shell=True, never passing any API key on argv)."""
    check_served_name(p.served_name)
    src = (model_source or p.model_source).strip()
    if not src:
        raise SystemExit(f"empty model_source for {p.label}")
    extra = shlex.split(p.args)
    for tok in extra:
        if tok.startswith("--api-key"):
            raise SystemExit("refusing --api-key on argv; pass bearer token via VLLM_API_KEY / LLAMA_ARG_API_KEY env")
    if p.server == "vllm":
        return ["vllm", "serve", src, "--served-model-name", p.served_name, "--host", "0.0.0.0", "--port", "8000", *extra]
    if p.server == "llama":
        exe = llama_bin or shutil.which("llama-server") or "/app/llama-server"
        return [exe, "-m", src, "--alias", p.served_name, "--host", "0.0.0.0", "--port", "8000", *extra]
    raise SystemExit(f"unsupported server type {p.server!r}")


def validate_modal_url(url: str) -> str:
    """Only accept Modal's own HTTPS `.modal.run` endpoint (never third-party tunnels or HF Jobs)."""
    clean = url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(clean)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not host:
        raise SystemExit(f"expected https://*.modal.run URL, got {url!r}")
    if parsed.query or parsed.fragment or parsed.username or parsed.password or parsed.port is not None:
        raise SystemExit(f"unexpected query/fragment/auth/port in Modal URL {url!r}")
    if not host.endswith(".modal.run") or host == "modal.run":
        raise SystemExit(f"refusing non-Modal URL {url!r}; only https://*.modal.run is allowed")
    if parsed.path not in ("", "/v1"):
        raise SystemExit(f"unexpected path in Modal URL {url!r}")
    return clean if clean.endswith("/v1") else clean + "/v1"


def parse_modal_deploy_url(output: str) -> str:
    matches = re.findall(r"https://[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*\.modal\.run", output)
    if not matches:
        raise SystemExit("could not find https://*.modal.run endpoint URL in `modal deploy` output")
    return validate_modal_url(matches[-1])


def build_imatrix_calibration_text(count: int = 113, seed: int = 42) -> str:
    """Render synthetic oracle-solved PhoneRef trajectories into plain calibration text for llama-imatrix."""
    from phoneref.generator import generate_dataset, solve_task_optimally

    ds = generate_dataset(train_count=count, eval_count=0, seed=seed)
    lines: list[str] = []
    for task in ds["train"]:
        sample = solve_task_optimally(task)
        lines.append(f"Task: {sample.instruction}")
        for msg in sample.messages:
            role = msg.get("role", "")
            content = msg.get("content")
            if content:
                lines.append(f"[{role}] {content}")
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                lines.append(f"[tool_call] {fn.get('name', '')} {fn.get('arguments', '')}")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ local state & secrets

def state_dir(args: argparse.Namespace) -> Path:
    d = Path(args.state_dir).expanduser()
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    return d


def write_private(path: Path, text: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.chmod(path, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)


def load_state(args: argparse.Namespace, label: str) -> dict[str, Any]:
    f = state_dir(args) / f"{label}.json"
    return json.loads(f.read_text()) if f.exists() else {}


def save_state(args: argparse.Namespace, label: str, st: dict[str, Any]) -> None:
    write_private(state_dir(args) / f"{label}.json", json.dumps(st, indent=2))


def active_deployed_models(args: argparse.Namespace) -> list[str]:
    out = []
    d = Path(args.state_dir).expanduser()
    if not d.exists():
        return out
    for f in sorted(d.glob("*.json")):
        try:
            st = json.loads(f.read_text())
        except Exception:  # noqa: BLE001
            continue
        if st.get("deployed") and not st.get("stopped"):
            out.append(f.stem)
    return out


def modal_bin() -> str:
    exe = shutil.which("modal")
    if not exe:
        raise SystemExit("`modal` CLI not found on PATH")
    return exe


def push_modal_serve_secret(token: str) -> None:
    """Upload ephemeral SERVE_TOKEN to Modal via a 0600 temp JSON file (never on CLI argv)."""
    fd, tmp = tempfile.mkstemp(prefix="modal-serve-secret-", suffix=".json")
    try:
        os.chmod(tmp, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"SERVE_TOKEN": token}, f)
        res = subprocess.run(
            [modal_bin(), "secret", "create", MODAL_SECRET_NAME, "--from-json", tmp, "--force"],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            err = (res.stderr or res.stdout).replace(token, "***")
            raise SystemExit(f"modal secret create failed:\n{err}")
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


# ------------------------------------------------------------------ HTTP check & dispatch

def http(url: str, token: str, body: dict[str, Any] | None = None, timeout: float = 180) -> tuple[int, Any]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        with e:
            return e.code, e.read().decode(errors="replace")[:2000]


def check_request(p: ModalPreset) -> dict[str, Any]:
    """Exact OpenAI body sent by phoneref.iosworld_adapter on clock-001 step 1."""
    from phoneref.chat import merge_extra_body, parse_extra_body
    from phoneref.schema import TOOL_SCHEMAS

    msgs = json.loads(FIXTURE.read_text())["messages"][:2]
    body: dict[str, Any] = {
        "model": p.served_name,
        "messages": msgs,
        "tools": TOOL_SCHEMAS,
        "tool_choice": "auto",
        "temperature": 0.0,
    }
    if p.reasoning_effort:
        body["chat_template_kwargs"] = {"reasoning_effort": p.reasoning_effort}
    return merge_extra_body(body, parse_extra_body(p.extra_body))


def evaluate_check(payload: Any) -> tuple[bool, str]:
    """Pass only on a structured OpenAI tool call with schema-valid args and no leaked template tokens."""
    from phoneref.schema import validate_tool_call

    try:
        msg = payload["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        if not calls:
            return False, f"no tool_calls; content={str(msg.get('content'))[:300]!r}"
        fn = calls[0]["function"]
        args = fn["arguments"]
        args = json.loads(args) if isinstance(args, str) else args
        validate_tool_call(fn["name"], args)
        content = str(msg.get("content") or "")
        if "{{" in content or "<|" in content:
            return False, f"tool_call ok but content leaks template text: {content[:200]!r}"
        return True, f"{fn['name']} {json.dumps(args)}"
    except Exception as e:  # noqa: BLE001
        return False, f"bad response: {e}: {str(payload)[:300]}"


def gh_secret(name: str, value: str) -> None:
    subprocess.run(
        ["gh", "secret", "set", name, "-R", EVAL_REPO],
        input=value,
        text=True,
        check=True,
        capture_output=True,
    )


def dispatch_inputs(p: ModalPreset, label_suffix: str = "") -> dict[str, str]:
    check_served_name(p.served_name)
    return {
        "model_label": p.label + label_suffix,
        "base_url": "secret",
        "model_name": p.served_name,
        "shards": "5",
        "task_limit": "0",
        "max_steps": "35",
        "keep_screenshots": "true",
        "evaluate": "false",
        "reasoning_effort": p.reasoning_effort,
        "extra_body": p.extra_body,
    }


# ------------------------------------------------------------------ commands

def cmd_presets(args: argparse.Namespace) -> int:
    for p in MODAL_PRESETS.values():
        rate = hourly_rate_usd(p.gpu)
        est = rate * 1.5
        ready = "READY" if p.ready_without_cioran else "NEEDS_WEIGHTS"
        print(
            f"{p.label:26} {p.gpu:12} ~${rate:4.2f}/h (~${est:4.2f}/1.5h)  "
            f"{ready:13}  name={p.served_name:16}  {p.notes}"
        )
    return 0


def cmd_rebuild_inkling(args: argparse.Namespace) -> int:
    cmds = [[modal_bin(), "run", f"{BUILD_APP_FILE}::merge_inkling_v2"]]
    if args.with_gguf:
        cmds.append([modal_bin(), "run", f"{BUILD_APP_FILE}::build_inkling_gguf"])
    for cmd in cmds:
        print(" ".join(cmd))
        if not args.dry_run:
            subprocess.run(cmd, check=True)
    if args.dry_run:
        est = "$0.62 (CPU merge + ~10m RTX-PRO-6000 GGUF)" if args.with_gguf else "$0.02 (CPU merge only)"
        print(f"# dry-run only; nothing submitted (est. {est})", file=sys.stderr)
    return 0


def cmd_deploy(args: argparse.Namespace) -> int:
    p = preset(args.model)
    argv = build_serve_argv(p, model_source=args.model_source or None)
    rate = hourly_rate_usd(p.gpu)
    deploy_cmd = [modal_bin(), "deploy", str(APP_FILE)]
    env_overrides = {"PHONEREF_MODAL_MODEL": p.label}
    if args.model_source:
        env_overrides["PHONEREF_MODAL_MODEL_SOURCE"] = args.model_source
    if args.dry_run:
        print(f"app={APP_NAME} model={p.label} gpu={p.gpu} (~${rate:.2f}/h; scaledown=300s, max_containers=1, concurrent=32)")
        print(f"image={p.image} (native @modal.web_server HTTPS, zero tunnels, no HF_TOKEN attached={not p.requires_hf_token})")
        print("container_argv:", " ".join(argv))
        print("deploy_cmd:", " ".join(f"{k}={v}" for k, v in env_overrides.items()), " ".join(deploy_cmd))
        return 0
    active = [m for m in active_deployed_models(args) if m != p.label]
    if active and not args.force:
        raise SystemExit(f"other model(s) still marked active: {active}; run `stop --all` first")
    token = secrets.token_hex(24)
    push_modal_serve_secret(token)
    env = dict(os.environ, **env_overrides)
    res = subprocess.run(deploy_cmd, env=env, capture_output=True, text=True)
    combined = (res.stdout or "") + "\n" + (res.stderr or "")
    if res.returncode != 0:
        sys.stderr.write(combined.replace(token, "***"))
        raise SystemExit("modal deploy failed")
    base_url = parse_modal_deploy_url(combined)
    now = time.time()
    for prev in active:
        prev_st = load_state(args, prev)
        if prev_st:
            prev_st["stopped"] = now
            save_state(args, prev, prev_st)
    save_state(
        args,
        p.label,
        {
            "app_name": APP_NAME,
            "model": p.label,
            "gpu": p.gpu,
            "base_url": base_url,
            "token": token,
            "deployed": now,
            "stopped": None,
        },
    )
    print(f"deployed {p.label} on Modal ({p.gpu}, ~${rate:.2f}/h, max_containers=1, scaledown=300s)")
    print(f"base_url: {base_url}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    p = preset(args.model)
    st = load_state(args, p.label)
    if not st.get("base_url") or not st.get("token"):
        raise SystemExit(f"no deployed state for {p.label}; run deploy first")
    base = validate_modal_url(st["base_url"])
    token = st["token"]
    deadline = time.time() + args.wait
    code, models = 0, None
    while True:
        try:
            code, models = http(f"{base}/models", token, timeout=60)
        except Exception as e:  # noqa: BLE001
            code, models = 0, str(e)
        ids = [m.get("id") for m in (models or {}).get("data", [])] if code == 200 and isinstance(models, dict) else []
        if code == 200 and p.served_name in ids:
            print(f"/v1/models -> {code} {ids}")
            break
        if time.time() >= deadline:
            print(f"/v1/models -> {code} {str(models)[:400]}")
            return 1
        print(f"waiting for cold start ({code}); retrying in 15s...", flush=True)
        time.sleep(15)
    # Probe wrong-token auth on POST /v1/chat/completions (llama-server leaves GET /v1/models unauthenticated).
    bad_body = {"model": p.served_name, "messages": [{"role": "user", "content": "ping"}], "max_tokens": 1}
    code_noauth, _ = http(f"{base}/chat/completions", "wrong-token", bad_body, timeout=30)
    print(f"/v1/chat/completions with a wrong token -> {code_noauth} (must be 401)")
    if code_noauth != 401:
        return 1
    ok_all = True
    for i in range(args.repeat):
        t0 = time.time()
        code, payload = http(f"{base}/chat/completions", token, check_request(p), timeout=180)
        ok, detail = evaluate_check(payload) if code == 200 else (False, str(payload)[:500])
        print(f"chat #{i + 1} -> {code} in {time.time() - t0:.1f}s: {'PASS' if ok else 'FAIL'} {detail}")
        ok_all &= ok
    return 0 if ok_all else 1


def cmd_secrets(args: argparse.Namespace) -> int:
    p = preset(args.model)
    st = load_state(args, p.label)
    base = validate_modal_url(st.get("base_url", ""))
    token = st.get("token", "")
    if len(token) < 32:
        raise SystemExit(f"missing ephemeral token for {p.label}; run deploy first")
    gh_secret("IOSWORLD_BASE_URL", base)
    gh_secret("IOSWORLD_API_KEY", token)
    print(f"set IOSWORLD_BASE_URL ({base}) and ephemeral IOSWORLD_API_KEY on {EVAL_REPO} for {p.label}")
    return 0


def cmd_dispatch(args: argparse.Namespace) -> int:
    p = preset(args.model)
    cmd = ["gh", "workflow", "run", WORKFLOW, "-R", EVAL_REPO, "--ref", "main"]
    for k, v in dispatch_inputs(p, args.label_suffix).items():
        cmd += ["-f", f"{k}={v}"]
    print(" ".join(cmd))
    if args.dry_run:
        return 0
    subprocess.run(cmd, check=True)
    return 0


def verify_modal_app_stopped(app_name: str = APP_NAME) -> list[dict[str, Any]]:
    """Query `modal app list --json` and fail if `app_name` is still deployed or has active tasks."""
    res = subprocess.run([modal_bin(), "app", "list", "--json"], capture_output=True, text=True)
    if res.returncode != 0:
        raise SystemExit(f"modal app list --json failed:\n{res.stderr or res.stdout}")
    apps = json.loads(res.stdout or "[]")
    still_live = [
        a
        for a in apps
        if a.get("description") == app_name
        and (str(a.get("state", "")).lower() != "stopped" or int(a.get("tasks") or 0) > 0)
    ]
    if still_live:
        raise SystemExit(f"{app_name} still active on Modal: {still_live}")
    return apps


def cmd_stop(args: argparse.Namespace) -> int:
    stop_res = subprocess.run([modal_bin(), "app", "stop", "--yes", APP_NAME], capture_output=True, text=True)
    combined = ((stop_res.stdout or "") + "\n" + (stop_res.stderr or "")).strip()
    if stop_res.returncode != 0:
        low = combined.lower()
        if "not found" not in low and "no app" not in low and "already stopped" not in low:
            raise SystemExit(f"modal app stop {APP_NAME} failed:\n{combined}")
    apps = verify_modal_app_stopped(APP_NAME)
    now = time.time()
    labels = active_deployed_models(args) if args.all or not args.model else [preset(args.model).label]
    for label in labels:
        st = load_state(args, label)
        if not st:
            continue
        st["stopped"] = now
        save_state(args, label, st)
        if st.get("deployed") and st.get("gpu") in GPU_RATE_PER_HOUR:
            hours = (now - st["deployed"]) / 3600.0
            print(f"stopped {label} after {hours:.2f} h wall (max ~${hours * hourly_rate_usd(st['gpu']):.2f} if 100% active)")
    print(f"verified {APP_NAME} stopped (0 active tasks; {len(apps)} total app(s) listed)")
    return 0


def cmd_clear(args: argparse.Namespace) -> int:
    for name in ("IOSWORLD_BASE_URL", "IOSWORLD_API_KEY"):
        subprocess.run(["gh", "secret", "delete", name, "-R", EVAL_REPO], check=False)
    subprocess.run([modal_bin(), "secret", "delete", MODAL_SECRET_NAME, "--yes"], check=False)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state-dir", default="~/.cache/phoneref-iosworld-modal")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("presets")
    s.set_defaults(fn=cmd_presets)

    s = sub.add_parser("rebuild-inkling")
    s.add_argument("--with-gguf", action="store_true")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_rebuild_inkling)

    s = sub.add_parser("deploy")
    s.add_argument("model")
    s.add_argument("--model-source", default="", help="Override HF repo or /runs/... volume path")
    s.add_argument("--force", action="store_true")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_deploy)

    s = sub.add_parser("check")
    s.add_argument("model")
    s.add_argument("--repeat", type=int, default=1)
    s.add_argument("--wait", type=int, default=1200, help="Seconds to wait for cold-start /v1/models readiness")
    s.set_defaults(fn=cmd_check)

    s = sub.add_parser("secrets")
    s.add_argument("model")
    s.set_defaults(fn=cmd_secrets)

    s = sub.add_parser("dispatch")
    s.add_argument("model")
    s.add_argument("--label-suffix", default="")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_dispatch)

    s = sub.add_parser("stop")
    s.add_argument("model", nargs="?", default="")
    s.add_argument("--all", action="store_true")
    s.set_defaults(fn=cmd_stop)

    s = sub.add_parser("clear-secrets")
    s.set_defaults(fn=cmd_clear)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
