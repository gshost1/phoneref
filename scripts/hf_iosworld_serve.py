#!/usr/bin/env python3
"""Serve one of the 6 iOSWorld sweep models on an HF Job, reachable through a Cloudflare quick tunnel.

The public eval repo (gshost1/phoneref-iosworld-eval) must never hold an HF token. So the job serves the model on
127.0.0.1:8000 behind an ephemeral bearer token (VLLM_API_KEY / LLAMA_ARG_API_KEY, never on a command line, so vLLM's
startup arg dump cannot print it) and opens `cloudflared tunnel --url http://127.0.0.1:8000` with a scrubbed env. Only
the trycloudflare URL and that ephemeral token go into the repo secrets.

    python scripts/hf_iosworld_serve.py presets                  # list the 6 models and their worst-case cost
    python scripts/hf_iosworld_serve.py launch MODEL --dry-run   # print the exact `hf jobs run` argv, submit nothing
    python scripts/hf_iosworld_serve.py launch MODEL             # SPENDS MONEY: submits the job, saves token + job id
    python scripts/hf_iosworld_serve.py url MODEL                # wait for TUNNEL_URL= in the job logs, save it
    python scripts/hf_iosworld_serve.py check MODEL              # /v1/models + 1 real PhoneRef tool-call request
    python scripts/hf_iosworld_serve.py secrets MODEL            # set IOSWORLD_BASE_URL / IOSWORLD_API_KEY (stdin)
    python scripts/hf_iosworld_serve.py dispatch MODEL           # 5-shard full sweep on the public repo
    python scripts/hf_iosworld_serve.py cancel MODEL             # cancel the HF Job, then `hf jobs ps` must be empty
    python scripts/hf_iosworld_serve.py clear-secrets            # delete both repo secrets after the last sweep

State (job id, token, tunnel URL) lives in --state-dir (default ~/.cache/phoneref-iosworld, files 0600).
The token is never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

HF = ["uvx", "--from", "huggingface_hub", "hf"]
EVAL_REPO = "gshost1/phoneref-iosworld-eval"
WORKFLOW = "iosworld-eval.yml"
PRICE_PER_HOUR = {"rtx-pro-6000": 2.75, "l4x1": 0.80, "a10g-small": 1.00, "a10g-large": 1.50}
DEFAULT_TIMEOUT = "3h"
FIXTURE = REPO / "eval" / "fixtures" / "iosworld" / "clock-001-state.json"
FORBIDDEN_NAME_PARTS = ("qwen3.5", "qwen-vl", "qwen2-vl", "qwen2.5-vl", "qwen3-vl")
QWEN_NO_THINK = '{"chat_template_kwargs":{"enable_thinking":false}}'
CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/download/2026.10.7/cloudflared-linux-amd64"

VLLM_INKLING = ("--tensor-parallel-size 1 --reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling "
                "--enable-prefix-caching --max-model-len 32768 --gpu-memory-utilization 0.90")
# 32768, not 16384: the adapter resends the full history every step (~300-600 tokens/step), so a 35-step trajectory
# can pass 16k and would get HTTP 400s on exactly the long (usually failing) episodes.
VLLM_QWEN = ("--dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.90 --max-num-seqs 32 "
             "--enable-auto-tool-choice --tool-call-parser qwen3_coder --enable-prefix-caching")


@dataclass(frozen=True)
class Preset:
    label: str
    repo: str
    server: str  # vllm | llama
    image: str
    flavor: str
    served_name: str
    args: str
    gguf_file: str = ""
    reasoning_effort: str = ""
    extra_body: str = ""
    notes: str = ""
    env: dict[str, str] = field(default_factory=dict)


PRESETS: dict[str, Preset] = {p.label: p for p in (
    Preset("inkling-base", "thinkingmachines/Inkling-2-Mini", "vllm", "vllm/vllm-openai:inkling-2-mini", "rtx-pro-6000",
           "phoneref-inkling", VLLM_INKLING, reasoning_effort="none", notes="DSpark off (no sm_120 kernel)"),
    Preset("inkling-v2-nvfp4", "cioran123/phoneref-inkling-2-mini-v2-nvfp4", "vllm", "vllm/vllm-openai:inkling-2-mini",
           "rtx-pro-6000", "phoneref-inkling", VLLM_INKLING, reasoning_effort="none"),
    Preset("qwen35-4b-base", "Qwen/Qwen3.5-4B", "vllm", "vllm/vllm-openai:v0.34.0", "l4x1", "phoneref-4b",
           VLLM_QWEN + " --limit-mm-per-prompt '{\"image\":0,\"video\":0}'", extra_body=QWEN_NO_THINK),
    Preset("qwen35-4b-sft-bf16", "cioran123/phoneref-qwen35-4b-sft-bf16", "vllm", "vllm/vllm-openai:v0.34.0", "l4x1",
           "phoneref-4b", VLLM_QWEN, extra_body=QWEN_NO_THINK, notes="text-only checkpoint: no --limit-mm-per-prompt"),
    # 14.38 GB weights on a 24 GB A10G: unified KV pool so any one slot can grow to a long trajectory while 5 run.
    Preset("inkling-v2-iq4-xs-gguf", "cioran123/phoneref-inkling-2-mini-v2-gguf", "llama", "ghcr.io/ggml-org/llama.cpp:full-cuda12",
           "a10g-small", "phoneref-inkling", "-ngl 99 -np 5 --kv-unified -c 65536 -ctk q8_0 -ctv q8_0 -fa on --jinja",
           gguf_file="phoneref-inkling-2-mini-v2-iq4_xs.gguf", reasoning_effort="none",
           notes="gate: must emit structured tool_calls (raw decode wrapped JSON in {{{)"),
    Preset("qwen35-4b-sft-iq4-xs-gguf", "cioran123/phoneref-qwen35-4b-sft-gguf", "llama", "ghcr.io/ggml-org/llama.cpp:full-cuda12",
           "l4x1", "phoneref-4b",
           "-ngl 99 -np 5 --kv-unified -c 131072 -ctk q8_0 -ctv q8_0 -fa on --jinja --reasoning off --cache-reuse 256",
           gguf_file="phoneref-qwen35-4b-sft-IQ4_XS.gguf", extra_body=QWEN_NO_THINK),
)}


def check_served_name(name: str) -> None:
    low = name.lower()
    bad = [p for p in FORBIDDEN_NAME_PARTS if p in low]
    if bad:
        raise SystemExit(f"served name {name!r} contains {bad}: iOSWorld would switch to its Qwen mobile_use mode")


def timeout_seconds(text: str) -> int:
    m = re.fullmatch(r"(\d+)([smhd])", text.strip())
    if not m:
        raise SystemExit(f"--timeout must look like 3h / 150m, got {text!r}")
    return int(m.group(1)) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]


def max_cost_usd(flavor: str, timeout: str) -> float:
    return PRICE_PER_HOUR[flavor] * timeout_seconds(timeout) / 3600.0


def container_script(p: Preset) -> str:
    """Bash run inside the job. Serves on 127.0.0.1:8000, then opens the quick tunnel and prints TUNNEL_URL=."""
    check_served_name(p.served_name)
    if p.server == "vllm":
        # VLLM_API_KEY (secret env) is enforced on /v1/*; it is never on the command line.
        serve = f"vllm serve {p.repo} --served-model-name {p.served_name} --host 127.0.0.1 --port 8000 {p.args}"
        ready = "http://127.0.0.1:8000/v1/models"
        auth = 'export VLLM_API_KEY="$SERVE_TOKEN"'
        fetch = ""
    else:
        serve = (f"$(command -v llama-server || echo /app/llama-server) -m /models/{p.gguf_file} --alias {p.served_name} --host 127.0.0.1 --port 8000 "
                 f"{p.args}")
        ready = "http://127.0.0.1:8000/health"
        auth = 'export LLAMA_ARG_API_KEY="$SERVE_TOKEN"'
        fetch = (
            "mkdir -p /models\n"
            "python3 -m pip install -q --break-system-packages 'huggingface_hub[hf_xet]' >/dev/null 2>&1 "
            "|| python3 -m pip install -q 'huggingface_hub[hf_xet]' >/dev/null 2>&1 || true\n"
            f"python3 -c \"from huggingface_hub import hf_hub_download as d; print(d('{p.repo}', '{p.gguf_file}', "
            "local_dir='/models'))\" || { echo 'FATAL gguf download failed'; exit 1; }\n"
        )
    return f"""set -u
log() {{ echo "[$(date -u +%H:%M:%S)] $*"; }}
[ -n "${{SERVE_TOKEN:-}}" ] || {{ echo "FATAL SERVE_TOKEN missing"; exit 1; }}
log "fetching cloudflared"
python3 - <<'PY' || {{ echo "FATAL cloudflared download failed"; exit 1; }}
import os, urllib.request
urllib.request.urlretrieve("{CLOUDFLARED_URL}", "/tmp/cloudflared"); os.chmod("/tmp/cloudflared", 0o755)
PY
{fetch}{auth}
log "starting {p.server} server for {p.label}"
{serve} > /tmp/server.log 2>&1 &
SPID=$!
for i in $(seq 1 360); do
  kill -0 $SPID 2>/dev/null || {{ tail -60 /tmp/server.log; echo "FATAL server died"; exit 1; }}
  code=$(python3 -c "import urllib.request,os
r=urllib.request.Request('{ready}',headers={{'Authorization':'Bearer '+os.environ['SERVE_TOKEN']}})
try: print(urllib.request.urlopen(r,timeout=5).status)
except Exception as e: print(getattr(e,'code',0))" 2>/dev/null)
  [ "$code" = 200 ] && break
  sleep 5
done
[ "$code" = 200 ] || {{ tail -60 /tmp/server.log; echo "FATAL server not ready after 30 min"; exit 1; }}
log "server ready"; tail -5 /tmp/server.log
# scrubbed env: cloudflared never sees HF_TOKEN or SERVE_TOKEN
env -i PATH=/usr/bin:/bin HOME=/tmp /tmp/cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8000 > /tmp/cf.log 2>&1 &
CPID=$!
for i in $(seq 1 60); do
  url=$(grep -oE 'https://[a-z0-9-]+\\.trycloudflare\\.com' /tmp/cf.log | head -1)
  [ -n "$url" ] && grep -q "Registered tunnel connection" /tmp/cf.log && break
  sleep 2
done
[ -n "${{url:-}}" ] || {{ tail -40 /tmp/cf.log; echo "FATAL no tunnel"; exit 1; }}
echo "TUNNEL_URL=$url"
while kill -0 $SPID 2>/dev/null; do
  kill -0 $CPID 2>/dev/null || {{ tail -20 /tmp/cf.log; echo "FATAL tunnel died"; exit 1; }}
  sleep 30
done
tail -60 /tmp/server.log; echo "FATAL server exited"; exit 1
"""


def job_command(p: Preset, timeout: str) -> list[str]:
    return [*HF, "jobs", "run", "--detach", "--flavor", p.flavor, "--timeout", timeout,
            "--name", f"iosworld-{p.label}", "-s", "HF_TOKEN", "-s", "SERVE_TOKEN",
            p.image, "bash", "-c", container_script(p)]


# ------------------------------------------------------------------ local state

def state_dir(args: argparse.Namespace) -> Path:
    d = Path(args.state_dir).expanduser()
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    return d


def write_private(path: Path, text: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)


def load_state(args: argparse.Namespace, label: str) -> dict[str, Any]:
    f = state_dir(args) / f"{label}.json"
    return json.loads(f.read_text()) if f.exists() else {}


def save_state(args: argparse.Namespace, label: str, st: dict[str, Any]) -> None:
    write_private(state_dir(args) / f"{label}.json", json.dumps(st, indent=2))


def preset(label: str) -> Preset:
    if label not in PRESETS:
        raise SystemExit(f"unknown model {label!r}; one of: {', '.join(PRESETS)}")
    return PRESETS[label]


# ------------------------------------------------------------------ commands

def cmd_presets(args: argparse.Namespace) -> int:
    for p in PRESETS.values():
        print(f"{p.label:28} {p.flavor:13} ${PRICE_PER_HOUR[p.flavor]:.2f}/h  worst-case ${max_cost_usd(p.flavor, args.timeout):5.2f}"
              f"  name={p.served_name}  {p.notes}")
    return 0


def cmd_launch(args: argparse.Namespace) -> int:
    p = preset(args.model)
    cmd = job_command(p, args.timeout)
    cost = max_cost_usd(p.flavor, args.timeout)
    if args.dry_run:
        print(" ".join(cmd[:cmd.index("-c") + 1]) + " <container script below>")
        print(cmd[-1])
        print(f"# worst-case ${cost:.2f} ({p.flavor} x {args.timeout}); dry-run, nothing submitted", file=sys.stderr)
        return 0
    if cost > args.max_usd:
        raise SystemExit(f"worst-case ${cost:.2f} exceeds --max-usd {args.max_usd}")
    st = load_state(args, p.label)
    if st.get("job_id") and not st.get("cancelled"):
        raise SystemExit(f"{p.label} already has job {st['job_id']}; cancel it first")
    token = secrets.token_hex(24)
    env = dict(os.environ, SERVE_TOKEN=token)
    if not env.get("HF_TOKEN"):
        tok = subprocess.run([*HF, "auth", "token"], capture_output=True, text=True).stdout.strip().splitlines()
        if tok and tok[-1].startswith("hf_"):
            env["HF_TOKEN"] = tok[-1]
    out = subprocess.run(cmd, env=env, capture_output=True, text=True)
    sys.stderr.write(out.stderr.replace(token, "***"))
    m = re.search(r"\b([0-9a-f]{24})\b", out.stdout)
    if out.returncode != 0 or not m:
        print(out.stdout.replace(token, "***"))
        raise SystemExit("hf jobs run failed")
    save_state(args, p.label, {"job_id": m.group(1), "token": token, "launched": time.time(), "flavor": p.flavor})
    print(f"launched {p.label}: job {m.group(1)} ({p.flavor}, timeout {args.timeout}, worst-case ${cost:.2f})")
    return 0


def job_logs(job_id: str) -> str:
    return subprocess.run([*HF, "jobs", "logs", job_id], capture_output=True, text=True, timeout=120).stdout


def cmd_url(args: argparse.Namespace) -> int:
    p = preset(args.model)
    st = load_state(args, p.label)
    deadline = time.time() + args.wait
    while True:
        logs = job_logs(st["job_id"])
        if "FATAL" in logs:
            print("\n".join(logs.splitlines()[-60:]))
            raise SystemExit("job reported FATAL; cancel it")
        m = re.search(r"TUNNEL_URL=(https://[a-z0-9-]+\.trycloudflare\.com)", logs)
        if m:
            st["base_url"] = m.group(1) + "/v1"
            save_state(args, p.label, st)
            print(f"{p.label}: {st['base_url']}")
            return 0
        if time.time() > deadline:
            print("\n".join(logs.splitlines()[-20:]))
            raise SystemExit("no tunnel URL yet")
        time.sleep(20)


def http(url: str, token: str, body: dict[str, Any] | None = None, timeout: float = 120) -> tuple[int, Any]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Authorization": f"Bearer {token}",
                                                          "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")[:2000]


def check_request(p: Preset) -> dict[str, Any]:
    """The exact body the adapter sends for clock-001 step 1 (system + real iOSWorld home screen)."""
    from phoneref.chat import merge_extra_body, parse_extra_body
    from phoneref.schema import TOOL_SCHEMAS

    msgs = json.loads(FIXTURE.read_text())["messages"][:2]
    body: dict[str, Any] = {"model": p.served_name, "messages": msgs, "tools": TOOL_SCHEMAS,
                            "tool_choice": "auto", "temperature": 0.0}
    if p.reasoning_effort:
        body["chat_template_kwargs"] = {"reasoning_effort": p.reasoning_effort}
    return merge_extra_body(body, parse_extra_body(p.extra_body))


def evaluate_check(payload: Any) -> tuple[bool, str]:
    """Pass only on a structured OpenAI tool call with a known tool and schema-valid args (no content fallback)."""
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
    except Exception as e:  # noqa: BLE001 - report any shape problem
        return False, f"bad response: {e}: {str(payload)[:300]}"


def cmd_check(args: argparse.Namespace) -> int:
    p = preset(args.model)
    st = load_state(args, p.label)
    base, token = st["base_url"], st["token"]
    code, models = http(f"{base}/models", token, timeout=30)
    ids = [m.get("id") for m in (models or {}).get("data", [])] if code == 200 and isinstance(models, dict) else []
    print(f"/v1/models -> {code} {ids}")
    if code != 200 or p.served_name not in ids:
        return 1
    code_noauth, _ = http(f"{base}/models", "wrong-token", timeout=30)
    print(f"/v1/models with a wrong token -> {code_noauth} (must be 401)")
    if code_noauth != 401:
        return 1
    ok_all = True
    for i in range(args.repeat):
        t0 = time.time()
        code, payload = http(f"{base}/chat/completions", token, check_request(p))
        ok, detail = evaluate_check(payload) if code == 200 else (False, str(payload)[:500])
        print(f"chat #{i + 1} -> {code} in {time.time() - t0:.1f}s: {'PASS' if ok else 'FAIL'} {detail}")
        ok_all &= ok
    return 0 if ok_all else 1


def gh_secret(name: str, value: str) -> None:
    subprocess.run(["gh", "secret", "set", name, "-R", EVAL_REPO], input=value, text=True, check=True,
                   capture_output=True)


def cmd_secrets(args: argparse.Namespace) -> int:
    st = load_state(args, preset(args.model).label)
    gh_secret("IOSWORLD_BASE_URL", st["base_url"])
    gh_secret("IOSWORLD_API_KEY", st["token"])
    print(f"set IOSWORLD_BASE_URL and IOSWORLD_API_KEY on {EVAL_REPO} for {args.model}")
    return 0


def dispatch_inputs(p: Preset, label_suffix: str = "") -> dict[str, str]:
    check_served_name(p.served_name)
    return {"model_label": p.label + label_suffix, "base_url": "secret", "model_name": p.served_name, "shards": "5",
            "task_limit": "0", "max_steps": "35", "keep_screenshots": "true", "evaluate": "false",
            "reasoning_effort": p.reasoning_effort, "extra_body": p.extra_body}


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


def cmd_cancel(args: argparse.Namespace) -> int:
    p = preset(args.model)
    st = load_state(args, p.label)
    subprocess.run([*HF, "jobs", "cancel", st["job_id"]], check=False)
    st["cancelled"] = time.time()
    save_state(args, p.label, st)
    hours = (st["cancelled"] - st["launched"]) / 3600
    print(f"cancelled {st['job_id']} after {hours:.2f} h (~${hours * PRICE_PER_HOUR[p.flavor]:.2f})")
    ps = subprocess.run([*HF, "jobs", "ps"], capture_output=True, text=True).stdout
    print(ps.strip())
    return 0


def cmd_clear(args: argparse.Namespace) -> int:
    for name in ("IOSWORLD_BASE_URL", "IOSWORLD_API_KEY"):
        subprocess.run(["gh", "secret", "delete", name, "-R", EVAL_REPO], check=False)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state-dir", default="~/.cache/phoneref-iosworld")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("presets"); s.add_argument("--timeout", default=DEFAULT_TIMEOUT); s.set_defaults(fn=cmd_presets)
    s = sub.add_parser("launch"); s.add_argument("model"); s.add_argument("--timeout", default=DEFAULT_TIMEOUT)
    s.add_argument("--max-usd", type=float, default=9.0); s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_launch)
    s = sub.add_parser("url"); s.add_argument("model"); s.add_argument("--wait", type=int, default=2400); s.set_defaults(fn=cmd_url)
    s = sub.add_parser("check"); s.add_argument("model"); s.add_argument("--repeat", type=int, default=1); s.set_defaults(fn=cmd_check)
    s = sub.add_parser("secrets"); s.add_argument("model"); s.set_defaults(fn=cmd_secrets)
    s = sub.add_parser("dispatch"); s.add_argument("model"); s.add_argument("--label-suffix", default="")
    s.add_argument("--dry-run", action="store_true"); s.set_defaults(fn=cmd_dispatch)
    s = sub.add_parser("cancel"); s.add_argument("model"); s.set_defaults(fn=cmd_cancel)
    s = sub.add_parser("clear-secrets"); s.set_defaults(fn=cmd_clear)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
