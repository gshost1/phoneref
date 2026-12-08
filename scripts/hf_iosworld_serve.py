#!/usr/bin/env python3
"""Serve one of the 6 iOSWorld sweep models on an HF Job via native `--expose 8000` + a local auth relay.

Inside HF Jobs, we run ONLY the model server (`vllm` or `llama-server`) bound to 0.0.0.0:8000 behind HF's built-in
private `--expose 8000` proxy (`https://<job_id>--8000.hf.jobs/v1`, authenticated by HF's edge with `HF_TOKEN`).
Never download or run third-party tunnels (`cloudflared`, `ngrok`, etc.) inside an HF Job.

Because the public eval repo (`gshost1/phoneref-iosworld-eval`) must never hold `HF_TOKEN`, run `relay` on your own
machine (e.g. fronted by your host's reverse proxy / named tunnel): it verifies an ephemeral bearer token saved in
`--state-dir` (0600) and attaches `HF_TOKEN` locally when forwarding `GET /v1/models` and `POST /v1/chat/completions`
to `https://<job_id>--8000.hf.jobs/v1`.

    python scripts/hf_iosworld_serve.py presets                  # list the 6 models and their worst-case cost
    python scripts/hf_iosworld_serve.py launch MODEL --dry-run   # print the exact `hf jobs run` argv, submit nothing
    python scripts/hf_iosworld_serve.py launch MODEL             # SPENDS MONEY: submits the job, saves token + job id
    python scripts/hf_iosworld_serve.py url MODEL                # wait for SERVER_READY=1 in job logs, print HF URL
    python scripts/hf_iosworld_serve.py relay MODEL              # run local auth relay on 127.0.0.1:8780 -> HF --expose
    python scripts/hf_iosworld_serve.py check MODEL --direct     # verify HF --expose directly with local HF_TOKEN
    python scripts/hf_iosworld_serve.py check MODEL --base-url URL  # verify relay URL + ephemeral token (200/401/tool_calls)
    python scripts/hf_iosworld_serve.py secrets MODEL --base-url URL # set IOSWORLD_BASE_URL / IOSWORLD_API_KEY (stdin)
    python scripts/hf_iosworld_serve.py dispatch MODEL           # 5-shard full sweep on the public repo
    python scripts/hf_iosworld_serve.py cancel MODEL             # cancel the HF Job, then `hf jobs ps` must be empty
    python scripts/hf_iosworld_serve.py clear-secrets            # delete both repo secrets after the last sweep

State (job id, ephemeral relay token, URLs) lives in --state-dir (default ~/.cache/phoneref-iosworld, files 0600).
Tokens are never printed.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import re
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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
ALLOWED_RELAY_ROUTES = {("GET", "/v1/models"), ("POST", "/v1/chat/completions")}
MAX_RELAY_BODY_BYTES = 16 * 1024 * 1024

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


def hf_expose_url(job_id: str) -> str:
    return f"https://{job_id}--8000.hf.jobs/v1"


def validate_public_relay_url(url: str) -> str:
    clean = url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(clean)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not host:
        raise SystemExit(f"relay --base-url must be https://..., got {url!r}")
    if host.endswith(".hf.jobs") or host == "hf.jobs":
        raise SystemExit("refusing to store a direct *.hf.jobs URL in the public eval repo (would require HF_TOKEN)")
    if host.endswith(".trycloudflare.com") or host == "trycloudflare.com":
        raise SystemExit("refusing trycloudflare.com URL; use HF --expose 8000 + your own host relay")
    if host in {"localhost", "127.0.0.1", "::1"}:
        raise SystemExit(f"relay --base-url must be publicly reachable by GitHub Actions, got loopback {url!r}")
    if not clean.endswith("/v1"):
        raise SystemExit(f"relay --base-url must end with /v1, got {url!r}")
    return clean


def validate_hf_public_url(url: str) -> str:
    clean = url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(clean)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not host or not host.endswith(".hf.jobs") or host == "hf.jobs":
        raise SystemExit(f"expected https://*.hf.jobs/v1 URL for --expose-public job, got {url!r}")
    if parsed.query or parsed.fragment or parsed.username or parsed.password or parsed.port is not None:
        raise SystemExit(f"unexpected query/fragment/auth/port in HF public URL {url!r}")
    if parsed.path != "/v1":
        raise SystemExit(f"expected /v1 path in HF public URL {url!r}")
    return clean


AUTH_PROXY_SCRIPT = """import hmac, json, os, sys, urllib.error, urllib.parse, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOK = os.environ["SERVE_TOKEN"].encode()
BEARER = b"Bearer " + TOK
ALLOWED = {("GET", "/v1/models"), ("POST", "/v1/chat/completions")}
MAX_BYTES = 16 * 1024 * 1024


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _json(self, code, obj):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def _handle(self, method):
        p = urllib.parse.urlsplit(self.path)
        if (method, p.path) not in ALLOWED or p.query:
            return self._json(404, {"error": "not found"})
        xkey = (self.headers.get("X-Api-Key") or "").strip().encode()
        auth = (self.headers.get("Authorization") or "").strip().encode()
        if not (hmac.compare_digest(xkey, TOK) or hmac.compare_digest(auth, BEARER)):
            return self._json(401, {"error": "unauthorized"})
        body = None
        if method == "POST":
            cl = self.headers.get("Content-Length")
            if cl is None:
                return self._json(411, {"error": "content-length required"})
            try:
                n = int(cl)
            except ValueError:
                return self._json(400, {"error": "invalid content-length"})
            if n < 0 or n > MAX_BYTES:
                return self._json(413, {"error": "payload too large"})
            body = self.rfile.read(n) if n else b""
        hdrs = {"Authorization": "Bearer " + os.environ["SERVE_TOKEN"]}
        if body is not None:
            hdrs["Content-Type"] = "application/json"
        req = urllib.request.Request("http://127.0.0.1:8001" + p.path, data=body, method=method, headers=hdrs)
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                rb, code, ct = r.read(), r.status, r.headers.get("Content-Type", "application/json")
        except urllib.error.HTTPError as e:
            with e:
                rb, code = e.read(), e.code
                ct = e.headers.get("Content-Type", "application/json") if e.headers else "application/json"
        except Exception as e:
            return self._json(502, {"error": str(e)[:300]})
        self.send_response(code)
        self.send_header("Content-Type", ct)
        self.send_header("Content-Length", str(len(rb)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(rb)

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")

    def log_message(self, fmt, *args):
        path = urllib.parse.urlsplit(self.path).path
        status = args[1] if len(args) > 1 else "-"
        print(f"[auth-proxy] {self.command} {path} -> {status}", file=sys.stderr, flush=True)


ThreadingHTTPServer(("0.0.0.0", 8000), H).serve_forever()
"""


def container_script(p: Preset, *, expose_public: bool = False) -> str:
    """Bash run inside the HF Job. Serves on 0.0.0.0:8000 behind HF's native `--expose` or `--expose-public` edge proxy.

    HF's `--expose-public` edge proxy strips the `Authorization` header while forwarding `X-Api-Key`, so in public mode
    the model server binds loopback 127.0.0.1:8001 (--api-key "$SERVE_TOKEN") behind a stdlib auth bridge on 0.0.0.0:8000
    that validates `X-Api-Key` (or `Authorization: Bearer`) and forwards only `/v1/models` and `/v1/chat/completions`.
    """
    check_served_name(p.served_name)
    auth_arg = ' --api-key "$SERVE_TOKEN"' if expose_public else ""
    auth_guard = '[ -n "${SERVE_TOKEN:-}" ] || { echo "FATAL missing SERVE_TOKEN"; exit 1; }\n' if expose_public else ""
    bind_host = "127.0.0.1" if expose_public else "0.0.0.0"
    bind_port = 8001 if expose_public else 8000
    ready_headers = "{'Authorization': 'Bearer ' + os.environ['SERVE_TOKEN']}" if expose_public else "{}"
    if p.server == "vllm":
        serve = (f"vllm serve {p.repo} --served-model-name {p.served_name} "
                 f"--host {bind_host} --port {bind_port}{auth_arg} {p.args}")
        ready = f"http://127.0.0.1:{bind_port}/v1/models"
        fetch = ""
    else:
        serve = (f"$(command -v llama-server || echo /app/llama-server) -m /models/{p.gguf_file} --alias {p.served_name} "
                 f"--host {bind_host} --port {bind_port}{auth_arg} {p.args}")
        ready = f"http://127.0.0.1:{bind_port}/health"
        fetch = (
            "mkdir -p /models\n"
            "python3 -m pip install -q --break-system-packages 'huggingface_hub[hf_xet]' >/dev/null 2>&1 "
            "|| python3 -m pip install -q 'huggingface_hub[hf_xet]' >/dev/null 2>&1 || true\n"
            f"python3 -c \"from huggingface_hub import hf_hub_download as d; print(d('{p.repo}', '{p.gguf_file}', "
            "local_dir='/models'))\" || { echo 'FATAL gguf download failed'; exit 1; }\n"
        )
    proxy_start = ""
    keepalive_cond = "kill -0 $SPID 2>/dev/null"
    if expose_public:
        proxy_start = (
            "cat <<'PYAUTH' > /tmp/auth_proxy.py\n"
            f"{AUTH_PROXY_SCRIPT}"
            "PYAUTH\n"
            "python3 /tmp/auth_proxy.py > /tmp/auth_proxy.log 2>&1 &\n"
            "APID=$!\n"
            "pcode=0\n"
            "for i in $(seq 1 30); do\n"
            "  kill -0 $APID 2>/dev/null || { tail -40 /tmp/auth_proxy.log; echo \"FATAL auth proxy died\"; exit 1; }\n"
            "  pcode=$(python3 -c \"import os, urllib.request\n"
            "req = urllib.request.Request('http://127.0.0.1:8000/v1/models', headers={'X-Api-Key': os.environ['SERVE_TOKEN']})\n"
            "try: print(urllib.request.urlopen(req,timeout=5).status)\n"
            "except Exception as e: print(getattr(e,'code',0))\" 2>/dev/null)\n"
            "  [ \"$pcode\" = 200 ] && break\n"
            "  sleep 1\n"
            "done\n"
            "[ \"$pcode\" = 200 ] || { tail -40 /tmp/auth_proxy.log; echo \"FATAL auth proxy not ready\"; exit 1; }\n"
        )
        keepalive_cond = "kill -0 $SPID 2>/dev/null && kill -0 $APID 2>/dev/null"
    return f"""set -u
log() {{ echo "[$(date -u +%H:%M:%S)] $*"; }}
{auth_guard}{fetch}log "starting {p.server} server for {p.label}"
{serve} > /tmp/server.log 2>&1 &
SPID=$!
code=0
for i in $(seq 1 360); do
  kill -0 $SPID 2>/dev/null || {{ tail -60 /tmp/server.log; echo "FATAL server died"; exit 1; }}
  code=$(python3 -c "import os, urllib.request
req = urllib.request.Request('{ready}', headers={ready_headers})
try: print(urllib.request.urlopen(req,timeout=5).status)
except Exception as e: print(getattr(e,'code',0))" 2>/dev/null)
  [ "$code" = 200 ] && break
  sleep 5
done
[ "$code" = 200 ] || {{ tail -60 /tmp/server.log; echo "FATAL server not ready after 30 min"; exit 1; }}
{proxy_start}log "server ready"; tail -5 /tmp/server.log
echo "SERVER_READY=1"
while {keepalive_cond}; do
  sleep 30
done
tail -60 /tmp/server.log; [ -f /tmp/auth_proxy.log ] && tail -40 /tmp/auth_proxy.log; echo "FATAL server exited"; exit 1
"""


def job_command(p: Preset, timeout: str, *, expose_public: bool = False) -> list[str]:
    expose_flag = "--expose-public" if expose_public else "--expose"
    secrets_args = ["-s", "HF_TOKEN", "-s", "SERVE_TOKEN"] if expose_public else ["-s", "HF_TOKEN"]
    return [*HF, "jobs", "run", "--detach", expose_flag, "8000", "--flavor", p.flavor, "--timeout", timeout,
            "--name", f"iosworld-{p.label}", *secrets_args,
            p.image, "bash", "-c", container_script(p, expose_public=expose_public)]


# ------------------------------------------------------------------ local state & tokens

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


def preset(label: str, repo_owner: str = "") -> Preset:
    if label not in PRESETS:
        raise SystemExit(f"unknown model {label!r}; one of: {', '.join(PRESETS)}")
    p = PRESETS[label]
    owner = repo_owner.strip()
    if owner and p.repo.startswith("cioran123/"):
        p = replace(p, repo=f"{owner}/{p.repo.split('/', 1)[1]}")
    return p


def resolve_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.exists():
        tok = token_file.read_text().strip()
        if tok:
            return tok
    out = subprocess.run([*HF, "auth", "token"], capture_output=True, text=True).stdout.strip().splitlines()
    if out and out[-1].startswith("hf_"):
        return out[-1]
    raise SystemExit("HF_TOKEN not set and no cached Hugging Face token found")


def redact(text: str, *secrets_to_hide: str) -> str:
    for s in secrets_to_hide:
        if s:
            text = text.replace(s, "***")
    return text


# ------------------------------------------------------------------ local auth relay

def make_relay_handler(upstream_origin: str, hf_tok: str, client_tok: str, upstream_timeout: float = 180.0):
    """Build an HTTP handler that checks an ephemeral client bearer token and forwards to HF `--expose` with HF_TOKEN."""
    origin = upstream_origin.rstrip("/")
    expected_auth = f"Bearer {client_tok}".encode()

    class RelayHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _handle(self, method: str) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            if (method, parsed.path) not in ALLOWED_RELAY_ROUTES or parsed.query:
                self._send_json(404, {"error": "not found"})
                return
            got = (self.headers.get("Authorization") or "").encode()
            if not hmac.compare_digest(got, expected_auth):
                self._send_json(401, {"error": "unauthorized"})
                return
            body: bytes | None = None
            if method == "POST":
                cl_hdr = self.headers.get("Content-Length")
                if cl_hdr is None:
                    self._send_json(411, {"error": "content-length required"})
                    return
                try:
                    length = int(cl_hdr)
                except ValueError:
                    self._send_json(400, {"error": "invalid content-length"})
                    return
                if length < 0 or length > MAX_RELAY_BODY_BYTES:
                    self._send_json(413, {"error": "payload too large"})
                    return
                body = self.rfile.read(length) if length else b""
            headers = {"Authorization": f"Bearer {hf_tok}"}
            if body is not None:
                headers["Content-Type"] = "application/json"
            req = urllib.request.Request(origin + parsed.path, data=body, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=upstream_timeout) as resp:
                    resp_body = resp.read()
                    status = resp.status
                    ctype = resp.headers.get("Content-Type", "application/json")
            except urllib.error.HTTPError as e:
                with e:
                    resp_body = e.read()
                    status = e.code
                    ctype = e.headers.get("Content-Type", "application/json") if e.headers else "application/json"
            except Exception as e:  # noqa: BLE001
                self._send_json(502, {"error": redact(str(e), hf_tok, client_tok)[:400]})
                return
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(resp_body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(resp_body)

        def do_GET(self) -> None:  # noqa: N802
            self._handle("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle("POST")

        def log_message(self, fmt: str, *args: Any) -> None:
            path = urllib.parse.urlsplit(self.path).path
            status = args[1] if len(args) > 1 else "-"
            print(f"[relay] {self.command} {path} -> {status}", file=sys.stderr, flush=True)

    return RelayHandler


# ------------------------------------------------------------------ commands

def cmd_presets(args: argparse.Namespace) -> int:
    for p in PRESETS.values():
        print(f"{p.label:28} {p.flavor:13} ${PRICE_PER_HOUR[p.flavor]:.2f}/h  worst-case ${max_cost_usd(p.flavor, args.timeout):5.2f}"
              f"  name={p.served_name}  {p.notes}")
    return 0


def cmd_launch(args: argparse.Namespace) -> int:
    p = preset(args.model, getattr(args, "repo_owner", ""))
    expose_public = bool(getattr(args, "expose_public", False))
    cmd = job_command(p, args.timeout, expose_public=expose_public)
    cost = max_cost_usd(p.flavor, args.timeout)
    if args.dry_run:
        print(" ".join(cmd[:cmd.index("-c") + 1]) + " <container script below>")
        print(cmd[-1])
        print(f"# repo={p.repo} expose_public={expose_public} worst-case ${cost:.2f} ({p.flavor} x {args.timeout}); dry-run, nothing submitted", file=sys.stderr)
        return 0
    if cost > args.max_usd:
        raise SystemExit(f"worst-case ${cost:.2f} exceeds --max-usd {args.max_usd}")
    st = load_state(args, p.label)
    if st.get("job_id") and not st.get("cancelled"):
        raise SystemExit(f"{p.label} already has job {st['job_id']}; cancel it first")
    hf_tok = resolve_hf_token()
    token = secrets.token_hex(24)  # ephemeral bearer token for GitHub Actions (relay or --expose-public --api-key)
    env = dict(os.environ, HF_TOKEN=hf_tok)
    if expose_public:
        env["SERVE_TOKEN"] = token
    out = subprocess.run(cmd, env=env, capture_output=True, text=True)
    sys.stderr.write(redact(out.stderr, hf_tok, token))
    m = re.search(r"\b([0-9a-f]{24})\b", out.stdout)
    if out.returncode != 0 or not m:
        print(redact(out.stdout, hf_tok, token))
        raise SystemExit("hf jobs run failed")
    job_id = m.group(1)
    save_state(args, p.label, {
        "job_id": job_id,
        "repo": p.repo,
        "hf_base_url": hf_expose_url(job_id),
        "expose_public": expose_public,
        "token": token,
        "launched": time.time(),
        "flavor": p.flavor,
    })
    print(f"launched {p.label} ({p.repo}): job {job_id} ({p.flavor}, expose_public={expose_public}, timeout {args.timeout}, worst-case ${cost:.2f})")
    print(f"hf_base_url: {hf_expose_url(job_id)}")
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
        if re.search(r"^SERVER_READY=1$", logs, re.MULTILINE):
            st["hf_base_url"] = hf_expose_url(st["job_id"])
            save_state(args, p.label, st)
            print(f"{p.label}: {st['hf_base_url']}")
            return 0
        if time.time() > deadline:
            print("\n".join(logs.splitlines()[-20:]))
            raise SystemExit("server not ready yet")
        time.sleep(20)


def cmd_relay(args: argparse.Namespace) -> int:
    p = preset(args.model)
    st = load_state(args, p.label)
    if not st.get("job_id") or not st.get("token"):
        raise SystemExit(f"no active state for {p.label}; run launch first")
    hf_tok = resolve_hf_token()
    upstream_base = st.get("hf_base_url") or hf_expose_url(st["job_id"])
    upstream_origin = upstream_base[:-3] if upstream_base.endswith("/v1") else upstream_base
    handler = make_relay_handler(upstream_origin, hf_tok, st["token"], upstream_timeout=args.timeout)
    srv = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"relay listening on http://{args.host}:{args.port}/v1 -> {upstream_origin}/v1 (ephemeral token auth)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        return 0
    finally:
        srv.server_close()
    return 0


def http(url: str, token: str, body: dict[str, Any] | None = None, timeout: float = 120) -> tuple[int, Any]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Authorization": f"Bearer {token}",
                                                          "X-Api-Key": token,
                                                          "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        with e:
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
    expose_public = bool(st.get("expose_public"))
    if args.direct:
        base = st.get("hf_base_url") or hf_expose_url(st["job_id"])
        token = st["token"] if expose_public else resolve_hf_token()
        allowed_reject = {401} if expose_public else {401, 403}
    elif expose_public:
        base = validate_hf_public_url(args.base_url or st.get("hf_base_url") or hf_expose_url(st["job_id"]))
        token = st["token"]
        allowed_reject = {401}
    else:
        base = (args.base_url or st.get("relay_url") or "").strip().rstrip("/")
        if not base:
            raise SystemExit("pass --base-url <relay /v1 URL> or --direct")
        token = st["token"]
        allowed_reject = {401}
    code, models = http(f"{base}/models", token, timeout=30)
    ids = [m.get("id") for m in (models or {}).get("data", [])] if code == 200 and isinstance(models, dict) else []
    print(f"/v1/models -> {code} {ids}")
    if code != 200 or p.served_name not in ids:
        return 1
    if expose_public:
        code_noauth, _ = http(f"{base}/chat/completions", "wrong-token", check_request(p), timeout=30)
        print(f"/v1/chat/completions with a wrong token -> {code_noauth} (must be in {sorted(allowed_reject)})")
    else:
        code_noauth, _ = http(f"{base}/models", "wrong-token", timeout=30)
        print(f"/v1/models with a wrong token -> {code_noauth} (must be in {sorted(allowed_reject)})")
    if code_noauth not in allowed_reject:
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
    p = preset(args.model)
    st = load_state(args, p.label)
    if st.get("expose_public") and not args.base_url:
        target_url = validate_hf_public_url(st.get("hf_base_url") or hf_expose_url(st["job_id"]))
    else:
        target_url = validate_public_relay_url(args.base_url or st.get("relay_url", ""))
        st["relay_url"] = target_url
        save_state(args, p.label, st)
    gh_secret("IOSWORLD_BASE_URL", target_url)
    gh_secret("IOSWORLD_API_KEY", st["token"])
    print(f"set IOSWORLD_BASE_URL ({target_url}) and ephemeral IOSWORLD_API_KEY on {EVAL_REPO} for {args.model}")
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
    s.add_argument("--max-usd", type=float, default=9.0); s.add_argument("--repo-owner", default="")
    s.add_argument("--expose-public", action="store_true"); s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_launch)
    s = sub.add_parser("url"); s.add_argument("model"); s.add_argument("--wait", type=int, default=2400); s.set_defaults(fn=cmd_url)
    s = sub.add_parser("relay"); s.add_argument("model"); s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8780); s.add_argument("--timeout", type=float, default=180.0)
    s.set_defaults(fn=cmd_relay)
    s = sub.add_parser("check"); s.add_argument("model"); s.add_argument("--base-url", default="")
    s.add_argument("--direct", action="store_true"); s.add_argument("--repeat", type=int, default=1)
    s.set_defaults(fn=cmd_check)
    s = sub.add_parser("secrets"); s.add_argument("model"); s.add_argument("--base-url", default="")
    s.set_defaults(fn=cmd_secrets)
    s = sub.add_parser("dispatch"); s.add_argument("model"); s.add_argument("--label-suffix", default="")
    s.add_argument("--dry-run", action="store_true"); s.set_defaults(fn=cmd_dispatch)
    s = sub.add_parser("cancel"); s.add_argument("model"); s.set_defaults(fn=cmd_cancel)
    s = sub.add_parser("clear-secrets"); s.set_defaults(fn=cmd_clear)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
