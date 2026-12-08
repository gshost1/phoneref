"""Modal serve app for iOSWorld sweep models.

Uses ONLY Modal's native `@modal.web_server` HTTPS endpoint (`https://*.modal.run`) with container-side bearer auth
(`VLLM_API_KEY` / `LLAMA_ARG_API_KEY` from Modal Secret `phoneref-iosworld-serve`). Zero third-party tunnels.
Artifact rebuild jobs live in `scripts/modal_iosworld_build.py` so they never depend on this serve secret.

Deploy via `scripts/modal_iosworld_serve.py`:
    PHONEREF_MODAL_MODEL=inkling-base modal deploy scripts/modal_iosworld_app.py
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

REPO = Path(__file__).resolve().parent.parent
SRC = "/phoneref_src"
LOCAL_REPO = REPO if (REPO / "scripts" / "modal_iosworld_serve.py").exists() else Path(SRC)
for _p in (str(LOCAL_REPO), SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.modal_iosworld_serve import (  # noqa: E402
    APP_NAME,
    MODAL_PRESETS,
    MODAL_SECRET_NAME,
    build_serve_argv,
    check_served_name,
)

MODEL_LABEL = os.environ.get("PHONEREF_MODAL_MODEL", "inkling-base")
if MODEL_LABEL not in MODAL_PRESETS:
    raise SystemExit(f"PHONEREF_MODAL_MODEL={MODEL_LABEL!r} not in {sorted(MODAL_PRESETS)}")
PRESET = MODAL_PRESETS[MODEL_LABEL]
MODEL_SOURCE = os.environ.get("PHONEREF_MODAL_MODEL_SOURCE", PRESET.model_source)
check_served_name(PRESET.served_name)

app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name("phoneref-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("phoneref-runs", create_if_missing=True)
VOLUMES = {"/hf": hf_cache, "/runs": runs}

serve_secret = modal.Secret.from_name(MODAL_SECRET_NAME)
SERVE_SECRETS = [serve_secret]
if PRESET.requires_hf_token:
    SERVE_SECRETS.append(modal.Secret.from_name("hf-token"))

_PYTHON_SYMLINK_CMD = [
    "RUN if ! command -v python >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then "
    "ln -sf \"$(command -v python3)\" /usr/local/bin/python; fi"
]

serve_image = (
    modal.Image.from_registry(PRESET.image, setup_dockerfile_commands=_PYTHON_SYMLINK_CMD)
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/hf",
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
            "PYTHONPATH": SRC,
            "PHONEREF_MODAL_MODEL": MODEL_LABEL,
            "PHONEREF_MODAL_MODEL_SOURCE": MODEL_SOURCE,
        }
    )
    .add_local_file(LOCAL_REPO / "scripts" / "modal_iosworld_serve.py", f"{SRC}/scripts/modal_iosworld_serve.py")
)


def _clean_env(extra: dict[str, str], keep_hf_token: bool) -> dict[str, str]:
    env = dict(os.environ)
    if not keep_hf_token:
        for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
            env.pop(k, None)
    env.update(extra)
    return env


def _wait_for_port_or_crash(proc: subprocess.Popen[Any], port: int, timeout_s: float) -> None:
    """Fail fast if the model server exits during startup instead of waiting out startup_timeout on a GPU."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(f"{PRESET.server} exited during startup with exit code {rc}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                return
        except OSError:
            time.sleep(2.0)
    proc.terminate()
    raise RuntimeError(f"{PRESET.server} did not listen on port {port} within {int(timeout_s)}s")


@app.function(
    image=serve_image,
    volumes=VOLUMES,
    secrets=SERVE_SECRETS,
    gpu=PRESET.gpu,
    cpu=PRESET.cpu,
    memory=PRESET.memory_mib,
    min_containers=0,
    max_containers=1,
    scaledown_window=300,
    timeout=1800,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=8000, startup_timeout=1800)
def serve() -> None:
    """Start vLLM or llama-server on 0.0.0.0:8000 behind Modal's native HTTPS proxy with bearer auth."""
    serve_token = os.environ.get("SERVE_TOKEN", "").strip()
    if len(serve_token) < 32:
        raise RuntimeError("SERVE_TOKEN missing or too short in Modal secret phoneref-iosworld-serve")
    if MODEL_SOURCE.startswith("/") and not Path(MODEL_SOURCE).exists():
        raise RuntimeError(f"model path {MODEL_SOURCE!r} not found on Modal volume")

    argv = build_serve_argv(PRESET, model_source=MODEL_SOURCE)
    auth_env = {"VLLM_API_KEY": serve_token} if PRESET.server == "vllm" else {"LLAMA_ARG_API_KEY": serve_token}
    env = _clean_env(auth_env, keep_hf_token=PRESET.requires_hf_token)
    print(f"starting {PRESET.server} for {PRESET.label} on {PRESET.gpu}: {' '.join(argv)}", flush=True)
    proc = subprocess.Popen(argv, env=env)
    _wait_for_port_or_crash(proc, port=8000, timeout_s=1750.0)
