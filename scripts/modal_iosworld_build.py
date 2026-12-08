"""Modal build app for rebuilding Inkling-2-Mini v2 artifacts directly from Modal Volume `checkpoint-173`.

Kept in its own `modal.App` ("phoneref-iosworld-build") so `modal run scripts/modal_iosworld_build.py::merge_inkling_v2`
never hydrates the serve app's GPU images or ephemeral serve secret, and never attaches `HF_TOKEN`.

Run via `scripts/modal_iosworld_serve.py`:
    modal run scripts/modal_iosworld_build.py::merge_inkling_v2
    modal run scripts/modal_iosworld_build.py::build_inkling_gguf
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
SRC = "/phoneref_src"
LOCAL_REPO = REPO if (REPO / "scripts" / "modal_iosworld_serve.py").exists() else Path(SRC)
for _p in (str(LOCAL_REPO), SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.modal_iosworld_serve import build_imatrix_calibration_text  # noqa: E402

BUILD_APP_NAME = "phoneref-iosworld-build"
INKLING_BASE_REPO = "thinkingmachines/Inkling-2-Mini"
INKLING_V2_ADAPTER = "/runs/ckpt/phoneref-sft-full-mix-20261204-073844-v2/checkpoint-173"
INKLING_V2_MERGED_DIR = "/runs/models/inkling-v2-nvfp4"
INKLING_V2_GGUF_DIR = "/runs/models/inkling-v2-gguf"
INKLING_V2_GGUF_FILE = f"{INKLING_V2_GGUF_DIR}/phoneref-inkling-2-mini-v2-iq4_xs.gguf"

app = modal.App(BUILD_APP_NAME)
hf_cache = modal.Volume.from_name("phoneref-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("phoneref-runs", create_if_missing=True)
VOLUMES = {"/hf": hf_cache, "/runs": runs}

_PYTHON_SYMLINK_CMD = [
    "RUN if ! command -v python >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then "
    "ln -sf \"$(command -v python3)\" /usr/local/bin/python; fi"
]

merge_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy", "huggingface_hub[hf_xet]")
    .env({"HF_HOME": "/hf", "HF_HUB_ENABLE_HF_TRANSFER": "0", "PYTHONPATH": SRC})
    .add_local_file(LOCAL_REPO / "scripts" / "merge_inkling_nvfp4.py", f"{SRC}/scripts/merge_inkling_nvfp4.py")
    .add_local_file(LOCAL_REPO / "scripts" / "modal_iosworld_serve.py", f"{SRC}/scripts/modal_iosworld_serve.py")
)

gguf_image = (
    modal.Image.from_registry(
        "ghcr.io/ggml-org/llama.cpp:full-cuda12",
        setup_dockerfile_commands=_PYTHON_SYMLINK_CMD,
    )
    .entrypoint([])
    .env({"HF_HOME": "/hf", "HF_HUB_ENABLE_HF_TRANSFER": "0", "PYTHONPATH": SRC})
    .add_local_dir(LOCAL_REPO / "phoneref", f"{SRC}/phoneref")
    .add_local_file(LOCAL_REPO / "scripts" / "modal_iosworld_serve.py", f"{SRC}/scripts/modal_iosworld_serve.py")
)


@app.function(
    image=merge_image,
    volumes=VOLUMES,
    cpu=4,
    memory=16384,
    timeout=1800,
)
def merge_inkling_v2(force: bool = False) -> str:
    """CPU-only surgical merge of Modal checkpoint-173 into Inkling-2-Mini NVFP4 -> /runs/models/inkling-v2-nvfp4."""
    out = Path(INKLING_V2_MERGED_DIR)
    adapter = Path(INKLING_V2_ADAPTER)
    if not (adapter / "adapter_model.safetensors").exists():
        raise RuntimeError(f"missing v2 adapter at {adapter}")
    if (out / "model.safetensors.index.json").exists() and not force:
        print(f"merged checkpoint already present at {out}", flush=True)
        return str(out)
    # Public repo: explicitly drop any HF token so a locked token can never cause a 403.
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        os.environ.pop(k, None)
    from huggingface_hub import snapshot_download

    base_dir = snapshot_download(INKLING_BASE_REPO, token=False)
    print(f"base snapshot: {base_dir}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = Path(f"{INKLING_V2_MERGED_DIR}.tmp")
    if tmp_out.exists():
        shutil.rmtree(tmp_out)
    for dry in (["--dry-run"], []):
        cmd = [
            sys.executable,
            f"{SRC}/scripts/merge_inkling_nvfp4.py",
            "--base",
            base_dir,
            "--adapter",
            str(adapter),
            "--out",
            str(tmp_out),
            *dry,
        ]
        subprocess.run(cmd, check=True)
    if out.exists():
        shutil.rmtree(out)
    tmp_out.rename(out)
    runs.commit()
    hf_cache.commit()
    print(f"merged checkpoint written to {out}", flush=True)
    return str(out)


@app.function(
    image=gguf_image,
    volumes=VOLUMES,
    gpu="RTX-PRO-6000",
    cpu=8,
    memory=65536,
    timeout=2400,
)
def build_inkling_gguf(force: bool = False) -> str:
    """Convert /runs/models/inkling-v2-nvfp4 -> BF16 GGUF -> PhoneRef-calibrated imatrix -> IQ4_XS GGUF."""
    merged = Path(INKLING_V2_MERGED_DIR)
    if not (merged / "config.json").exists():
        raise RuntimeError(f"missing merged checkpoint at {merged}; run merge_inkling_v2 first")
    out_dir = Path(INKLING_V2_GGUF_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_gguf = Path(INKLING_V2_GGUF_FILE)
    if out_gguf.exists() and not force:
        print(f"IQ4_XS GGUF already present at {out_gguf} ({out_gguf.stat().st_size / 1e9:.2f} GB)", flush=True)
        return str(out_gguf)

    # Generate 113 synthetic PhoneRef episodes locally for imatrix calibration (zero external fetches).
    calib = Path("/tmp/calib.txt")
    calib.write_text(build_imatrix_calibration_text(count=113, seed=42), encoding="utf-8")
    print(f"wrote {calib} ({calib.stat().st_size} bytes)", flush=True)

    convert_py = next(
        (c for c in ("/app/convert_hf_to_gguf.py", "/llama.cpp/convert_hf_to_gguf.py") if Path(c).exists()),
        None,
    )
    if not convert_py:
        raise RuntimeError("convert_hf_to_gguf.py not found in llama.cpp image")
    imatrix_bin = shutil.which("llama-imatrix") or "/app/llama-imatrix"
    quantize_bin = shutil.which("llama-quantize") or "/app/llama-quantize"

    bf16_gguf = Path("/tmp/inkling-v2-bf16.gguf")
    imatrix_dat = out_dir / "imatrix.dat"
    tmp_gguf = out_dir / "phoneref-inkling-2-mini-v2-iq4_xs.gguf.tmp"
    try:
        subprocess.run(
            [sys.executable, convert_py, str(merged), "--outfile", str(bf16_gguf), "--outtype", "bf16"],
            check=True,
        )
        subprocess.run(
            [
                imatrix_bin,
                "-m",
                str(bf16_gguf),
                "-f",
                str(calib),
                "-o",
                str(imatrix_dat),
                "-ngl",
                "99",
                "--chunks",
                "64",
                "-c",
                "512",
            ],
            check=True,
        )
        subprocess.run(
            [quantize_bin, "--imatrix", str(imatrix_dat), str(bf16_gguf), str(tmp_gguf), "IQ4_XS"],
            check=True,
        )
        sz_gb = tmp_gguf.stat().st_size / 1e9
        if not (10.0 <= sz_gb <= 18.0):
            raise RuntimeError(f"unexpected IQ4_XS size: {sz_gb:.2f} GB; refusing to commit")
        tmp_gguf.rename(out_gguf)
    finally:
        for f in (bf16_gguf, tmp_gguf, calib):
            try:
                f.unlink()
            except OSError:
                pass
    runs.commit()
    print(f"built {out_gguf} ({sz_gb:.2f} GB)", flush=True)
    return str(out_gguf)
