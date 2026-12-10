"""CPU-only Modal job: merge Inkling-2-Mini NVFP4 + v3 checkpoint-235 at a scaled LoRA multiplier, then upload to a PRIVATE HF repo.

    modal secret create tmp-sberm-hf HF_TOKEN=<Sberm write token>      # temporary; delete right after
    modal run scripts/modal_inkling_scale_merge.py --scale-mult 0.3 --repo Sberm/phoneref-inkling-2-mini-v3-scale03-nvfp4
    modal secret delete tmp-sberm-hf --yes

The merged model is also left on the volume at /runs/models/inkling-v3-scale03-nvfp4. Never prints the token.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import modal

REPO_DIR = Path(__file__).resolve().parent.parent
SRC = "/phoneref_src"
BASE_REPO = "thinkingmachines/Inkling-2-Mini"
ADAPTER = "/runs/ckpt/phoneref-sft-v3-mix-20261209-204715-v3/checkpoint-235"

app = modal.App("phoneref-inkling-scale-merge")
hf_cache = modal.Volume.from_name("phoneref-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("phoneref-runs")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy", "huggingface_hub[hf_xet]>=0.30")
    .env({"HF_HOME": "/hf", "HF_HUB_ENABLE_HF_TRANSFER": "0"})
    .add_local_file(REPO_DIR / "scripts" / "merge_inkling_nvfp4.py", f"{SRC}/merge_inkling_nvfp4.py")
)


@app.function(image=image, volumes={"/hf": hf_cache, "/runs": runs}, secrets=[modal.Secret.from_name("tmp-sberm-hf")],
              cpu=4, memory=16384, timeout=3000)
def merge_and_upload(scale_mult: float, repo: str, out_name: str, adapter: str = ADAPTER) -> str:
    from huggingface_hub import HfApi, snapshot_download

    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    who = api.whoami()["name"]
    out, tmp = Path(f"/runs/models/{out_name}"), Path(f"/runs/models/{out_name}.tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    base_dir = snapshot_download(BASE_REPO, token=False)  # public repo: no token, never 403 on a locked one
    print(f"base snapshot: {base_dir}", flush=True)
    for dry in (["--dry-run"], []):
        subprocess.run([sys.executable, f"{SRC}/merge_inkling_nvfp4.py", "--base", base_dir, "--adapter", adapter,
                        "--out", str(tmp), "--scale-mult", str(scale_mult), *dry], check=True)
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    runs.commit()
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(folder_path=str(out), repo_id=repo, repo_type="model", ignore_patterns=[".cache/**"])
    info = api.model_info(repo, files_metadata=True)
    files = {s.rfilename: s.size for s in info.siblings}
    local = {p.name: p.stat().st_size for p in out.iterdir() if p.is_file()}
    same = all(files.get(n) == s for n, s in local.items())
    return (f"whoami={who} private={info.private} files={len(files)} bytes={sum(files.values())} "
            f"local_files={len(local)} sizes_match_local={same}")


@app.local_entrypoint()
def main(scale_mult: float = 0.3, repo: str = "Sberm/phoneref-inkling-2-mini-v3-scale03-nvfp4",
         out_name: str = "inkling-v3-scale03-nvfp4", adapter: str = ADAPTER):
    print(merge_and_upload.remote(scale_mult, repo, out_name, adapter))
