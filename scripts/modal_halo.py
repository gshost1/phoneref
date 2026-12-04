"""Modal launcher for phoneref: Halo SFT of Inkling-2-Mini on one H200, plus an eval endpoint.

Everything runs in Halo's own prebuilt image, so the training command is the one in the recipe header.
Training rows come from the private HF dataset gshost1/phoneref-ios-sft (generator trajectories with
GLM-5.4-reworded instructions), pinned to one commit; eval rows are regenerated from the generator (seed 42).
While the dataset is private, every entrypoint (serve included) needs a Modal secret with an HF read token:
    modal secret create hf-token HF_TOKEN=<token>
Launch-time overrides (read on the launching machine, like PHONEREF_ADAPTER):
    PHONEREF_DATA_REPO=          train on plain generator rows instead (no HF access needed)
    PHONEREF_DATA_REV=<sha>      another dataset commit (full 40-char commit SHA only, so the cache key is exact)
    PHONEREF_HF_SECRET=          attach no secret (once the dataset is public)
    PHONEREF_ALLOW_DRIFT=1       train even if our export differs from the uploaded halo/train.jsonl

    modal run scripts/modal_halo.py::prep             # CPU: generate + export + render-check, prints manifest
    modal run scripts/modal_halo.py::smoke            # H200: 5 steps of the 500-row recipe, checks the adapter saved
    modal run scripts/modal_halo.py::train --recipe phoneref-sft-500
    modal run scripts/modal_halo.py::train --recipe phoneref-sft-full
    modal run scripts/modal_halo.py::train --recipe phoneref-sft-full-mix   # + 400 general tool-use rows (Glaive)
    modal run scripts/modal_halo.py::list_runs        # list runs / adapters on the volume
    modal serve scripts/modal_halo.py                 # HF+PEFT OpenAI-compatible endpoint (base or adapter)

Then score from the Mac against the printed URL (token from scripts/new_serve_token.sh, run once):
    PHONEREF_SERVE_TOKEN="$(cat ~/.config/phoneref/serve_token)" python3 -m phoneref.cli eval --policy openai \
        --base-url https://<url>/v1 --model base --api-key-env PHONEREF_SERVE_TOKEN --eval-count 50 --out eval/base.json

Set PHONEREF_ADAPTER=<run name under /runs/ckpt> before `modal serve` to serve a trained adapter as model "sft".
Costs: H200 time only (Modal workspace credits). The smoke test is ~15 min including the first weight download.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
import subprocess
import time

import modal

HALO_IMAGE = os.environ.get("HALO_IMAGE", "public.ecr.aws/whitecircle/halo:hopper-1.3.0")
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
REPO = Path(__file__).resolve().parents[1]
SRC = "/phoneref_src"

# Training data source, read at launch and baked into the image env (Modal re-imports this module in the container).
DATA_REPO = os.environ.get("PHONEREF_DATA_REPO", "gshost1/phoneref-ios-sft")
DATA_REV = os.environ.get("PHONEREF_DATA_REV", "fb3407a93ee3a65457795a8504a6f7a796840ac8")
DATA_FILE = "enriched_sft.jsonl"
HF_SECRET = os.environ.get("PHONEREF_HF_SECRET", "hf-token")
ALLOW_DRIFT = os.environ.get("PHONEREF_ALLOW_DRIFT", "")
if DATA_REPO and not re.fullmatch(r"[0-9a-f]{40}", DATA_REV):
    raise SystemExit(f"PHONEREF_DATA_REV must be a full commit SHA, got {DATA_REV!r}")
DATA_SECRETS = [modal.Secret.from_name(HF_SECRET)] if DATA_REPO and HF_SECRET else []

app = modal.App("phoneref-halo")
hf_cache = modal.Volume.from_name("phoneref-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("phoneref-runs", create_if_missing=True)
VOLUMES = {"/hf": hf_cache, "/runs": runs}

base_image = modal.Image.from_registry(HALO_IMAGE).env(
    {
        "HF_HOME": "/hf",
        "HF_HUB_ENABLE_HF_TRANSFER": "0",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTHONPATH": SRC,
    }
)


def _with_src(img: modal.Image) -> modal.Image:
    # Modal requires local-file layers last, so every image variant adds the repo sources at the end.
    return (
        img.add_local_dir(REPO / "phoneref", f"{SRC}/phoneref")
        .add_local_dir(REPO / "recipes", f"{SRC}/recipes")
        .add_local_dir(REPO / "scripts", f"{SRC}/scripts")
    )


# Data-source settings go only on the training image, so changing them does not rebuild the serve image.
image = _with_src(base_image.env({"PHONEREF_DATA_REPO": DATA_REPO, "PHONEREF_DATA_REV": DATA_REV,
                                  "PHONEREF_HF_SECRET": HF_SECRET, "PHONEREF_ALLOW_DRIFT": ALLOW_DRIFT}))


def _sh(cmd: list[str] | str, log: Path | None = None, cwd: str | None = None) -> None:
    shown = cmd if isinstance(cmd, str) else " ".join(cmd)
    print(f"$ {shown}", flush=True)
    if log is None:
        subprocess.run(cmd, check=True, cwd=cwd, shell=isinstance(cmd, str))
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as fh:
        fh.write(f"$ {shown}\n")
        fh.flush()
        proc = subprocess.Popen(cmd, cwd=cwd, shell=isinstance(cmd, str), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            fh.write(line)
        if proc.wait() != 0:
            raise RuntimeError(f"command failed ({proc.returncode}): {shown}")


def _halo_root() -> str:
    for cand in ("/workspace", "/opt/halo", "/halo", "/app"):
        if Path(cand, "scripts/training/sft.py").exists():
            return cand
    found = subprocess.run("find / -path /proc -prune -o -path '*/scripts/training/sft.py' -print -quit",
                           shell=True, capture_output=True, text=True).stdout.strip()
    if not found:
        raise RuntimeError("scripts/training/sft.py not found in the Halo image")
    return str(Path(found).parents[2])


def _source_hash() -> str:
    """Hash of the generator/export code and data source, so the cached dataset is rebuilt when either changes."""
    h = hashlib.sha256()
    h.update(f"{DATA_REPO}@{DATA_REV}".encode())
    for p in sorted(Path(SRC, "phoneref").rglob("*.py")):
        h.update(str(p.relative_to(SRC)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _check_against_upload(raw: Path, manifest: Path) -> None:
    """Compare our export with the one uploaded next to the source rows; a mismatch means export code drifted.

    Fails before the cache sentinel is written, so drifted data is never cached or trained on silently.
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError
    import json

    try:
        ref_path = hf_hub_download(DATA_REPO, "halo/manifest.json", repo_type="dataset", revision=DATA_REV,
                                   local_dir=str(raw / "hf"))
    except EntryNotFoundError:
        print(f"no halo/manifest.json at {DATA_REPO}@{DATA_REV}: skipping the export drift check", flush=True)
        return
    ref = json.loads(Path(ref_path).read_text())
    ours = json.loads(manifest.read_text())
    want, got = ref.get("train_sha256"), ours.get("train_sha256")
    msg = (f"export train sha256 {got} vs uploaded halo/train.jsonl {want} "
           f"({ours.get('train_rows_total')} vs {ref.get('train_rows_total')} rows)")
    if want == got:
        print(msg + ": match", flush=True)
    elif ALLOW_DRIFT:
        print(msg + ": DIFFERENT, continuing because PHONEREF_ALLOW_DRIFT is set", flush=True)
    else:
        raise RuntimeError(msg + ": DIFFERENT (export code drifted; set PHONEREF_ALLOW_DRIFT=1 to train anyway)")


def _check_eval_overlap(train_src: Path, eval_src: Path) -> None:
    """Fail if a pinned (reworded) train instruction exactly equals a current eval instruction."""
    import json

    def instr(path: Path) -> list[str]:
        return [json.loads(line)["instruction"].strip().lower() for line in path.read_text().splitlines() if line]

    evals = set(instr(eval_src))
    hits = sorted({i for i in instr(train_src) if i in evals})
    if hits:
        raise RuntimeError(f"{len(hits)} train instructions equal eval instructions, e.g. {hits[:3]}")
    print("train/eval exact-instruction overlap: 0", flush=True)


def _prepare_data(halo_root: str) -> Path:
    """Export the full, 500-row and mix Halo datasets, then link them into Halo.

    Train source: DATA_FILE from DATA_REPO@DATA_REV (enriched), or the generator's own rows when DATA_REPO is
    empty. Eval rows always come from the generator (seed 42); the eval split is never enriched.

    Cached per source hash under /runs/data/<hash>/, so a code change always regenerates the data.
    """
    out = Path("/runs/data") / _source_hash()
    raw, halo = out / "raw", out / "halo"
    print(f"dataset dir {halo}", flush=True)
    if not (halo / "manifest-mix.json").exists():  # written last
        _sh(["python", "-m", "phoneref.cli", "generate", "--out", str(raw), "--seed", "42"])
        train_src = raw / "train_sft.jsonl"
        if DATA_REPO:
            from huggingface_hub import hf_hub_download

            train_src = Path(hf_hub_download(DATA_REPO, DATA_FILE, repo_type="dataset", revision=DATA_REV,
                                             local_dir=str(raw / "hf")))
            print(f"train source {DATA_REPO}@{DATA_REV}/{DATA_FILE}", flush=True)
            _check_eval_overlap(train_src, raw / "eval_sft.jsonl")
        _sh(["python", "-m", "phoneref.cli", "export-halo", "--train", str(train_src),
             "--eval", str(raw / "eval_sft.jsonl"), "--out", str(halo / "full")])
        _sh(["python", "-m", "phoneref.cli", "export-halo", "--train", str(train_src),
             "--out", str(halo / "500"), "--limit", "500"])
        (halo / "train.jsonl").write_bytes((halo / "full/train.jsonl").read_bytes())
        (halo / "eval.jsonl").write_bytes((halo / "full/eval.jsonl").read_bytes())
        (halo / "train-500.jsonl").write_bytes((halo / "500/train.jsonl").read_bytes())
        # General tool-use slice (Glaive v2, decontaminated vs BFCL/IFEval) mixed into the full set, for the
        # full vs full+general comparison against forgetting.
        _sh(["python", "-m", "phoneref.cli", "glaive-slice", "--out", str(raw / "glaive_slice.jsonl"),
             "--n", "400", "--cache", "/runs/bench-cache"])
        _sh(["python", "-m", "phoneref.cli", "export-halo", "--train", str(train_src),
             "--out", str(halo / "mix"), "--extra-rows", str(raw / "glaive_slice.jsonl")])
        (halo / "train-mix.jsonl").write_bytes((halo / "mix/train.jsonl").read_bytes())
        (halo / "glaive-slice.manifest.json").write_bytes((raw / "glaive_slice.manifest.json").read_bytes())
        if DATA_REPO:
            _check_against_upload(raw, halo / "full/manifest.json")
        (halo / "manifest-full.json").write_bytes((halo / "full/manifest.json").read_bytes())
        (halo / "manifest-500.json").write_bytes((halo / "500/manifest.json").read_bytes())
        (halo / "manifest-mix.json").write_bytes((halo / "mix/manifest.json").read_bytes())  # cache sentinel: last
        runs.commit()
    link = Path(halo_root, "data/phoneref")
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(halo)
    return halo


@app.function(image=image, volumes=VOLUMES, cpu=8, memory=16384, timeout=1800, secrets=DATA_SECRETS)
def prep() -> str:
    halo_root = _halo_root()
    halo = _prepare_data(halo_root)
    _sh(["python", f"{SRC}/scripts/check_sft_render.py", "--data", str(halo / "train.jsonl"),
         "--tokenizer", MODEL_ID, "--max-length", "8192"])
    _sh(["python", f"{SRC}/scripts/check_sft_render.py", "--data", str(halo / "train-mix.jsonl"),
         "--tokenizer", MODEL_ID, "--max-length", "8192"])
    _sh(["python", f"{SRC}/scripts/check_sft_render.py", "--data", str(halo / "eval.jsonl"),
         "--tokenizer", MODEL_ID, "--max-length", "8192", "--parity-rows", "0"])
    hf_cache.commit()
    return (halo / "manifest-full.json").read_text()


@app.function(image=image, volumes=VOLUMES, gpu="H200", cpu=16, memory=131072, timeout=6 * 3600, secrets=DATA_SECRETS)
def train(recipe: str = "phoneref-sft-500", max_steps: int = 0, tag: str = "") -> str:
    halo_root = _halo_root()
    _prepare_data(halo_root)
    name = f"{recipe}-{time.strftime('%Y%m%d-%H%M%S')}{'-' + tag if tag else ''}"
    out = Path("/runs/ckpt") / name
    log = Path("/runs/logs") / f"{name}.log"
    cmd = [
        "python", "scripts/training/sft.py", f"{SRC}/recipes/{recipe}.yaml",
        f"--output_dir={out}", "--report_to=none",
    ]
    if max_steps:
        cmd += [f"--max_steps={max_steps}", f"--save_steps={max_steps}", "--eval_strategy=no"]
    env_line = "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
    log.parent.mkdir(parents=True, exist_ok=True)
    data_dir = Path(halo_root, "data/phoneref").resolve()
    log.write_text(f"# image {HALO_IMAGE}\n# halo root {halo_root}\n# data {data_dir}\n# {env_line} {' '.join(cmd)}\n")
    try:
        _sh(cmd, log=log, cwd=halo_root)
    finally:
        runs.commit()
        hf_cache.commit()
    adapters = sorted(str(p.relative_to(out)) for p in out.rglob("adapter_model.safetensors"))
    print(f"run {name}: adapters {adapters}")
    if not adapters:
        raise RuntimeError(f"no adapter_model.safetensors under {out}")
    return name


@app.function(image=image, volumes=VOLUMES, gpu="H200", cpu=16, memory=131072, timeout=3600, secrets=DATA_SECRETS)
def smoke() -> str:
    """5 optimizer steps on the 500-row recipe: proves data load, memory, and adapter save before a real run."""
    return train.local(recipe="phoneref-sft-500", max_steps=5, tag="smoke")


@app.function(image=image, volumes=VOLUMES, timeout=600)
def runs_list() -> str:
    lines = []
    for p in sorted(Path("/runs/ckpt").glob("*")):
        ads = sorted(str(a.parent.relative_to(p)) for a in p.rglob("adapter_model.safetensors"))
        lines.append(f"{p.name}: {ads or 'no adapter'}")
    return "\n".join(lines) or "no runs yet"


# --- OpenAI-compatible endpoint (transformers + PEFT): works for the base model and for a Halo adapter -------------
# Halo notes no engine has served Inkling-2-Mini adapters yet, so this path does not depend on vLLM.

# The adapter name is read on the Mac at `modal serve` time and baked into the serve image's env, because Modal
# re-imports this module inside the container, where the local shell's environment does not exist.
serve_image = _with_src(base_image.env({"PHONEREF_ADAPTER": os.environ.get("PHONEREF_ADAPTER", "")}))
# Bearer token for the public endpoint: `modal secret create phoneref-serve PHONEREF_SERVE_TOKEN=<random>`
# (scripts/new_serve_token.sh does this and keeps the token in ~/.config/phoneref/serve_token, never printed).
serve_secret = modal.Secret.from_name("phoneref-serve")


@app.function(image=serve_image, volumes=VOLUMES, secrets=[serve_secret], gpu="H200", cpu=8, memory=131072,
              timeout=6 * 3600, scaledown_window=600, max_containers=1)
@modal.concurrent(max_inputs=1)
@modal.web_server(port=8000, startup_timeout=1800)
def serve() -> None:
    subprocess.Popen(["python", f"{SRC}/scripts/hf_openai_server.py", "--model", MODEL_ID,
                      "--adapter-root", "/runs/ckpt", "--port", "8000"])


@app.local_entrypoint()
def list_runs() -> None:
    print(runs_list.remote())
