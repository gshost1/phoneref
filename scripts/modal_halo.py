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
    PHONEREF_GLAIVE_N=400        size of the Glaive general tool-use slice in the v2 mix (v3 ships its own 800)

SFT v3 (tap-before-type, real clears, submitted searches, verify-before-done, 4 new categories) trains only on a
dataset built locally by scripts/build_sft_v3.py and baked into the image, never on the v2 HF commit:
    python scripts/build_sft_v3.py --v2-wording <v2 train-mix.jsonl> --out data/sft-v3
    PHONEREF_DATA_VERSION=v3 PHONEREF_DATA_DIR=data/sft-v3/halo modal run scripts/modal_halo.py::prep
    PHONEREF_DATA_VERSION=v3 PHONEREF_DATA_DIR=data/sft-v3/halo modal run scripts/modal_halo.py::smoke
    PHONEREF_DATA_VERSION=v3 PHONEREF_DATA_DIR=data/sft-v3/halo modal run scripts/modal_halo.py::train --recipe phoneref-sft-v3-mix
v3 recipes refuse v2 data, v2 recipes refuse v3 data (except the 500-row smoke), and the image is checked against the
build's manifest-v3.json (sha256 per file), so a v3 run can never silently train on gshost1/phoneref-ios-sft@fb3407a9.

SFT v4 "Inkling-light" (no give-up / app-discovery rows, + loop recovery and long-list reading, lr 2e-5, ~80 steps)
works the same way with its own build, marker (manifest-v4.json) and recipes (`-v4` in the name):
    python scripts/build_sft_v4.py --v2-wording <v2 train-mix.jsonl> --out data/sft-v4
    PHONEREF_DATA_VERSION=v4 PHONEREF_DATA_DIR=data/sft-v4/halo modal run scripts/modal_halo.py::train --recipe phoneref-sft-v4-inkling-light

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
V2_DATA_REPO, V2_DATA_REV = "gshost1/phoneref-ios-sft", "fb3407a93ee3a65457795a8504a6f7a796840ac8"
DATA_VERSION = os.environ.get("PHONEREF_DATA_VERSION", "v2")
DATA_FILE = "enriched_sft.jsonl"
HF_SECRET = os.environ.get("PHONEREF_HF_SECRET", "hf-token")
ALLOW_DRIFT = os.environ.get("PHONEREF_ALLOW_DRIFT", "")
GLAIVE_N = int(os.environ.get("PHONEREF_GLAIVE_N", "400"))
V3_DATA = "/phoneref_data_v3"  # the local v3 build, inside the image
V3_FILES = ["train.jsonl", "train-mix.jsonl", "train-500.jsonl", "eval.jsonl", "manifest-full.json",
            "manifest-500.json", "manifest-mix.json", "glaive-slice.manifest.json", "manifest-v3.json"]
# Recipes a v3 run may use: the v3 ones plus the 500-row smoke (its train-500.jsonl comes from the v3 build).
V3_SHARED_RECIPES = {"phoneref-sft-500"}
# Locally built data versions (scripts/build_sft_<version>.py): same file layout, own marker manifest-<version>.json.
LOCAL_VERSIONS = ("v3", "v4")


def _local_files(version: str) -> list[str]:
    """Files a local build ships; its marker manifest is last (the cache sentinel)."""
    return V3_FILES[:-1] + [f"manifest-{version}.json"]


def _local_data_dir(version: str) -> str:
    return f"/phoneref_data_{version}"


def _resolve_data_source(env: dict[str, str]) -> tuple[str, str, str]:
    """(data repo, data rev, local v3 dir) for a launch environment; raises SystemExit on an unsafe combination."""
    version = env.get("PHONEREF_DATA_VERSION", "v2")
    if version == "v2":
        if env.get("PHONEREF_DATA_DIR"):
            raise SystemExit("PHONEREF_DATA_DIR is only for PHONEREF_DATA_VERSION=v3 or v4")
        repo = env.get("PHONEREF_DATA_REPO", V2_DATA_REPO)
        rev = env.get("PHONEREF_DATA_REV", V2_DATA_REV)
        if repo and not re.fullmatch(r"[0-9a-f]{40}", rev):
            raise SystemExit(f"PHONEREF_DATA_REV must be a full commit SHA, got {rev!r}")
        return repo, rev, ""
    if version not in LOCAL_VERSIONS:
        raise SystemExit(f"PHONEREF_DATA_VERSION must be v2, v3 or v4, got {version!r}")
    for k in ("PHONEREF_DATA_REPO", "PHONEREF_DATA_REV", "PHONEREF_GLAIVE_N"):
        if k in env:
            raise SystemExit(f"{k} does not apply to {version}: {version} trains only on the local build in "
                             "PHONEREF_DATA_DIR")
    local = env.get("PHONEREF_DATA_DIR", "")
    if not local:
        raise SystemExit(f"PHONEREF_DATA_VERSION={version} needs PHONEREF_DATA_DIR="
                         f"<scripts/build_sft_{version}.py out>/halo")
    return "", "", local


def _verify_local_dir(halo: Path, version: str) -> dict:
    """Check a local build dir against its manifest-<version>.json (data_version + sha256 of every data file)."""
    import json

    marker = halo / f"manifest-{version}.json"
    if not marker.is_file():
        raise SystemExit(f"{halo} has no {marker.name}: build it with scripts/build_sft_{version}.py")
    man = json.loads(marker.read_text())
    if man.get("data_version") != version:
        raise SystemExit(f"{marker}: data_version {man.get('data_version')!r}, want {version!r}")
    for name in _local_files(version):
        if not (halo / name).is_file():
            raise SystemExit(f"{halo / name} missing")
    for name, info in man["files"].items():
        if hashlib.sha256((halo / name).read_bytes()).hexdigest() != info["sha256"]:
            raise SystemExit(f"{halo / name} does not match {marker.name} (edited after the build?)")
    return man


def _verify_v3_dir(halo: Path) -> dict:
    """Check a v3 build dir against its manifest-v3.json (data_version + sha256 of every data file)."""
    return _verify_local_dir(halo, "v3")


def _check_recipe(recipe: str, version: str) -> None:
    for v in LOCAL_VERSIONS:
        if f"-{v}" in recipe and version != v:
            raise RuntimeError(f"{recipe} is a {v} recipe; launch with PHONEREF_DATA_VERSION={v} PHONEREF_DATA_DIR=...")
    if version in LOCAL_VERSIONS and f"-{version}" not in recipe and recipe not in V3_SHARED_RECIPES:
        raise RuntimeError(f"{recipe} is a v2 recipe and the data is {version}; use a -{version} recipe")


if modal.is_local():
    DATA_REPO, DATA_REV, LOCAL_DATA = _resolve_data_source(dict(os.environ))
    if LOCAL_DATA:
        _verify_local_dir(Path(LOCAL_DATA), DATA_VERSION)
else:  # inside the container: the launch-time values were baked into the image env
    DATA_REPO, DATA_REV, LOCAL_DATA = (os.environ.get("PHONEREF_DATA_REPO", ""), os.environ.get("PHONEREF_DATA_REV", ""),
                                       os.environ.get("PHONEREF_DATA_DIR", ""))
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
image = base_image.env({"PHONEREF_DATA_VERSION": DATA_VERSION, "PHONEREF_DATA_REPO": DATA_REPO,
                        "PHONEREF_DATA_REV": DATA_REV, "PHONEREF_DATA_DIR": LOCAL_DATA,
                        "PHONEREF_HF_SECRET": HF_SECRET, "PHONEREF_ALLOW_DRIFT": ALLOW_DRIFT,
                        "PHONEREF_GLAIVE_N": str(GLAIVE_N)})
if LOCAL_DATA and modal.is_local():
    image = image.add_local_dir(LOCAL_DATA, _local_data_dir(DATA_VERSION))
image = _with_src(image)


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
    if DATA_VERSION in LOCAL_VERSIONS:  # the build's own manifest pins every file; prefix keeps versions apart
        marker = Path(_local_data_dir(DATA_VERSION), f"manifest-{DATA_VERSION}.json")
        return f"{DATA_VERSION}-" + hashlib.sha256(marker.read_bytes()).hexdigest()[:16]
    h.update(f"{DATA_REPO}@{DATA_REV}".encode())
    if GLAIVE_N != 400:  # 400 keeps the v2 cache key unchanged
        h.update(f"glaive={GLAIVE_N}".encode())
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
    print(f"dataset dir {halo} (data {DATA_VERSION})", flush=True)
    if DATA_VERSION in LOCAL_VERSIONS and not (halo / f"manifest-{DATA_VERSION}.json").exists():
        src = Path(_local_data_dir(DATA_VERSION))
        man = _verify_local_dir(src, DATA_VERSION)
        halo.mkdir(parents=True, exist_ok=True)
        for name in _local_files(DATA_VERSION):  # the marker manifest is last: the cache sentinel
            (halo / name).write_bytes(Path(src, name).read_bytes())
        print(f"train source: local {DATA_VERSION} build {man['generator_commit']} (glaive {man['glaive_n']}), "
              f"train-mix {man['files']['train-mix.jsonl']['sha256'][:12]}", flush=True)
        runs.commit()
    elif DATA_VERSION == "v2" and not (halo / "manifest-mix.json").exists():  # written last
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
             "--n", str(GLAIVE_N), "--cache", "/runs/bench-cache"])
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
    _check_recipe(recipe, DATA_VERSION)
    if DATA_VERSION in LOCAL_VERSIONS and f"-{DATA_VERSION}" not in recipe:
        # e.g. the 500-row smoke on v3/v4 rows: keep the run name honest
        tag = f"{tag}-{DATA_VERSION}data" if tag else f"{DATA_VERSION}data"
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
    log.write_text(f"# image {HALO_IMAGE}\n# halo root {halo_root}\n# data {DATA_VERSION} {data_dir}\n"
                   f"# {env_line} {' '.join(cmd)}\n")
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
