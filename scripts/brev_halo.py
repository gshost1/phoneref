#!/usr/bin/env python3
"""NVIDIA Brev launcher for phoneref: Halo SFT of Inkling-2-Mini on 1x H200 (any 1x GPU with >= 96 GB), plus eval serve.

Parity launcher with scripts/modal_halo.py: same subcommands (prep / smoke / train / serve / list-runs),
same Halo recipes (recipes/phoneref-sft-*.yaml), same seeded data export (seed 42), same Halo container image
(public.ecr.aws/whitecircle/halo:hopper-1.3.0), and local artifact pull into runs/brev/<step>/.

Prerequisites (done once by the user):
    brev login                           # authenticates the Brev CLI (never handled by this script)
    export HF_TOKEN=...                  # optional (Inkling-2-Mini and Glaive v2 are ungated)
    export PHONEREF_SERVE_TOKEN=...      # required only for `serve` (16+ chars, e.g. ~/.config/phoneref/serve_token)

Usage:
    python3 scripts/brev_halo.py prep --dry-run
    python3 scripts/brev_halo.py smoke --dry-run
    python3 scripts/brev_halo.py smoke --stop-after
    python3 scripts/brev_halo.py train --recipe phoneref-sft-500 --stop-after
    python3 scripts/brev_halo.py train --recipe phoneref-sft-full
    python3 scripts/brev_halo.py train --recipe phoneref-sft-full-mix
    python3 scripts/brev_halo.py list-runs
    PHONEREF_SERVE_TOKEN="$(cat ~/.config/phoneref/serve_token)" \\
        python3 scripts/brev_halo.py serve --adapter <run-name>

Official Brev CLI references verified against NVIDIA Brev Docs (Latest) and brevdev/brev-cli v0.6.337:
    - Instance creation:    https://docs.nvidia.com/brev/latest/cli/instance-creation
    - GPU search:           https://docs.nvidia.com/brev/latest/cli/search-discovery
    - Instance management:  https://docs.nvidia.com/brev/latest/cli/instance-management
    - Connectivity / SSH:   https://docs.nvidia.com/brev/latest/cli/connectivity
    - File transfer:        https://docs.nvidia.com/brev/latest/guides/development-tools/file-transfer-scp.md
    - Custom containers:    https://docs.nvidia.com/brev/latest/guides/development-tools/custom-containers.md
    - GPU catalog:          https://docs.nvidia.com/brev/latest/reference/gpu-types.md
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

HALO_IMAGE = os.environ.get("HALO_IMAGE", "public.ecr.aws/whitecircle/halo:hopper-1.3.0")
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
DEFAULT_SEED = 42
DEFAULT_INSTANCE = "phoneref-halo"
DEFAULT_GPUS = "H200"
# Packed 8,192-token blocks peak near 85 GiB (Halo: 49 GiB weights + ~4.4 GiB per 1k tokens; 7,326 tokens = 81.5 GiB),
# so an 80 GB H100 runs out of memory and a 94 GB H100 NVL (87.5 GiB) has no headroom. --min-vram lower at your own risk.
DEFAULT_MIN_VRAM_GB = 96
DEFAULT_MIN_DISK_GB = 200
DEFAULT_CREATE_TIMEOUT = 600
DEFAULT_INSTANCE_POLL_INTERVAL = 5.0
DEFAULT_CONTAINER_POLL_INTERVAL = 15.0
DEFAULT_SERVE_POLL_INTERVAL = 5.0
DEFAULT_MAX_SSH_FAILURES = 10
READY_INSTANCE_STATUSES = frozenset({"RUNNING", "READY"})
TERMINAL_FAILED_STATUSES = frozenset({"FAILED", "ERROR", "DELETED", "TERMINATED"})
EXPECTED_SEARCH_KEYS = frozenset(
    {"type", "gpu_count", "vram_per_gpu_gb", "disk_max_gb", "disk_min_gb", "price_per_hour"}
)
SEARCH_WRAPPER_KEYS = ("results", "instances", "instance_types", "items", "gpus", "offerings", "data", "workspaces")
# Docs: /home/ubuntu/workspace persists across `brev stop` / `brev start`:
#   https://docs.nvidia.com/brev/latest/cli/instance-management
#   https://docs.nvidia.com/brev/latest/guides/development-tools/file-transfer-scp.md
# UNVERIFIED: whether every Brev cloud provider uses /home/ubuntu/workspace (overridable via --remote-base).
DEFAULT_REMOTE_BASE = "/home/ubuntu/workspace"
SRC_IN_CONTAINER = "/phoneref_src"
SERVE_CONTAINER_NAME = "phoneref-halo-serve"
ENV_END_SENTINEL = "__PHONEREF_ENV_END__"

REPO = Path(__file__).resolve().parents[1]

RSYNC_EXCLUDES = (
    ".git/",
    "eval/",
    "runs/",
    "checkpoints/",
    "outputs/",
    "trajectories/",
    "data/real_ios/",
    "*.safetensors",
    "*.bin",
    "*.pt",
    "*.pth",
    "*.gguf",
    "*.ckpt",
    "*.parquet",
    ".venv/",
    "venv/",
    "__pycache__/",
    "*.py[cod]",
    ".pytest_cache/",
    ".ruff_cache/",
    ".ipynb_checkpoints/",
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    ".DS_Store",
)


def _fmt_cmd(cmd: list[str]) -> str:
    return " ".join(shlex.quote(c) for c in cmd)


def _print_cmd(cmd: list[str], note: str = "") -> None:
    suffix = f"   # {note}" if note else ""
    print(f"$ {_fmt_cmd(cmd)}{suffix}", flush=True)


def source_hash(repo_root: Path) -> str:
    """Hash of the generator/export code, identical to scripts/modal_halo.py::_source_hash."""
    h = hashlib.sha256()
    for p in sorted((repo_root / "phoneref").rglob("*.py")):
        h.update(str(p.relative_to(repo_root)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def resolve_out_dir(out_dir: str | Path | None, repo_root: Path = REPO) -> Path:
    """Resolve --out-dir: default goes under the repo root (runs/brev), independent of cwd."""
    if out_dir is None or str(out_dir) == "":
        return repo_root / "runs" / "brev"
    return Path(out_dir)


def validate_recipe(recipe: str, repo_root: Path = REPO) -> Path:
    path = repo_root / "recipes" / f"{recipe}.yaml"
    if not path.is_file():
        avail = sorted(p.stem for p in (repo_root / "recipes").glob("*.yaml"))
        raise SystemExit(f"unknown recipe {recipe!r} (expected {path}); available: {', '.join(avail)}")
    return path


# ---------------------------------------------------------------------------
# Brev CLI builders & JSON parsers (every command cites official Brev docs)
# ---------------------------------------------------------------------------


def brev_ls_cmd() -> list[str]:
    # Verified: https://docs.nvidia.com/brev/latest/cli/instance-management
    # Source (v0.6.337): https://github.com/brevdev/brev-cli/blob/v0.6.337/pkg/cmd/ls/ls.go
    return ["brev", "ls", "--json"]


def brev_search_cmd(gpu_name: str, min_vram_gb: int, min_disk_gb: int) -> list[str]:
    # Verified: https://docs.nvidia.com/brev/latest/cli/search-discovery
    # Source (v0.6.337): https://github.com/brevdev/brev-cli/blob/v0.6.337/pkg/cmd/gpusearch/gpusearch.go
    # Note: `brev create` has no --gpu-count flag (--count is number of instances, not GPUs per instance),
    # so we query `brev search --json` and filter strictly to gpu_count == 1 in Python.
    return [
        "brev",
        "search",
        "--gpu-name",
        gpu_name,
        "--min-vram",
        str(min_vram_gb),
        "--min-disk",
        str(min_disk_gb),
        "--sort",
        "price",
        "--json",
    ]


def brev_create_cmd(instance: str, instance_types: list[str], timeout: int = DEFAULT_CREATE_TIMEOUT) -> list[str]:
    # Verified: https://docs.nvidia.com/brev/latest/cli/instance-creation
    # Source (v0.6.337): https://github.com/brevdev/brev-cli/blob/v0.6.337/pkg/cmd/gpucreate/gpucreate.go
    # `--type` accepts a comma-separated fallback chain tried in order.
    # `--mode vm --jupyter=false` skips Jupyter setup on a plain GPU VM (Docker + NVIDIA Container Toolkit
    # are preinstalled per https://docs.nvidia.com/brev/latest/guides/development-tools/custom-containers.md).
    # UNVERIFIED: live `brev create --mode vm --jupyter=false` behavior across every cloud provider behind Brev.
    return [
        "brev",
        "create",
        instance,
        "--type",
        ",".join(instance_types),
        "--mode",
        "vm",
        "--jupyter=false",
        "--timeout",
        str(timeout),
    ]


def brev_start_cmd(instance: str) -> list[str]:
    # Verified: https://docs.nvidia.com/brev/latest/cli/instance-management
    # Source (v0.6.337): https://github.com/brevdev/brev-cli/blob/v0.6.337/pkg/cmd/start/start.go
    return ["brev", "start", instance]


def brev_refresh_cmd() -> list[str]:
    # Verified: https://docs.nvidia.com/brev/latest/cli/instance-management
    # Updates ~/.brev/ssh_config (included from ~/.ssh/config) so `ssh <instance>` and `rsync` resolve by name.
    return ["brev", "refresh"]


def brev_stop_cmd(instance: str) -> list[str]:
    # Verified: https://docs.nvidia.com/brev/latest/cli/instance-management
    # Source (v0.6.337): https://github.com/brevdev/brev-cli/blob/v0.6.337/pkg/cmd/stop/stop.go
    return ["brev", "stop", instance]


def brev_delete_cmd(instance: str) -> list[str]:
    # Verified: https://docs.nvidia.com/brev/latest/cli/instance-management
    # Source (v0.6.337): https://github.com/brevdev/brev-cli/blob/v0.6.337/pkg/cmd/delete/delete.go
    return ["brev", "delete", instance]


def brev_port_forward_cmd(instance: str, local_port: int, remote_port: int) -> list[str]:
    # Verified: https://docs.nvidia.com/brev/latest/cli/connectivity
    # Source (v0.6.337): https://github.com/brevdev/brev-cli/blob/v0.6.337/pkg/cmd/portforward/portforward.go
    # UNVERIFIED: long-running stability of `brev port-forward` under eval traffic (SSH -L fallback is also printed).
    return ["brev", "port-forward", instance, "--port", f"{local_port}:{remote_port}"]


def parse_brev_ls_json(raw: str) -> list[dict]:
    """Parse `brev ls --json` output into a list of workspace dicts.

    Verified schema (v0.6.337 pkg/cmd/ls/ls.go): {"workspaces": [{"name", "id", "status", ...}]}
    """
    text = raw.strip()
    if not text:
        return []
    data = json.loads(text)
    if isinstance(data, dict):
        ws = data.get("workspaces") or []
        return ws if isinstance(ws, list) else []
    if isinstance(data, list):
        return data
    return []


def parse_brev_search_json(raw: str) -> list[dict]:
    """Parse `brev search --json` output into a list of GPU SKU dicts.

    Accepts either a bare JSON list or a dict wrapper (mirroring parse_brev_ls_json),
    and warns loudly with the keys seen when the wrapper or items lack expected keys.
    """
    text = raw.strip()
    if not text:
        return []
    data = json.loads(text)
    items: list[dict] = []
    if isinstance(data, list):
        items = [x for x in data if isinstance(x, dict)]
    elif isinstance(data, dict):
        unwrapped = None
        for key in SEARCH_WRAPPER_KEYS:
            val = data.get(key)
            if isinstance(val, list):
                unwrapped = val
                break
        if unwrapped is None:
            list_vals = [v for v in data.values() if isinstance(v, list)]
            if list_vals:
                non_empty_dicts = [v for v in list_vals if v and isinstance(v[0], dict)]
                unwrapped = non_empty_dicts[0] if non_empty_dicts else list_vals[0]
        if unwrapped is not None:
            items = [x for x in unwrapped if isinstance(x, dict)]
        elif set(data.keys()) & EXPECTED_SEARCH_KEYS:
            items = [data]
        else:
            print(
                f"WARNING: `brev search --json` returned unexpected dict wrapper with no list; "
                f"keys seen: {sorted(data.keys())}",
                file=sys.stderr,
                flush=True,
            )
            return []
    else:
        print(
            f"WARNING: `brev search --json` returned unexpected JSON type {type(data).__name__}",
            file=sys.stderr,
            flush=True,
        )
        return []

    if items:
        keys_seen = sorted({k for item in items for k in item.keys()})
        if not (set(keys_seen) & EXPECTED_SEARCH_KEYS):
            print(
                f"WARNING: `brev search --json` returned {len(items)} item(s) with none of the expected keys "
                f"({', '.join(sorted(EXPECTED_SEARCH_KEYS))}); keys seen: {keys_seen}",
                file=sys.stderr,
                flush=True,
            )
    return items


def select_single_gpu_types(
    search_results_by_gpu: list[tuple[str, list[dict]]],
    min_vram_gb: float = DEFAULT_MIN_VRAM_GB,
    min_disk_gb: float = DEFAULT_MIN_DISK_GB,
) -> tuple[list[str], list[str]]:
    """Build a prioritized 1x-GPU fallback chain from `brev search --json` results.

    Preserves the caller's GPU family priority (e.g., H200 before H100). Within each family:
      - Strictly requires gpu_count == 1 (never accidentally provisions a multi-GPU node).
      - Requires vram_per_gpu_gb >= min_vram_gb.
      - Requires disk capacity >= min_disk_gb when disk fields are present (>0).
      - Prefers >= 96 GB VRAM before 80 GB VRAM (Inkling-2-Mini LoRA uses ~81.5-91.5 GiB at 7.3k-9.8k tokens),
        then sorts by price_per_hour ascending.
    """
    selected: list[str] = []
    seen: set[str] = set()
    warnings: list[str] = []

    for gpu_label, items in search_results_by_gpu:
        dict_items = [item for item in items if isinstance(item, dict)]
        if dict_items:
            keys_seen = sorted({k for item in dict_items for k in item.keys()})
            if not (set(keys_seen) & EXPECTED_SEARCH_KEYS):
                warnings.append(
                    f"WARNING: `brev search --json` for {gpu_label} returned {len(dict_items)} item(s) "
                    f"with none of the expected keys ({', '.join(sorted(EXPECTED_SEARCH_KEYS))}); "
                    f"keys seen: {keys_seen} — schema may have changed; pass --instance-type explicitly"
                )
                continue
        candidates = []
        for item in dict_items:
            inst_type = str(item.get("type") or "").strip()
            if not inst_type or inst_type in seen:
                continue
            gpu_count = int(item.get("gpu_count") or 0)
            vram = float(item.get("vram_per_gpu_gb") or 0.0)
            disk_max = float(item.get("disk_max_gb") or 0.0)
            disk_min = float(item.get("disk_min_gb") or 0.0)
            price = float(item.get("price_per_hour") or 1e9)
            if gpu_count != 1:
                continue
            if vram < min_vram_gb:
                continue
            max_disk = max(disk_max, disk_min)
            if max_disk > 0 and max_disk < min_disk_gb:
                continue
            # Tier 0: >= 96 GB (safe headroom for Inkling-2-Mini max_length=8192); Tier 1: 80-95 GB.
            vram_tier = 0 if vram >= 96.0 else 1
            candidates.append((vram_tier, price, inst_type, vram))

        candidates.sort(key=lambda row: (row[0], row[1], row[2]))
        for vram_tier, _price, inst_type, vram in candidates:
            if inst_type in seen:
                continue
            seen.add(inst_type)
            selected.append(inst_type)
            if vram_tier == 1:
                warnings.append(
                    f"fallback type {inst_type} ({gpu_label}) has {vram:.0f} GB VRAM "
                    "(likely out of memory: Inkling-2-Mini packed max_length=8192 peaks near 85 GiB; H200 141 GB preferred)"
                )

    return selected, warnings


# ---------------------------------------------------------------------------
# Sync, SSH, Docker, and secret-safe remote execution builders
# ---------------------------------------------------------------------------


def remote_paths(remote_base: str) -> dict[str, str]:
    base = remote_base.rstrip("/")
    state = f"{base}/phoneref-state"
    return {
        "base": base,
        "repo": f"{base}/phoneref",
        "state": state,
        "hf": f"{state}/hf",
        "runs": f"{state}/runs",
    }


def build_rsync_upload_cmd(repo: Path, instance: str, remote_repo: str) -> list[str]:
    # Uses the managed SSH Host alias `<instance>` written to ~/.brev/ssh_config by `brev refresh`
    # (verified in https://docs.nvidia.com/brev/latest/guides/development-tools/file-transfer-scp.md
    # and pkg/entity/entity.go::GetLocalIdentifier()).
    # Note: `brev copy` does not accept --exclude flags (verified in v0.6.337 pkg/cmd/copy/copy.go),
    # so we invoke `rsync` directly over the Brev-managed SSH alias to exclude .git, eval/, checkpoints, and secrets.
    cmd = ["rsync", "-az", "--delete"]
    for pat in RSYNC_EXCLUDES:
        cmd.extend(["--exclude", pat])
    cmd.extend([f"{str(repo).rstrip('/')}/", f"{instance}:{remote_repo.rstrip('/')}/"])
    return cmd


def container_name_for_run(run_name: str) -> str:
    """Return a valid Docker container name derived from a run name."""
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "-", run_name).strip("-.")
    return cleaned or "phoneref-run"


def _infer_step_from_run_name(run_name: str) -> str:
    if run_name.startswith("prep-"):
        return "prep"
    if run_name.endswith("-smoke"):
        return "smoke"
    return "train"


def _safe_rel_path(val: object, default: str) -> str:
    if not isinstance(val, str):
        return default
    cleaned = val.strip().strip("/")
    if not cleaned or ".." in cleaned.split("/"):
        return default
    return cleaned


def build_rsync_meta_pull_cmd(instance: str, remote_runs: str, local_logs_dir: Path, run_name: str) -> list[str]:
    """Build `rsync` command to pull the container-written `<run>.meta.json` manifest first."""
    r_runs = remote_runs.rstrip("/")
    return [
        "rsync",
        "-az",
        f"{instance}:{r_runs}/logs/{run_name}.meta.json",
        f"{str(local_logs_dir)}/",
    ]


def build_rsync_pull_plan(
    instance: str,
    remote_runs: str,
    local_step_dir: Path,
    step: str,
    data_hash: str,
    run_name: str = "",
    *,
    data_rel: str = "",
    log_rel: str = "",
    ckpt_rel: str = "",
) -> list[tuple[str, list[str]]]:
    """Build tagged (`manifest` / `log` / `ckpt`) `rsync` commands to pull step artifacts."""
    r_runs = remote_runs.rstrip("/")
    eff_data_rel = _safe_rel_path(data_rel, f"data/{data_hash}/halo")
    eff_log_rel = _safe_rel_path(log_rel, f"logs/{run_name}.log")
    eff_ckpt_rel = _safe_rel_path(ckpt_rel, f"ckpt/{run_name}")
    plan: list[tuple[str, list[str]]] = []
    # Always pull dataset manifests (small JSON files) when present.
    plan.append(
        (
            "manifest",
            [
                "rsync",
                "-az",
                "--include=*.json",
                "--exclude=*",
                f"{instance}:{r_runs}/{eff_data_rel}/",
                f"{str(local_step_dir / 'data')}/",
            ],
        )
    )
    if step == "prep":
        plan.append(
            (
                "log",
                [
                    "rsync",
                    "-az",
                    f"{instance}:{r_runs}/{eff_log_rel}",
                    f"{str(local_step_dir / 'logs')}/",
                ],
            )
        )
    elif step in ("smoke", "train"):
        plan.append(
            (
                "log",
                [
                    "rsync",
                    "-az",
                    f"{instance}:{r_runs}/{eff_log_rel}",
                    f"{str(local_step_dir / 'logs')}/",
                ],
            )
        )
        plan.append(
            (
                "ckpt",
                [
                    "rsync",
                    "-az",
                    f"{instance}:{r_runs}/{eff_ckpt_rel}/",
                    f"{str(local_step_dir / 'ckpt' / run_name)}/",
                ],
            )
        )
    return plan


def build_rsync_pull_cmds(
    instance: str,
    remote_runs: str,
    local_step_dir: Path,
    step: str,
    data_hash: str,
    run_name: str = "",
    *,
    data_rel: str = "",
    log_rel: str = "",
    ckpt_rel: str = "",
) -> list[list[str]]:
    """Build `rsync` commands to pull step artifacts back into `runs/brev/<step>/`."""
    return [
        cmd
        for _kind, cmd in build_rsync_pull_plan(
            instance,
            remote_runs,
            local_step_dir,
            step,
            data_hash,
            run_name=run_name,
            data_rel=data_rel,
            log_rel=log_rel,
            ckpt_rel=ckpt_rel,
        )
    ]


def build_docker_run_shell(
    paths: dict[str, str],
    halo_image: str,
    inner_args: list[str],
    *,
    use_gpu: bool = True,
    secret_env_names: list[str] | None = None,
    extra_env: Mapping[str, str] | None = None,
    detach: bool = False,
    container_name: str = "",
    publish_port: int | None = None,
) -> str:
    """Build the remote shell snippet that runs `inner_args` inside Halo's container.

    Secrets (HF_TOKEN, PHONEREF_SERVE_TOKEN) are NEVER embedded in command arguments: only bare
    `-e VAR_NAME` flags are passed so Docker reads values from the remote shell environment populated
    via SSH stdin.
    """
    docker_args = ["run", "--ipc=host"]
    if detach:
        docker_args.append("-d")
    else:
        docker_args.append("--rm")
    if container_name:
        docker_args.extend(["--name", container_name])
    if use_gpu:
        docker_args.extend(["--gpus", "all"])
    if publish_port is not None:
        docker_args.extend(["-p", f"127.0.0.1:{publish_port}:{publish_port}"])

    env_pairs = {
        "HF_HOME": "/hf",
        "HF_HUB_ENABLE_HF_TRANSFER": "0",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTHONPATH": SRC_IN_CONTAINER,
        "PHONEREF_SRC": SRC_IN_CONTAINER,
        "HALO_IMAGE": halo_image,
    }
    if use_gpu:
        env_pairs["CUDA_VISIBLE_DEVICES"] = "0"
    if extra_env:
        env_pairs.update(extra_env)

    for k, v in env_pairs.items():
        docker_args.extend(["-e", f"{k}={v}"])
    for name in secret_env_names or []:
        # Value-less `-e NAME` tells Docker to inherit NAME from the remote process env (never in argv).
        docker_args.extend(["-e", name])

    docker_args.extend(
        [
            "-v",
            f"{paths['repo']}:{SRC_IN_CONTAINER}:ro",
            "-v",
            f"{paths['hf']}:/hf",
            "-v",
            f"{paths['runs']}:/runs",
            halo_image,
            "python",
            f"{SRC_IN_CONTAINER}/scripts/brev_halo.py",
            "_remote",
            *inner_args,
        ]
    )

    quoted = " ".join(shlex.quote(a) for a in docker_args)
    # UNVERIFIED: whether default Brev VM user has docker group access without sudo (and whether sudoers allows -E).
    prefix = 'DOCKER="docker"; if ! $DOCKER info >/dev/null 2>&1; then DOCKER="sudo -E docker"; fi'
    return f"{prefix}; $DOCKER {quoted} < /dev/null"


def build_remote_env_wrapper(command_script: str, has_secrets: bool) -> str:
    """Wrap a remote bash command so forwarded env vars are read from stdin before running the command.

    Secret values travel only over encrypted SSH stdin — never in local argv, remote argv, ps output,
    stdout logs, or files on disk.
    """
    if not has_secrets:
        return f"set -euo pipefail; {command_script}"
    reader = (
        "set -euo pipefail; "
        f'while IFS= read -r _k_v; do [ "$_k_v" = "{ENV_END_SENTINEL}" ] && break; export "$_k_v"; done; '
        f"{command_script}"
    )
    return reader


def build_secret_stdin_payload(env_names: list[str], env: Mapping[str, str]) -> str:
    """Encode selected non-empty environment variables for SSH stdin delivery (never printed)."""
    lines: list[str] = []
    for name in env_names:
        val = env.get(name, "")
        if not val:
            continue
        if "\n" in val or "\r" in val:
            raise ValueError(f"environment variable {name} contains newline characters and cannot be forwarded")
        lines.append(f"{name}={val}")
    if not lines:
        return ""
    lines.append(ENV_END_SENTINEL)
    return "\n".join(lines) + "\n"


def ssh_cmd(instance: str, remote_script: str) -> list[str]:
    # Direct SSH using the Host alias generated by `brev refresh` in ~/.brev/ssh_config.
    # Verified: https://docs.nvidia.com/brev/latest/cli/connectivity
    # Note: OpenSSH joins trailing argv with spaces and passes the result to the remote login shell,
    # so we quote `remote_script` as a single argument to `bash -c`.
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=10",
        instance,
        f"bash -c {shlex.quote(remote_script)}",
    ]


def build_container_inspect_script(container_name: str, *, tail: int = 5) -> str:
    """Build remote shell snippet to query detached container state, exit code, and recent log tail."""
    q = shlex.quote(container_name)
    return (
        'set -euo pipefail; DOCKER="docker"; if ! $DOCKER info >/dev/null 2>&1; then DOCKER="sudo docker"; fi; '
        f'STATE=$($DOCKER inspect --format "{{{{.State.Status}}}} {{{{.State.ExitCode}}}}" {q} 2>/dev/null || echo "missing -1"); '
        'echo "STATE:$STATE"; '
        f'if [ "${{STATE%% *}}" != "missing" ]; then $DOCKER logs --tail {int(tail)} {q} 2>&1 || true; fi'
    )


def parse_container_inspect_output(raw: str) -> tuple[str, int, list[str]]:
    """Parse output of `build_container_inspect_script` into (status, exit_code, log_lines)."""
    lines = raw.splitlines()
    status = "unknown"
    exit_code = -1
    tail_lines: list[str] = []
    found_state = False
    for line in lines:
        if not found_state and line.startswith("STATE:"):
            parts = line[len("STATE:") :].strip().split()
            status = parts[0].lower() if parts else "unknown"
            try:
                exit_code = int(parts[1]) if len(parts) > 1 else -1
            except ValueError:
                exit_code = -1
            found_state = True
        elif found_state:
            tail_lines.append(line)
    return status, exit_code, tail_lines


def fetch_remote_container_logs(instance: str, container_name: str, *, tail: int = 120) -> str:
    """Best-effort fetch of recent `docker logs` from a remote container."""
    q = shlex.quote(container_name)
    script = (
        'set -euo pipefail; DOCKER="docker"; if ! $DOCKER info >/dev/null 2>&1; then DOCKER="sudo docker"; fi; '
        f"$DOCKER logs --tail {int(tail)} {q} 2>&1 || true"
    )
    try:
        return _run_host(
            ssh_cmd(instance, script),
            dry_run=False,
            capture=True,
            note=f"fetch logs for remote container {container_name!r}",
        )
    except Exception as exc:
        return f"(failed to fetch docker logs for {container_name!r}: {exc})"


def poll_detached_container(
    instance: str,
    container_name: str,
    *,
    poll_interval: float = DEFAULT_CONTAINER_POLL_INTERVAL,
    max_ssh_failures: int = DEFAULT_MAX_SSH_FAILURES,
) -> int:
    """Poll a detached Docker container over SSH until it exits, reconnecting on transient SSH failures."""
    inspect_script = build_container_inspect_script(container_name, tail=5)
    consecutive_ssh_failures = 0
    last_tail_line = ""

    while True:
        try:
            out = _run_host(
                ssh_cmd(instance, inspect_script),
                dry_run=False,
                capture=True,
                note=f"poll container {container_name!r}",
            )
            consecutive_ssh_failures = 0
        except subprocess.CalledProcessError as exc:
            consecutive_ssh_failures += 1
            print(
                f"warning: transient SSH error polling {container_name!r} "
                f"({consecutive_ssh_failures}/{max_ssh_failures}): {exc}",
                file=sys.stderr,
                flush=True,
            )
            if consecutive_ssh_failures >= max_ssh_failures:
                raise ConnectionError(
                    f"lost SSH connection while polling container {container_name!r} after "
                    f"{consecutive_ssh_failures} consecutive failures; reattach with: "
                    f"python3 scripts/brev_halo.py status --instance {instance} --run {container_name} --follow"
                ) from exc
            time.sleep(min(poll_interval * consecutive_ssh_failures, 60.0))
            continue

        status, exit_code, tail_lines = parse_container_inspect_output(out)
        non_empty = [ln for ln in tail_lines if ln.strip()]
        if non_empty and non_empty[-1] != last_tail_line:
            last_tail_line = non_empty[-1]
            print(f"[{container_name} | {status}] {last_tail_line}", flush=True)
        else:
            print(f"[{container_name} | {status}] waiting...", flush=True)

        if status in ("running", "created", "restarting"):
            time.sleep(poll_interval)
            continue
        if status == "exited":
            if exit_code == 0:
                return 0
            logs = fetch_remote_container_logs(instance, container_name, tail=80)
            if logs.strip():
                print(f"--- tail of docker logs ({container_name}) ---\n{logs}", file=sys.stderr, flush=True)
            raise RuntimeError(f"remote container {container_name!r} exited with code {exit_code}")
        if status == "missing":
            raise RuntimeError(f"remote container {container_name!r} not found on instance {instance!r}")
        logs = fetch_remote_container_logs(instance, container_name, tail=80)
        if logs.strip():
            print(f"--- tail of docker logs ({container_name}) ---\n{logs}", file=sys.stderr, flush=True)
        raise RuntimeError(f"remote container {container_name!r} entered status {status!r} (exit_code={exit_code})")


def pull_run_artifacts(
    instance: str,
    remote_runs: str,
    out_dir_root: Path,
    step: str,
    fallback_data_hash: str,
    run_name: str,
    *,
    dry_run: bool,
    strict_ckpt: bool = True,
) -> dict:
    """Pull `<run>.meta.json` first, then pull dataset manifests, logs, and checkpoints using container paths.

    Manifest pull failures (both `.meta.json` and dataset `*.json`) warn instead of failing the whole step.
    """
    if dry_run:
        resolved_step = _infer_step_from_run_name(run_name) if step == "auto" else step
        local_step_dir = out_dir_root / resolved_step
        _run_host(
            build_rsync_meta_pull_cmd(instance, remote_runs, local_step_dir / "logs", run_name),
            dry_run=True,
            note=f"pull container metadata for {run_name} (authoritative data hash & paths)",
        )
        for kind, cmd in build_rsync_pull_plan(
            instance, remote_runs, local_step_dir, resolved_step, fallback_data_hash, run_name=run_name
        ):
            _run_host(cmd, dry_run=True, note=f"pull {kind} results to {local_step_dir}/")
        return {}

    meta: dict = {}
    meta_bytes: bytes | None = None
    if step == "auto":
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_logs = Path(tmp_dir)
            meta_cmd = build_rsync_meta_pull_cmd(instance, remote_runs, tmp_logs, run_name)
            try:
                _run_host(meta_cmd, dry_run=False, note=f"pull container metadata for {run_name}")
                meta_file = tmp_logs / f"{run_name}.meta.json"
                if meta_file.is_file():
                    meta_bytes = meta_file.read_bytes()
                    parsed = json.loads(meta_bytes.decode("utf-8"))
                    if isinstance(parsed, dict):
                        meta = parsed
            except Exception as exc:
                print(
                    f"warning: failed to pull/parse {run_name}.meta.json ({exc}); "
                    f"falling back to local source hash {fallback_data_hash}",
                    file=sys.stderr,
                    flush=True,
                )
        raw_step = str(meta.get("step") or "").strip().lower()
        resolved_step = raw_step if raw_step in ("prep", "smoke", "train") else _infer_step_from_run_name(run_name)
        local_step_dir = out_dir_root / resolved_step
        (local_step_dir / "logs").mkdir(parents=True, exist_ok=True)
        if meta_bytes is not None:
            (local_step_dir / "logs" / f"{run_name}.meta.json").write_bytes(meta_bytes)
    else:
        resolved_step = step
        local_step_dir = out_dir_root / resolved_step
        (local_step_dir / "logs").mkdir(parents=True, exist_ok=True)
        meta_cmd = build_rsync_meta_pull_cmd(instance, remote_runs, local_step_dir / "logs", run_name)
        try:
            _run_host(meta_cmd, dry_run=False, note=f"pull container metadata for {run_name}")
            meta_file = local_step_dir / "logs" / f"{run_name}.meta.json"
            if meta_file.is_file():
                parsed = json.loads(meta_file.read_text())
                if isinstance(parsed, dict):
                    meta = parsed
        except Exception as exc:
            print(
                f"warning: failed to pull/parse {run_name}.meta.json ({exc}); "
                f"falling back to local source hash {fallback_data_hash}",
                file=sys.stderr,
                flush=True,
            )

    (local_step_dir / "data").mkdir(parents=True, exist_ok=True)
    if resolved_step in ("smoke", "train"):
        (local_step_dir / "ckpt" / run_name).mkdir(parents=True, exist_ok=True)

    eff_hash = str(meta.get("data_hash") or fallback_data_hash)
    data_rel = str(meta.get("data_rel") or "")
    log_rel = str(meta.get("log_rel") or "")
    ckpt_rel = str(meta.get("ckpt_rel") or "")

    for kind, pull_cmd in build_rsync_pull_plan(
        instance,
        remote_runs,
        local_step_dir,
        resolved_step,
        eff_hash,
        run_name=run_name,
        data_rel=data_rel,
        log_rel=log_rel,
        ckpt_rel=ckpt_rel,
    ):
        try:
            _run_host(pull_cmd, dry_run=False, note=f"pull {kind} results to {local_step_dir}/")
        except Exception as exc:
            if kind == "manifest":
                print(
                    f"warning: dataset manifest pull failed ({exc}); continuing without failing step",
                    file=sys.stderr,
                    flush=True,
                )
            elif kind == "log":
                print(
                    f"warning: run log pull failed ({exc}); continuing",
                    file=sys.stderr,
                    flush=True,
                )
            elif strict_ckpt:
                raise
            else:
                print(
                    f"warning: checkpoint pull failed ({exc}); reattach later with: "
                    f"python3 scripts/brev_halo.py pull --instance {instance} --run {run_name}",
                    file=sys.stderr,
                    flush=True,
                )
    return meta


def describe_inner_commands(
    step: str,
    data_hash: str,
    recipe: str = "",
    run_name: str = "",
    max_steps: int = 0,
    remote_port: int = 8000,
) -> list[str]:
    """Human-readable preview of the commands executed inside Halo's container (for --dry-run)."""
    raw = f"/runs/data/{data_hash}/raw"
    halo = f"/runs/data/{data_hash}/halo"
    data_cmds = [
        f"python -m phoneref.cli generate --out {raw} --seed {DEFAULT_SEED}",
        f"python -m phoneref.cli export-halo --train {raw}/train_sft.jsonl --eval {raw}/eval_sft.jsonl --out {halo}/full",
        f"python -m phoneref.cli export-halo --train {raw}/train_sft.jsonl --out {halo}/500 --limit 500",
        f"python -m phoneref.cli glaive-slice --out {raw}/glaive_slice.jsonl --n 400 --cache /runs/bench-cache",
        f"python -m phoneref.cli export-halo --train {raw}/train_sft.jsonl --out {halo}/mix --extra-rows {raw}/glaive_slice.jsonl",
        f"ln -sfn {halo} <halo_root>/data/phoneref",
    ]
    if step == "prep":
        return data_cmds + [
            f"python {SRC_IN_CONTAINER}/scripts/check_sft_render.py --data {halo}/train.jsonl --tokenizer {MODEL_ID} --max-length 8192",
            f"python {SRC_IN_CONTAINER}/scripts/check_sft_render.py --data {halo}/train-mix.jsonl --tokenizer {MODEL_ID} --max-length 8192",
            f"python {SRC_IN_CONTAINER}/scripts/check_sft_render.py --data {halo}/eval.jsonl --tokenizer {MODEL_ID} --max-length 8192 --parity-rows 0",
        ]
    if step in ("smoke", "train"):
        out = f"/runs/ckpt/{run_name}"
        sft = (
            f"CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
            f"python scripts/training/sft.py {SRC_IN_CONTAINER}/recipes/{recipe}.yaml "
            f"--output_dir={out} --report_to=none"
        )
        if max_steps:
            sft += f" --max_steps={max_steps} --save_steps={max_steps} --eval_strategy=no"
        return data_cmds + [sft, f"# verify adapter_model.safetensors exists under {out}"]
    if step == "serve":
        return [
            f"python {SRC_IN_CONTAINER}/scripts/hf_openai_server.py --model {MODEL_ID} "
            f"--adapter-root /runs/ckpt --port {remote_port}"
        ]
    if step == "list-runs":
        return ["list /runs/ckpt/* and locate adapter_model.safetensors"]
    return []


# ---------------------------------------------------------------------------
# Subprocess helpers (host side)
# ---------------------------------------------------------------------------


def _run_host(
    cmd: list[str],
    *,
    dry_run: bool,
    capture: bool = False,
    stdin_text: str | None = None,
    note: str = "",
) -> str:
    _print_cmd(cmd, note=note)
    if dry_run:
        return ""
    if capture:
        res = subprocess.run(cmd, check=True, text=True, capture_output=True, input=stdin_text)
        return res.stdout
    subprocess.run(cmd, check=True, text=True, input=stdin_text)
    return ""


def _require_local_bin(name: str, hint: str) -> None:
    if shutil.which(name) is None:
        raise SystemExit(f"required tool {name!r} not found in PATH ({hint})")


def wait_for_instance_running(
    instance: str,
    *,
    timeout: float = DEFAULT_CREATE_TIMEOUT,
    poll_interval: float = DEFAULT_INSTANCE_POLL_INTERVAL,
) -> dict:
    """Poll `brev ls --json` until `instance` reaches RUNNING/READY, or raise on terminal failure/timeout."""
    deadline = time.monotonic() + max(0.0, float(timeout))
    last_status = "UNKNOWN"
    while True:
        ls_out = _run_host(brev_ls_cmd(), dry_run=False, capture=True, note=f"poll status of {instance!r}")
        workspaces = parse_brev_ls_json(ls_out)
        ws = next((w for w in workspaces if w.get("name") == instance), None)
        last_status = str(ws.get("status") or "").upper() if ws is not None else "MISSING"
        if last_status in READY_INSTANCE_STATUSES and ws is not None:
            print(f"instance {instance!r} is {last_status}", flush=True)
            return ws
        if last_status in TERMINAL_FAILED_STATUSES:
            raise RuntimeError(f"instance {instance!r} entered terminal status {last_status!r} while waiting for RUNNING")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"timed out after {timeout:.0f}s waiting for instance {instance!r} to reach RUNNING "
                f"(last status={last_status!r})"
            )
        print(f"waiting for instance {instance!r} to become RUNNING (status={last_status!r})...", flush=True)
        time.sleep(min(poll_interval, remaining))


def ensure_instance(
    args: argparse.Namespace,
    *,
    on_instance_exists: Callable[[], None] | None = None,
) -> None:
    """Reuse an existing Brev instance by name, start it if stopped, or create a 1x H200 (>= 96 GB VRAM)."""
    instance = args.instance
    gpu_list = [g.strip() for g in args.gpu.split(",") if g.strip()]

    if args.dry_run:
        _print_cmd(brev_ls_cmd(), note="check if instance already exists")
        if args.instance_type:
            types = [t.strip() for t in args.instance_type.split(",") if t.strip()]
        else:
            for g in gpu_list:
                _print_cmd(
                    brev_search_cmd(g, args.min_vram, args.min_disk),
                    note=f"discover 1x {g} SKUs (filtered to gpu_count==1, sorted by price)",
                )
            types = [f"<1x-{'-then-1x-'.join(gpu_list)}-types-from-search>"]
        _print_cmd(
            brev_create_cmd(instance, types, timeout=args.timeout),
            note="skipped if instance already exists (if stopped, runs `brev start` and polls until RUNNING)",
        )
        if on_instance_exists is not None:
            on_instance_exists()
        _print_cmd(brev_refresh_cmd(), note="sync ~/.brev/ssh_config after instance is RUNNING")
        return

    _require_local_bin(
        "brev",
        "install Brev CLI: https://docs.nvidia.com/brev/latest/cli/getting-started, then run `brev login`",
    )
    ls_out = _run_host(brev_ls_cmd(), dry_run=False, capture=True, note="check existing Brev instances")
    workspaces = parse_brev_ls_json(ls_out)
    existing = next((w for w in workspaces if w.get("name") == instance), None)

    if existing is not None:
        if on_instance_exists is not None:
            on_instance_exists()
        # UNVERIFIED: exact status strings across all transient lifecycle states in `brev ls --json`.
        status = str(existing.get("status") or "").upper()
        gpu = existing.get("gpu") or existing.get("instance_type") or "unknown"
        print(f"reusing existing Brev instance {instance!r} (status={status or 'UNKNOWN'}, gpu={gpu})", flush=True)
        if status == "STOPPED":
            _run_host(brev_start_cmd(instance), dry_run=False, note="start stopped instance")
            wait_for_instance_running(instance, timeout=args.timeout)
        elif status not in READY_INSTANCE_STATUSES:
            print(
                f"instance {instance!r} is in transitional status {status!r}; polling until RUNNING...",
                flush=True,
            )
            wait_for_instance_running(instance, timeout=args.timeout)
    else:
        if args.instance_type:
            types = [t.strip() for t in args.instance_type.split(",") if t.strip()]
        else:
            results: list[tuple[str, list[dict]]] = []
            for g in gpu_list:
                raw = _run_host(
                    brev_search_cmd(g, args.min_vram, args.min_disk),
                    dry_run=False,
                    capture=True,
                    note=f"search 1x {g} SKUs",
                )
                results.append((g, parse_brev_search_json(raw)))
            types, warnings = select_single_gpu_types(results, min_vram_gb=args.min_vram, min_disk_gb=args.min_disk)
            for w in warnings:
                stream = sys.stderr if w.startswith("WARNING:") else sys.stdout
                print(w if w.startswith("WARNING:") else f"warning: {w}", file=stream, flush=True)
            if not types:
                raise SystemExit(
                    f"no 1x GPU instance types found for {gpu_list} with >= {args.min_vram} GB VRAM "
                    f"and >= {args.min_disk} GB disk; try `brev search --gpu-name H200` or pass --instance-type"
                )
            print(
                f"selected 1x GPU fallback chain ({len(types)} types): {', '.join(types[:6])}"
                + (" ..." if len(types) > 6 else ""),
                flush=True,
            )
        _run_host(brev_create_cmd(instance, types, timeout=args.timeout), dry_run=False, note="create GPU instance")
        if on_instance_exists is not None:
            on_instance_exists()
        wait_for_instance_running(instance, timeout=args.timeout)

    _run_host(brev_refresh_cmd(), dry_run=False, note="update ~/.brev/ssh_config")


def sync_and_prepare_host(args: argparse.Namespace, paths: dict[str, str], *, need_gpu: bool = True) -> None:
    """Create persistent dirs, rsync the repo, verify Docker/GPU, and pull Halo's prebuilt image."""
    instance = args.instance
    if not args.dry_run:
        _require_local_bin("ssh", "OpenSSH client is required")
        if not args.no_sync:
            _require_local_bin("rsync", "rsync is required to sync the repository")

    # 1. Ensure persistent directories exist and rsync is present on the remote VM.
    # UNVERIFIED: whether rsync is preinstalled on every Brev VM image.
    mkdir_script = (
        f"set -euo pipefail; "
        f"mkdir -p {shlex.quote(paths['repo'])} {shlex.quote(paths['hf'])} {shlex.quote(paths['runs'])}; "
        f"command -v rsync >/dev/null || {{ echo 'rsync not found on remote VM; install with: sudo apt-get update && sudo apt-get install -y rsync' >&2; exit 1; }}"
    )
    _run_host(ssh_cmd(instance, mkdir_script), dry_run=args.dry_run, note="prepare persistent workspace dirs")

    # 2. Sync repo (excluding .git, eval/, checkpoints, secrets).
    if not args.no_sync:
        _run_host(
            build_rsync_upload_cmd(REPO, instance, paths["repo"]),
            dry_run=args.dry_run,
            note="sync repo (excluding .git, eval/, checkpoints, secrets)",
        )

    # 3. Verify Docker (+ nvidia-smi for GPU steps) and pull Halo's prebuilt image.
    # Verified: Brev instances have Docker + NVIDIA Container Toolkit preinstalled:
    #   https://docs.nvidia.com/brev/latest/guides/development-tools/custom-containers.md
    # UNVERIFIED: whether public.ecr.aws/whitecircle/halo:hopper-1.3.0 pulls cleanly without auth/rate limits on Brev.
    gpu_check = "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; " if need_gpu else ""
    pull_script = (
        f"set -euo pipefail; {gpu_check}"
        'DOCKER="docker"; if ! $DOCKER info >/dev/null 2>&1; then DOCKER="sudo docker"; fi; '
        f"$DOCKER pull {shlex.quote(args.halo_image)}"
    )
    _run_host(ssh_cmd(instance, pull_script), dry_run=args.dry_run, note="verify GPU/Docker and pull Halo image")


def print_teardown_commands(instance: str, *, remote_base: str = DEFAULT_REMOTE_BASE, stopped: bool = False) -> None:
    print("\n--- Brev teardown commands (never auto-deleted) ---", flush=True)
    if stopped:
        print(f"# Instance {instance!r} was stopped (--stop-after). To permanently delete it:", flush=True)
    else:
        print(f"# Stop billing (keeps {remote_base}):", flush=True)
        print(f"  {_fmt_cmd(brev_stop_cmd(instance))}", flush=True)
        print("# Or permanently delete the instance and all its disks:", flush=True)
    print(f"  {_fmt_cmd(brev_delete_cmd(instance))}", flush=True)


def _finalize_instance(
    args: argparse.Namespace,
    *,
    instance_exists: bool,
    body_failed: bool,
) -> None:
    """Stop instance on --stop-after (including on failure) and print teardown commands if instance exists."""
    stopped = False
    stop_exc: Exception | None = None
    if args.stop_after and instance_exists:
        if args.dry_run:
            _run_host(brev_stop_cmd(args.instance), dry_run=True, note="--stop-after requested")
        else:
            try:
                _run_host(brev_stop_cmd(args.instance), dry_run=False, note="--stop-after requested")
                stopped = True
            except Exception as exc:
                print(f"warning: failed to stop instance {args.instance!r}: {exc}", file=sys.stderr, flush=True)
                if not body_failed:
                    stop_exc = exc
    if instance_exists:
        print_teardown_commands(args.instance, remote_base=args.remote_base, stopped=stopped)
    if stop_exc is not None:
        raise stop_exc


def run_step(args: argparse.Namespace) -> None:
    step = args.command
    paths = remote_paths(args.remote_base)
    data_hash = source_hash(REPO)
    out_dir_root = resolve_out_dir(args.out_dir)
    local_step_dir = out_dir_root / step

    recipe = ""
    max_steps = 0
    tag = ""
    run_name = ""

    if step == "prep":
        run_name = f"prep-{time.strftime('%Y%m%d-%H%M%S')}"
        inner_args = ["prep", "--log-name", run_name]
        need_gpu = False
    elif step == "smoke":
        recipe = "phoneref-sft-500"
        validate_recipe(recipe)
        max_steps = args.max_steps
        tag = args.tag
        run_name = f"{recipe}-{time.strftime('%Y%m%d-%H%M%S')}{'-' + tag if tag else ''}"
        inner_args = [
            "train",
            "--recipe",
            recipe,
            "--run-name",
            run_name,
            "--step",
            "smoke",
            "--max-steps",
            str(max_steps),
            "--tag",
            tag,
        ]
        need_gpu = True
    elif step == "train":
        recipe = args.recipe
        validate_recipe(recipe)
        max_steps = args.max_steps
        tag = args.tag
        run_name = f"{recipe}-{time.strftime('%Y%m%d-%H%M%S')}{'-' + tag if tag else ''}"
        inner_args = [
            "train",
            "--recipe",
            recipe,
            "--run-name",
            run_name,
            "--step",
            "train",
            "--max-steps",
            str(max_steps),
            "--tag",
            tag,
        ]
        need_gpu = True
    elif step == "list-runs":
        run_list_runs(args, paths)
        return
    elif step == "status":
        run_status(args, paths)
        return
    elif step == "pull":
        run_pull(args, paths)
        return
    elif step == "serve":
        run_serve(args, paths)
        return
    else:
        raise SystemExit(f"unknown command: {step}")

    container_name = container_name_for_run(run_name)

    if args.dry_run:
        print(f"=== DRY RUN: brev_halo.py {step} (instance={args.instance}, image={args.halo_image}) ===", flush=True)
        hf_state = "set (forwarded via SSH stdin, never printed)" if os.environ.get("HF_TOKEN") else "unset (optional)"
        print(f"# env HF_TOKEN: {hf_state}", flush=True)
        print(f"# source hash: {data_hash} -> remote /runs/data/{data_hash}/halo/", flush=True)
        if run_name:
            print(f"# run name: {run_name} (container={container_name}) -> local {local_step_dir}/", flush=True)

    instance_exists = False
    body_failed = False
    container_launched = False

    def _mark_exists() -> None:
        nonlocal instance_exists
        instance_exists = True

    try:
        ensure_instance(args, on_instance_exists=_mark_exists)
        sync_and_prepare_host(args, paths, need_gpu=need_gpu)

        secret_names = ["HF_TOKEN"] if os.environ.get("HF_TOKEN") else []
        secret_payload = "" if args.dry_run else build_secret_stdin_payload(secret_names, os.environ)
        docker_shell = build_docker_run_shell(
            paths,
            args.halo_image,
            inner_args,
            use_gpu=need_gpu,
            secret_env_names=secret_names,
            detach=True,
            container_name=container_name,
        )
        remote_script = build_remote_env_wrapper(docker_shell, has_secrets=bool(secret_names))
        _run_host(
            ssh_cmd(args.instance, remote_script),
            dry_run=args.dry_run,
            stdin_text=secret_payload or None,
            note=f"launch detached `{step}` container ({container_name})",
        )
        container_launched = True

        run_exc: BaseException | None = None
        if args.dry_run:
            _print_cmd(
                ssh_cmd(args.instance, build_container_inspect_script(container_name)),
                note=f"poll detached container {container_name!r} until exit (reconnects on transient SSH failure)",
            )
            print(f"# inner container commands executed by `_remote {inner_args[0]}`:", flush=True)
            for c in describe_inner_commands(step, data_hash, recipe=recipe, run_name=run_name, max_steps=max_steps):
                print(f"#   {c}", flush=True)
        else:
            try:
                poll_detached_container(args.instance, container_name)
            except BaseException as exc:
                run_exc = exc

        if not args.no_pull and step in ("prep", "smoke", "train") and (args.dry_run or container_launched):
            try:
                pull_run_artifacts(
                    args.instance,
                    paths["runs"],
                    out_dir_root,
                    step,
                    data_hash,
                    run_name,
                    dry_run=args.dry_run,
                    strict_ckpt=(run_exc is None),
                )
            except Exception as pull_exc:
                if run_exc is not None:
                    print(
                        f"warning: artifact pull failed after run error ({pull_exc}); "
                        f"reattach later with: python3 scripts/brev_halo.py pull --instance {args.instance} --run {run_name}",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    raise

        if run_exc is not None:
            raise run_exc
    except BaseException:
        body_failed = True
        raise
    finally:
        _finalize_instance(args, instance_exists=instance_exists, body_failed=body_failed)


def _require_existing_instance(
    args: argparse.Namespace,
    *,
    action_desc: str,
    on_instance_exists: Callable[[], None] | None = None,
    need_rsync: bool = False,
) -> None:
    """Verify an existing running Brev instance without creating one, then run `brev refresh`."""
    instance = args.instance
    _require_local_bin(
        "brev",
        "install Brev CLI: https://docs.nvidia.com/brev/latest/cli/getting-started, then run `brev login`",
    )
    _require_local_bin("ssh", "OpenSSH client is required")
    if need_rsync:
        _require_local_bin("rsync", "rsync is required to pull artifacts")
    ls_out = _run_host(brev_ls_cmd(), dry_run=False, capture=True, note="check existing Brev instances")
    existing = next((w for w in parse_brev_ls_json(ls_out) if w.get("name") == instance), None)
    if existing is None:
        raise SystemExit(f"instance {instance!r} not found (cannot {action_desc}; run prep/smoke/train first)")
    if on_instance_exists is not None:
        on_instance_exists()
    status = str(existing.get("status") or "").upper()
    if status == "STOPPED":
        raise SystemExit(f"instance {instance!r} is STOPPED; run `brev start {instance}` first to {action_desc}")
    if status not in READY_INSTANCE_STATUSES:
        print(f"instance {instance!r} has status={status!r}; waiting for RUNNING...", flush=True)
        wait_for_instance_running(instance, timeout=args.timeout)
    _run_host(brev_refresh_cmd(), dry_run=False, note="update ~/.brev/ssh_config")


def run_list_runs(args: argparse.Namespace, paths: dict[str, str]) -> None:
    """List saved runs and adapters on an existing Brev instance without creating a new GPU."""
    instance = args.instance
    ckpt_dir = f"{paths['runs']}/ckpt"
    list_py = (
        "from pathlib import Path; "
        f"root = Path({ckpt_dir!r}); "
        "lines = [f'{p.name}: {sorted(str(a.parent.relative_to(p)) for a in p.rglob(\"adapter_model.safetensors\")) or \"no adapter\"}' "
        "for p in sorted(root.glob('*'))] if root.exists() else []; "
        "print('\\n'.join(lines) or 'no runs yet')"
    )
    remote_script = f"set -euo pipefail; python3 -c {shlex.quote(list_py)}"

    if args.dry_run:
        print(f"=== DRY RUN: brev_halo.py list-runs (instance={instance}) ===", flush=True)
        _print_cmd(brev_ls_cmd(), note="verify existing instance (does not create one)")
        _print_cmd(brev_refresh_cmd(), note="sync ~/.brev/ssh_config")
        _print_cmd(ssh_cmd(instance, remote_script), note=f"list runs under {ckpt_dir}")
        print_teardown_commands(instance, remote_base=args.remote_base, stopped=False)
        return

    instance_exists = False
    body_failed = False

    def _mark_exists() -> None:
        nonlocal instance_exists
        instance_exists = True

    try:
        _require_existing_instance(args, action_desc=f"inspect {ckpt_dir}", on_instance_exists=_mark_exists)
        _run_host(ssh_cmd(instance, remote_script), dry_run=False, note=f"list runs under {ckpt_dir}")
    except BaseException:
        body_failed = True
        raise
    finally:
        _finalize_instance(args, instance_exists=instance_exists, body_failed=body_failed)


def run_status(args: argparse.Namespace, paths: dict[str, str]) -> None:
    """Check status of a detached run container by name (or list containers), optionally reattaching with --follow."""
    instance = args.instance
    run_name = (args.run or "").strip()
    out_dir_root = resolve_out_dir(args.out_dir)

    if run_name:
        container_name = container_name_for_run(run_name)
        inspect_script = build_container_inspect_script(container_name, tail=args.tail)
    else:
        container_name = ""
        inspect_script = (
            'set -euo pipefail; DOCKER="docker"; if ! $DOCKER info >/dev/null 2>&1; then DOCKER="sudo docker"; fi; '
            "$DOCKER ps -a --format 'table {{.Names}}\\t{{.Status}}\\t{{.Image}}'"
        )

    if args.dry_run:
        print(f"=== DRY RUN: brev_halo.py status (instance={instance}, run={run_name or '<all>'}) ===", flush=True)
        _print_cmd(brev_ls_cmd(), note="verify existing instance (does not create one)")
        _print_cmd(brev_refresh_cmd(), note="sync ~/.brev/ssh_config")
        _print_cmd(ssh_cmd(instance, inspect_script), note="inspect detached container state and logs")
        if run_name and args.follow and not args.no_pull:
            pull_run_artifacts(
                instance,
                paths["runs"],
                out_dir_root,
                "auto",
                source_hash(REPO),
                run_name,
                dry_run=True,
            )
        _finalize_instance(args, instance_exists=True, body_failed=False)
        return

    instance_exists = False
    body_failed = False

    def _mark_exists() -> None:
        nonlocal instance_exists
        instance_exists = True

    try:
        _require_existing_instance(
            args,
            action_desc="check run status",
            on_instance_exists=_mark_exists,
            need_rsync=bool(run_name and args.follow and not args.no_pull),
        )
        if not run_name:
            _run_host(ssh_cmd(instance, inspect_script), dry_run=False, note="list remote containers")
        elif args.follow:
            run_exc: BaseException | None = None
            try:
                poll_detached_container(instance, container_name)
            except BaseException as exc:
                run_exc = exc
            if not args.no_pull:
                try:
                    pull_run_artifacts(
                        instance,
                        paths["runs"],
                        out_dir_root,
                        "auto",
                        source_hash(REPO),
                        run_name,
                        dry_run=False,
                        strict_ckpt=(run_exc is None),
                    )
                except Exception as pull_exc:
                    if run_exc is not None:
                        print(f"warning: artifact pull failed after poll error ({pull_exc})", file=sys.stderr, flush=True)
                    else:
                        raise
            if run_exc is not None:
                raise run_exc
        else:
            out = _run_host(
                ssh_cmd(instance, inspect_script),
                dry_run=False,
                capture=True,
                note=f"inspect remote container {container_name!r}",
            )
            status, exit_code, tail_lines = parse_container_inspect_output(out)
            print(f"run={run_name} container={container_name} status={status} exit_code={exit_code}", flush=True)
            if tail_lines:
                print("\n".join(tail_lines), flush=True)
    except BaseException:
        body_failed = True
        raise
    finally:
        _finalize_instance(args, instance_exists=instance_exists, body_failed=body_failed)


def run_pull(args: argparse.Namespace, paths: dict[str, str]) -> None:
    """Pull metadata, manifests, logs, and checkpoints for a run by name from an existing Brev instance."""
    instance = args.instance
    run_name = args.run.strip()
    out_dir_root = resolve_out_dir(args.out_dir)

    if args.dry_run:
        print(f"=== DRY RUN: brev_halo.py pull (instance={instance}, run={run_name}, step={args.step}) ===", flush=True)
        _print_cmd(brev_ls_cmd(), note="verify existing instance (does not create one)")
        _print_cmd(brev_refresh_cmd(), note="sync ~/.brev/ssh_config")
        pull_run_artifacts(
            instance,
            paths["runs"],
            out_dir_root,
            args.step,
            source_hash(REPO),
            run_name,
            dry_run=True,
        )
        _finalize_instance(args, instance_exists=True, body_failed=False)
        return

    instance_exists = False
    body_failed = False

    def _mark_exists() -> None:
        nonlocal instance_exists
        instance_exists = True

    try:
        _require_existing_instance(
            args,
            action_desc=f"pull run {run_name!r}",
            on_instance_exists=_mark_exists,
            need_rsync=True,
        )
        pull_run_artifacts(
            instance,
            paths["runs"],
            out_dir_root,
            args.step,
            source_hash(REPO),
            run_name,
            dry_run=False,
            strict_ckpt=True,
        )
    except BaseException:
        body_failed = True
        raise
    finally:
        _finalize_instance(args, instance_exists=instance_exists, body_failed=body_failed)


def build_serve_ready_check_script(container_name: str, remote_port: int) -> str:
    """Build remote shell snippet checking serve container state and `/v1/models` readiness.

    Reads PHONEREF_SERVE_TOKEN from the remote shell env (populated over SSH stdin) so the
    bearer token never appears in argv or process listings.
    """
    q = shlex.quote(container_name)
    probe_py = (
        "import os, urllib.request, urllib.error\n"
        f"url = 'http://127.0.0.1:{int(remote_port)}/v1/models'\n"
        "req = urllib.request.Request(\n"
        "    url, headers={'Authorization': 'Bearer ' + os.environ.get('PHONEREF_SERVE_TOKEN', '')}\n"
        ")\n"
        "try:\n"
        "    with urllib.request.urlopen(req, timeout=5) as r:\n"
        "        print('READY:' + str(r.status) + ' ' + r.read(200).decode('utf-8', 'replace'))\n"
        "except urllib.error.HTTPError as e:\n"
        "    print('HTTP_ERROR:' + str(e.code))\n"
        "except Exception as e:\n"
        "    print('LOADING:' + type(e).__name__ + ': ' + str(e))\n"
    )
    return (
        'DOCKER="docker"; if ! $DOCKER info >/dev/null 2>&1; then DOCKER="sudo docker"; fi; '
        f'STATE=$($DOCKER inspect --format "{{{{.State.Status}}}} {{{{.State.ExitCode}}}}" {q} 2>/dev/null || echo "missing -1"); '
        'echo "STATE:$STATE"; '
        f'if [ "${{STATE%% *}}" = "running" ]; then python3 -c {shlex.quote(probe_py)} < /dev/null; fi'
    )


def wait_for_serve_ready(
    instance: str,
    remote_port: int,
    *,
    container_name: str = SERVE_CONTAINER_NAME,
    secret_payload: str | None = None,
    timeout: float = DEFAULT_CREATE_TIMEOUT,
    poll_interval: float = DEFAULT_SERVE_POLL_INTERVAL,
    max_ssh_failures: int = DEFAULT_MAX_SSH_FAILURES,
) -> None:
    """Poll serve container state and remote `/v1/models` until ready; print docker logs and abort if exited."""
    check_shell = build_serve_ready_check_script(container_name, remote_port)
    remote_script = build_remote_env_wrapper(check_shell, has_secrets=bool(secret_payload))
    deadline = time.monotonic() + max(0.0, float(timeout))
    consecutive_ssh_failures = 0

    while True:
        try:
            out = _run_host(
                ssh_cmd(instance, remote_script),
                dry_run=False,
                capture=True,
                stdin_text=secret_payload or None,
                note=f"poll serve container {container_name!r} and /v1/models",
            )
            consecutive_ssh_failures = 0
        except subprocess.CalledProcessError as exc:
            consecutive_ssh_failures += 1
            print(
                f"warning: transient SSH error polling serve readiness "
                f"({consecutive_ssh_failures}/{max_ssh_failures}): {exc}",
                file=sys.stderr,
                flush=True,
            )
            remaining = deadline - time.monotonic()
            if consecutive_ssh_failures >= max_ssh_failures or remaining <= 0:
                raise ConnectionError(
                    f"lost SSH connection while waiting for serve container {container_name!r} to become ready"
                ) from exc
            time.sleep(min(poll_interval, remaining))
            continue

        status, exit_code, rest_lines = parse_container_inspect_output(out)
        if status not in ("running", "created", "restarting"):
            logs = fetch_remote_container_logs(instance, container_name, tail=200)
            if logs.strip():
                print(f"--- docker logs ({container_name}) ---\n{logs}", file=sys.stderr, flush=True)
            raise RuntimeError(
                f"serve container {container_name!r} exited before becoming ready "
                f"(status={status!r}, exit_code={exit_code})"
            )

        ready_line = next((ln for ln in rest_lines if ln.startswith("READY:")), None)
        if ready_line is not None:
            print(f"serve endpoint ready on remote 127.0.0.1:{remote_port}/v1/models ({ready_line})", flush=True)
            return

        http_err_line = next((ln for ln in rest_lines if ln.startswith("HTTP_ERROR:")), None)
        if http_err_line is not None:
            code_str = http_err_line[len("HTTP_ERROR:") :].strip()
            if code_str in ("401", "403"):
                logs = fetch_remote_container_logs(instance, container_name, tail=200)
                if logs.strip():
                    print(f"--- docker logs ({container_name}) ---\n{logs}", file=sys.stderr, flush=True)
                raise RuntimeError(
                    f"serve /v1/models returned HTTP {code_str} (check PHONEREF_SERVE_TOKEN)"
                )

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            logs = fetch_remote_container_logs(instance, container_name, tail=200)
            if logs.strip():
                print(f"--- docker logs ({container_name}) ---\n{logs}", file=sys.stderr, flush=True)
            raise TimeoutError(
                f"timed out after {timeout:.0f}s waiting for serve container {container_name!r} "
                f"/v1/models on port {remote_port}"
            )
        detail = rest_lines[-1] if rest_lines else f"status={status}"
        print(f"waiting for serve container {container_name!r} ({detail})...", flush=True)
        time.sleep(min(poll_interval, remaining))


def run_serve(args: argparse.Namespace, paths: dict[str, str]) -> None:
    """Start scripts/hf_openai_server.py on the Brev instance and port-forward to localhost."""
    adapter = args.adapter or os.environ.get("PHONEREF_ADAPTER", "")
    token = os.environ.get("PHONEREF_SERVE_TOKEN", "")
    if not args.dry_run and len(token) < 16:
        raise SystemExit(
            "PHONEREF_SERVE_TOKEN (16+ chars) must be set in your environment before `serve` "
            "(matching scripts/hf_openai_server.py)"
        )

    if args.dry_run:
        print(f"=== DRY RUN: brev_halo.py serve (instance={args.instance}, image={args.halo_image}) ===", flush=True)
        tok_state = "set (forwarded via SSH stdin, never printed)" if len(token) >= 16 else "MISSING (must export 16+ char PHONEREF_SERVE_TOKEN before live run)"
        print(f"# env PHONEREF_SERVE_TOKEN: {tok_state}", flush=True)
        print(f"# adapter: {adapter or '(none — serving base only)'}", flush=True)

    instance_exists = False
    body_failed = False

    def _mark_exists() -> None:
        nonlocal instance_exists
        instance_exists = True

    try:
        ensure_instance(args, on_instance_exists=_mark_exists)
        sync_and_prepare_host(args, paths, need_gpu=True)

        # Remove any stale server container before starting a fresh one.
        cleanup_cmd = (
            'set -euo pipefail; DOCKER="docker"; if ! $DOCKER info >/dev/null 2>&1; then DOCKER="sudo docker"; fi; '
            f"$DOCKER rm -f {shlex.quote(SERVE_CONTAINER_NAME)} >/dev/null 2>&1 || true"
        )
        _run_host(ssh_cmd(args.instance, cleanup_cmd), dry_run=args.dry_run, note="clear any previous serve container")

        secret_names = ["PHONEREF_SERVE_TOKEN"]
        if os.environ.get("HF_TOKEN"):
            secret_names.append("HF_TOKEN")
        secret_payload = "" if args.dry_run else build_secret_stdin_payload(secret_names, os.environ)
        serve_probe_payload = "" if args.dry_run else build_secret_stdin_payload(["PHONEREF_SERVE_TOKEN"], os.environ)
        extra_env = {"PHONEREF_ADAPTER": adapter} if adapter else {}

        docker_shell = build_docker_run_shell(
            paths,
            args.halo_image,
            ["serve", "--port", str(args.remote_port)],
            use_gpu=True,
            secret_env_names=secret_names,
            extra_env=extra_env,
            detach=True,
            container_name=SERVE_CONTAINER_NAME,
            publish_port=args.remote_port,
        )
        remote_script = build_remote_env_wrapper(docker_shell, has_secrets=True)
        _run_host(
            ssh_cmd(args.instance, remote_script),
            dry_run=args.dry_run,
            stdin_text=secret_payload or None,
            note="start hf_openai_server.py in detached Halo container",
        )

        if args.dry_run:
            check_shell = build_serve_ready_check_script(SERVE_CONTAINER_NAME, args.remote_port)
            _print_cmd(
                ssh_cmd(args.instance, build_remote_env_wrapper(check_shell, has_secrets=True)),
                note="poll serve container & /v1/models until ready (prints docker logs and aborts if exited)",
            )
            print("# inner container command:", flush=True)
            for c in describe_inner_commands("serve", source_hash(REPO), remote_port=args.remote_port):
                print(f"#   {c}", flush=True)

        model_flag = "sft" if adapter else "base"
        pf_cmd = brev_port_forward_cmd(args.instance, args.port, args.remote_port)
        if args.dry_run:
            print(
                f"\n# Once port-forward is active, score locally against http://127.0.0.1:{args.port}/v1:\n"
                f"#   PHONEREF_SERVE_TOKEN=\"$(cat ~/.config/phoneref/serve_token)\" python3 -m phoneref.cli eval "
                f"--policy openai --base-url http://127.0.0.1:{args.port}/v1 --model {model_flag} "
                f"--api-key-env PHONEREF_SERVE_TOKEN --eval-count 50 --out eval/{model_flag}.json\n"
                f"# Alternative SSH tunnel (https://docs.nvidia.com/brev/latest/cli/connectivity):\n"
                f"#   ssh -N -L {args.port}:127.0.0.1:{args.remote_port} {shlex.quote(args.instance)}\n",
                flush=True,
            )
            _print_cmd(pf_cmd, note="forward remote server port to localhost (Ctrl-C to stop)")
        else:
            try:
                wait_for_serve_ready(
                    args.instance,
                    args.remote_port,
                    container_name=SERVE_CONTAINER_NAME,
                    secret_payload=serve_probe_payload or None,
                    timeout=args.timeout,
                )
                print(
                    f"\n# Once port-forward is active, score locally against http://127.0.0.1:{args.port}/v1:\n"
                    f"#   PHONEREF_SERVE_TOKEN=\"$(cat ~/.config/phoneref/serve_token)\" python3 -m phoneref.cli eval "
                    f"--policy openai --base-url http://127.0.0.1:{args.port}/v1 --model {model_flag} "
                    f"--api-key-env PHONEREF_SERVE_TOKEN --eval-count 50 --out eval/{model_flag}.json\n"
                    f"# Alternative SSH tunnel (https://docs.nvidia.com/brev/latest/cli/connectivity):\n"
                    f"#   ssh -N -L {args.port}:127.0.0.1:{args.remote_port} {shlex.quote(args.instance)}\n",
                    flush=True,
                )
                _run_host(pf_cmd, dry_run=False, note="port-forward eval endpoint (Ctrl-C to stop)")
            except KeyboardInterrupt:
                print("\nserve interrupted; stopping remote serve container...", flush=True)
            finally:
                try:
                    _run_host(ssh_cmd(args.instance, cleanup_cmd), dry_run=False, note="stop remote serve container")
                except Exception as exc:
                    print(f"warning: failed to stop remote serve container: {exc}", file=sys.stderr, flush=True)
    except BaseException:
        body_failed = True
        raise
    finally:
        _finalize_instance(args, instance_exists=instance_exists, body_failed=body_failed)


# ---------------------------------------------------------------------------
# Container-side worker (`_remote`): exact parity with scripts/modal_halo.py
# ---------------------------------------------------------------------------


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
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            shell=isinstance(cmd, str),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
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
    found = subprocess.run(
        "find / -path /proc -prune -o -path '*/scripts/training/sft.py' -print -quit",
        shell=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not found:
        raise RuntimeError("scripts/training/sft.py not found in the Halo image")
    return str(Path(found).parents[2])


def _prepare_data(halo_root: str, src_root: Path, runs_root: Path = Path("/runs"), log: Path | None = None) -> Path:
    """Generate (seed 42) and export full, 500-row, and mix Halo datasets, matching scripts/modal_halo.py."""
    out = runs_root / "data" / source_hash(src_root)
    raw, halo = out / "raw", out / "halo"
    print(f"dataset dir {halo}", flush=True)
    if not (halo / "manifest-mix.json").exists():
        _sh([sys.executable, "-m", "phoneref.cli", "generate", "--out", str(raw), "--seed", str(DEFAULT_SEED)], log=log)
        _sh(
            [
                sys.executable,
                "-m",
                "phoneref.cli",
                "export-halo",
                "--train",
                str(raw / "train_sft.jsonl"),
                "--eval",
                str(raw / "eval_sft.jsonl"),
                "--out",
                str(halo / "full"),
            ],
            log=log,
        )
        _sh(
            [
                sys.executable,
                "-m",
                "phoneref.cli",
                "export-halo",
                "--train",
                str(raw / "train_sft.jsonl"),
                "--out",
                str(halo / "500"),
                "--limit",
                "500",
            ],
            log=log,
        )
        (halo / "train.jsonl").write_bytes((halo / "full/train.jsonl").read_bytes())
        (halo / "eval.jsonl").write_bytes((halo / "full/eval.jsonl").read_bytes())
        (halo / "train-500.jsonl").write_bytes((halo / "500/train.jsonl").read_bytes())
        _sh(
            [
                sys.executable,
                "-m",
                "phoneref.cli",
                "glaive-slice",
                "--out",
                str(raw / "glaive_slice.jsonl"),
                "--n",
                "400",
                "--cache",
                str(runs_root / "bench-cache"),
            ],
            log=log,
        )
        _sh(
            [
                sys.executable,
                "-m",
                "phoneref.cli",
                "export-halo",
                "--train",
                str(raw / "train_sft.jsonl"),
                "--out",
                str(halo / "mix"),
                "--extra-rows",
                str(raw / "glaive_slice.jsonl"),
            ],
            log=log,
        )
        (halo / "train-mix.jsonl").write_bytes((halo / "mix/train.jsonl").read_bytes())
        (halo / "glaive-slice.manifest.json").write_bytes((raw / "glaive_slice.manifest.json").read_bytes())
        (halo / "manifest-full.json").write_bytes((halo / "full/manifest.json").read_bytes())
        (halo / "manifest-500.json").write_bytes((halo / "500/manifest.json").read_bytes())
        (halo / "manifest-mix.json").write_bytes((halo / "mix/manifest.json").read_bytes())  # cache sentinel: last
    link = Path(halo_root, "data/phoneref")
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(halo)
    return halo


def _write_run_meta(
    runs_root: Path,
    run_name: str,
    *,
    step: str,
    data_hash: str,
    halo_dir: Path,
    log_path: Path,
    ckpt_dir: Path | None = None,
    recipe: str = "",
    image: str = "",
) -> Path:
    """Write `/runs/logs/<run>.meta.json` so the host pulls using the container's actual hash and paths."""
    meta_path = runs_root / "logs" / f"{run_name}.meta.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_name": run_name,
        "step": step,
        "data_hash": data_hash,
        "data_rel": f"data/{data_hash}/halo",
        "log_rel": f"logs/{run_name}.log",
        "ckpt_rel": f"ckpt/{run_name}" if ckpt_dir is not None else "",
        "halo_dir": str(halo_dir),
        "log_path": str(log_path),
        "ckpt_dir": str(ckpt_dir) if ckpt_dir is not None else "",
        "recipe": recipe,
        "image": image,
    }
    meta_path.write_text(json.dumps(payload, indent=2) + "\n")
    return meta_path


def _remote_main(args: argparse.Namespace) -> None:
    src_root = Path(os.environ.get("PHONEREF_SRC", SRC_IN_CONTAINER))
    runs_root = Path(os.environ.get("PHONEREF_RUNS", "/runs"))
    sub = args.remote_command

    if sub == "prep":
        halo_root = _halo_root()
        image = os.environ.get("HALO_IMAGE", HALO_IMAGE)
        data_hash = source_hash(src_root)
        halo_dir = runs_root / "data" / data_hash / "halo"
        log = runs_root / "logs" / f"{args.log_name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(f"# image {image}\n# halo root {halo_root}\n")
        _write_run_meta(
            runs_root,
            args.log_name,
            step="prep",
            data_hash=data_hash,
            halo_dir=halo_dir,
            log_path=log,
            image=image,
        )
        halo = _prepare_data(halo_root, src_root, runs_root=runs_root, log=log)
        _sh(
            [
                sys.executable,
                str(src_root / "scripts/check_sft_render.py"),
                "--data",
                str(halo / "train.jsonl"),
                "--tokenizer",
                MODEL_ID,
                "--max-length",
                "8192",
            ],
            log=log,
        )
        _sh(
            [
                sys.executable,
                str(src_root / "scripts/check_sft_render.py"),
                "--data",
                str(halo / "train-mix.jsonl"),
                "--tokenizer",
                MODEL_ID,
                "--max-length",
                "8192",
            ],
            log=log,
        )
        _sh(
            [
                sys.executable,
                str(src_root / "scripts/check_sft_render.py"),
                "--data",
                str(halo / "eval.jsonl"),
                "--tokenizer",
                MODEL_ID,
                "--max-length",
                "8192",
                "--parity-rows",
                "0",
            ],
            log=log,
        )
        print((halo / "manifest-full.json").read_text(), flush=True)
        return

    if sub == "train":
        halo_root = _halo_root()
        name = args.run_name
        out = runs_root / "ckpt" / name
        log = runs_root / "logs" / f"{name}.log"
        image = os.environ.get("HALO_IMAGE", HALO_IMAGE)
        data_hash = source_hash(src_root)
        halo_dir = runs_root / "data" / data_hash / "halo"
        step_label = getattr(args, "step", "") or ("smoke" if args.tag == "smoke" else "train")
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(f"# image {image}\n# halo root {halo_root}\n# run {name}\n")
        _write_run_meta(
            runs_root,
            name,
            step=step_label,
            data_hash=data_hash,
            halo_dir=halo_dir,
            log_path=log,
            ckpt_dir=out,
            recipe=args.recipe,
            image=image,
        )
        _prepare_data(halo_root, src_root, runs_root=runs_root, log=log)
        cmd = [
            sys.executable,
            "scripts/training/sft.py",
            str(src_root / "recipes" / f"{args.recipe}.yaml"),
            f"--output_dir={out}",
            "--report_to=none",
        ]
        if args.max_steps:
            cmd += [f"--max_steps={args.max_steps}", f"--save_steps={args.max_steps}", "--eval_strategy=no"]
        env_line = "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
        data_dir = Path(halo_root, "data/phoneref").resolve()
        with log.open("a") as fh:
            fh.write(f"# data {data_dir}\n# {env_line} {' '.join(cmd)}\n")
        _sh(cmd, log=log, cwd=halo_root)
        adapters = sorted(str(p.relative_to(out)) for p in out.rglob("adapter_model.safetensors"))
        print(f"run {name}: adapters {adapters}", flush=True)
        if not adapters:
            raise RuntimeError(f"no adapter_model.safetensors under {out}")
        return

    if sub == "serve":
        os.execv(
            sys.executable,
            [
                sys.executable,
                str(src_root / "scripts/hf_openai_server.py"),
                "--model",
                MODEL_ID,
                "--adapter-root",
                str(runs_root / "ckpt"),
                "--port",
                str(args.port),
            ],
        )

    if sub == "list-runs":
        ckpt_root = runs_root / "ckpt"
        lines = []
        if ckpt_root.exists():
            for p in sorted(ckpt_root.glob("*")):
                ads = sorted(str(a.parent.relative_to(p)) for a in p.rglob("adapter_model.safetensors"))
                lines.append(f"{p.name}: {ads or 'no adapter'}")
        print("\n".join(lines) or "no runs yet", flush=True)
        return

    raise SystemExit(f"unknown _remote command: {sub}")


# ---------------------------------------------------------------------------
# CLI argument parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--instance", default=DEFAULT_INSTANCE, help=f"Brev instance name (default: {DEFAULT_INSTANCE})")
    common.add_argument(
        "--gpu",
        default=DEFAULT_GPUS,
        help=f"Comma-separated GPU preference order for 1x GPU discovery (default: {DEFAULT_GPUS})",
    )
    common.add_argument(
        "--instance-type",
        default="",
        help="Explicit Brev instance type (or comma-separated fallback chain) for `brev create --type`; skips `brev search`",
    )
    common.add_argument(
        "--min-vram",
        type=int,
        default=DEFAULT_MIN_VRAM_GB,
        help=f"Minimum VRAM per GPU in GB for `brev search` (default: {DEFAULT_MIN_VRAM_GB})",
    )
    common.add_argument(
        "--min-disk",
        type=int,
        default=DEFAULT_MIN_DISK_GB,
        help=f"Minimum disk size in GB for `brev search` (default: {DEFAULT_MIN_DISK_GB})",
    )
    common.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_CREATE_TIMEOUT,
        help=f"Timeout in seconds for `brev create --timeout` (default: {DEFAULT_CREATE_TIMEOUT})",
    )
    common.add_argument(
        "--remote-base",
        default=DEFAULT_REMOTE_BASE,
        help=f"Persistent base directory on the Brev VM (default: {DEFAULT_REMOTE_BASE})",
    )
    common.add_argument("--halo-image", default=HALO_IMAGE, help=f"Halo Docker image (default: {HALO_IMAGE})")
    common.add_argument(
        "--out-dir",
        default=None,
        help="Local root dir for pulled artifacts (default: <repo>/runs/brev)",
    )
    common.add_argument(
        "--stop-after",
        action="store_true",
        help="Run `brev stop <instance>` after pulling results (never auto-deletes)",
    )
    common.add_argument("--no-sync", action="store_true", help="Skip rsync upload of the repo")
    common.add_argument("--no-pull", action="store_true", help="Skip rsync pull of remote results")
    common.add_argument("--dry-run", action="store_true", help="Print every command without calling brev, ssh, or rsync")

    ap = argparse.ArgumentParser(
        prog="brev_halo.py",
        description="Launch phoneref Halo SFT (prep / smoke / train / serve / list-runs) on an NVIDIA Brev 1x H200.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("prep", parents=[common], help="Generate seed-42 data, export Halo JSONLs, and run render parity checks")

    p_smoke = sub.add_parser(
        "smoke",
        parents=[common],
        help="5 optimizer steps of phoneref-sft-500: proves data load, memory, and adapter save",
    )
    p_smoke.add_argument("--max-steps", type=int, default=5, help="Optimizer steps for smoke test (default: 5)")
    p_smoke.add_argument("--tag", default="smoke", help="Run name suffix tag (default: smoke)")

    p_train = sub.add_parser("train", parents=[common], help="Run a Halo SFT recipe on the Brev GPU instance")
    p_train.add_argument("--recipe", default="phoneref-sft-500", help="Recipe stem under recipes/ (default: phoneref-sft-500)")
    p_train.add_argument("--max-steps", type=int, default=0, help="Override max_steps (0 = full recipe epochs)")
    p_train.add_argument("--tag", default="", help="Optional suffix tag for the run directory")

    p_serve = sub.add_parser(
        "serve",
        parents=[common],
        help="Start scripts/hf_openai_server.py on the Brev GPU instance and port-forward to localhost",
    )
    p_serve.add_argument("--adapter", default="", help="Adapter run name under /runs/ckpt (default: $PHONEREF_ADAPTER or base)")
    p_serve.add_argument("--port", type=int, default=8000, help="Local port for `brev port-forward` (default: 8000)")
    p_serve.add_argument("--remote-port", type=int, default=8000, help="Remote server port inside container (default: 8000)")

    sub.add_parser("list-runs", parents=[common], help="List checkpoints / adapters under /runs/ckpt on the Brev instance")

    p_status = sub.add_parser(
        "status",
        parents=[common],
        help="Check status of a detached run container (or list containers); pass --follow to reattach and pull",
    )
    p_status.add_argument("--run", default="", help="Run/container name to inspect (omit to list all containers)")
    p_status.add_argument("--follow", action="store_true", help="Poll until container exits, then pull artifacts")
    p_status.add_argument("--tail", type=int, default=40, help="Number of docker log lines to show (default: 40)")

    p_pull = sub.add_parser(
        "pull",
        parents=[common],
        help="Pull metadata, manifests, logs, and checkpoints for a run by name from the Brev instance",
    )
    p_pull.add_argument("--run", required=True, help="Run name to pull (e.g. phoneref-sft-full-20261203-120000)")
    p_pull.add_argument(
        "--step",
        choices=("auto", "prep", "smoke", "train"),
        default="auto",
        help="Local output step subdirectory (default: auto from run metadata/name)",
    )

    # Internal container-side entrypoint invoked over SSH inside Halo's Docker image.
    p_rem = sub.add_parser("_remote", help=argparse.SUPPRESS)
    rsub = p_rem.add_subparsers(dest="remote_command", required=True)
    r_prep = rsub.add_parser("prep")
    r_prep.add_argument("--log-name", required=True)
    r_train = rsub.add_parser("train")
    r_train.add_argument("--recipe", required=True)
    r_train.add_argument("--run-name", required=True)
    r_train.add_argument("--step", default="train")
    r_train.add_argument("--max-steps", type=int, default=0)
    r_train.add_argument("--tag", default="")
    r_serve = rsub.add_parser("serve")
    r_serve.add_argument("--port", type=int, default=8000)
    rsub.add_parser("list-runs")

    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.command == "_remote":
        _remote_main(args)
        return
    run_step(args)


if __name__ == "__main__":
    main()
