#!/usr/bin/env python3
"""Build the SFT v3 Halo dataset locally (CPU, $0) as one versioned directory that both launchers train on.

    python scripts/build_sft_v3.py --v2-wording <v2 train-mix.jsonl or enriched_sft.jsonl> --out data/sft-v3

Steps: `phoneref generate` (v2 task stream + the 4 v3 categories, seed 42) -> reuse v2's cached GLM-5.4 wording
(scripts/apply_cached_rewording.py, no API calls) -> `phoneref glaive-slice --n 800` -> `phoneref export-halo` as the
full, 500-row and mix sets. `--template-only` skips the wording step (generator text only).

Output `<out>/halo/` holds what Halo reads from data/phoneref/:
    train.jsonl  train-mix.jsonl  train-500.jsonl  eval.jsonl
    manifest-full.json  manifest-500.json  manifest-mix.json  glaive-slice.manifest.json
    manifest-v3.json     data_version "v3" + sha256 of every file; the launchers check it before training

`scripts/modal_halo.py` trains on it with PHONEREF_DATA_VERSION=v3 PHONEREF_DATA_DIR=<out>/halo;
`scripts/hf_halo_sft.py prep --src <out>/halo` normalises it for Qwen3.5.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
DATA_VERSION = "v3"
HALO_FILES = ["train.jsonl", "train-mix.jsonl", "train-500.jsonl", "eval.jsonl"]
MANIFESTS = ["manifest-full.json", "manifest-500.json", "manifest-mix.json", "glaive-slice.manifest.json"]
MARKER = "manifest-v3.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_rows(path: Path) -> int:
    with path.open(encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def verify_v3_dir(halo: Path) -> dict[str, Any]:
    """Return the v3 manifest after checking every listed file's sha256; raise ValueError on any mismatch."""
    marker = halo / MARKER
    if not marker.exists():
        raise ValueError(f"{halo} has no {MARKER}: not a scripts/build_sft_v3.py output")
    man = json.loads(marker.read_text())
    if man.get("data_version") != DATA_VERSION:
        raise ValueError(f"{marker}: data_version {man.get('data_version')!r}, want {DATA_VERSION!r}")
    for name, info in man.get("files", {}).items():
        got = sha256(halo / name) if (halo / name).exists() else "missing"
        if got != info["sha256"]:
            raise ValueError(f"{halo / name}: sha256 {got} != manifest {info['sha256']}")
    missing = [n for n in HALO_FILES if n not in man.get("files", {})]
    if missing:
        raise ValueError(f"{marker} lists no {missing}")
    return man


def _run(cmd: list[str], log: Path) -> None:
    print("+", " ".join(cmd), flush=True)
    with log.open("a", encoding="utf-8") as fh:
        fh.write("+ " + " ".join(cmd) + "\n")
        fh.flush()
        subprocess.run(cmd, check=True, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT)


def build(out: Path, *, v2_wording: Path | None, seed: int, glaive_n: int, glaive_cache: str | None) -> dict[str, Any]:
    raw, halo = out / "raw", out / "halo"
    if halo.exists():
        if any(halo.iterdir()) and not (halo / MARKER).exists():
            raise SystemExit(f"refusing to overwrite {halo}: not a previous v3 build (no {MARKER})")
        shutil.rmtree(halo)
    raw.mkdir(parents=True, exist_ok=True)
    halo.mkdir(parents=True)
    log = out / "build.log"
    log.write_text("")
    py = [sys.executable, "-m", "phoneref.cli"]

    _run([*py, "generate", "--out", str(raw / "gen"), "--seed", str(seed)], log)
    train_src = raw / "gen" / "train_sft.jsonl"
    rewording: dict[str, Any] = {"source": None}
    if v2_wording is not None:
        reworded = raw / "gen" / "train_sft.reworded.jsonl"
        spec = importlib.util.spec_from_file_location("apply_cached_rewording", REPO / "scripts/apply_cached_rewording.py")
        acr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(acr)
        wording = acr.load_v2_wording(v2_wording)
        rows = [json.loads(line) for line in train_src.read_text(encoding="utf-8").splitlines() if line.strip()]
        new_rows, stats = acr.apply(rows, wording)
        reworded.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new_rows), encoding="utf-8")
        rewording = {"source": v2_wording.name, "source_sha256": sha256(v2_wording),
                     "stats": {**stats, "v2_keys": len(wording)}}
        train_src = reworded

    glaive = raw / f"glaive-{glaive_n}.jsonl"
    gl = [*py, "glaive-slice", "--out", str(glaive), "--n", str(glaive_n), "--seed", str(seed)]
    if glaive_cache:
        gl += ["--cache", glaive_cache]
    _run(gl, log)

    _run([*py, "export-halo", "--train", str(train_src), "--eval", str(raw / "gen" / "eval_sft.jsonl"),
          "--out", str(halo / "full")], log)
    _run([*py, "export-halo", "--train", str(train_src), "--out", str(halo / "500"), "--limit", "500"], log)
    _run([*py, "export-halo", "--train", str(train_src), "--out", str(halo / "mix"), "--extra-rows", str(glaive)], log)

    for dst, src in [("train.jsonl", "full/train.jsonl"), ("eval.jsonl", "full/eval.jsonl"),
                     ("train-500.jsonl", "500/train.jsonl"), ("train-mix.jsonl", "mix/train.jsonl"),
                     ("manifest-full.json", "full/manifest.json"), ("manifest-500.json", "500/manifest.json"),
                     ("manifest-mix.json", "mix/manifest.json")]:
        shutil.copy(halo / src, halo / dst)
    shutil.copy(glaive.with_suffix(".manifest.json"), halo / "glaive-slice.manifest.json")
    for sub in ("full", "500", "mix"):
        shutil.rmtree(halo / sub)

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "phoneref"], cwd=REPO,
                                capture_output=True, text=True).stdout.strip())
    manifest = {
        "data_version": DATA_VERSION,
        "seed": seed,
        "glaive_n": glaive_n,
        "generator_commit": commit,
        "generator_dirty": dirty,
        "rewording": rewording,
        "files": {n: {"rows": count_rows(halo / n), "sha256": sha256(halo / n)} for n in HALO_FILES},
        "manifests": {n: sha256(halo / n) for n in MANIFESTS},
    }
    (halo / MARKER).write_text(json.dumps(manifest, indent=2) + "\n")  # written last: marks a complete build
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO / "data" / "sft-v3")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--v2-wording", type=Path, help="v2 rows with GLM-5.4-reworded user turns")
    src.add_argument("--template-only", action="store_true", help="keep the generator's own instructions")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--glaive-n", type=int, default=800)
    ap.add_argument("--glaive-cache", default=None)
    a = ap.parse_args(argv)
    man = build(a.out, v2_wording=a.v2_wording, seed=a.seed, glaive_n=a.glaive_n, glaive_cache=a.glaive_cache)
    print(json.dumps({k: man[k] for k in ("data_version", "glaive_n", "generator_commit", "generator_dirty", "files")},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
