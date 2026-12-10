#!/usr/bin/env python3
"""Surgically merge a BF16 attention LoRA into the Inkling-2-Mini NVFP4 checkpoint.

The v2 SFT adapter only touches five BF16 attention projections per layer
(q/k/v/o and relative_position_bias, r=16). Everything else in the base
checkpoint (NVFP4/MXFP8 experts, their scales/amax tensors, DSpark/MTP weights,
vision tower, norms, embeddings) must stay byte-identical so vLLM loads the
result with its fused NVFP4 kernels and no LoRA overhead.

Because a merged BF16 tensor has exactly the same dtype and shape as the base
tensor, the safetensors layout never changes: each shard is copied byte-for-byte
(streaming, 16 MiB chunks) and only the data ranges of the merged tensors are
overwritten in place. No torch/transformers, and RAM stays at one tensor
(<= 14 MB) plus the LoRA factors (15 MB).

Key mapping (verified against the real checkpoint + adapter, 2026-12-06):

    LoRA  base_model.model.model.language_model.layers.N.self_attn.<m>.linear.lora_{A,B}.weight
    base  model.llm.layers.N.attn.<w>.weight

    q_proj                 -> wq_du  [3072, 2304]
    k_proj                 -> wk_dv  [1024, 2304]
    v_proj                 -> wv_dv  [1024, 2304]
    o_proj                 -> wo_ud  [2304, 3072]
    relative_position_bias -> wr_du  [ 384, 2304]   (LoRA B is [384, r])

``attn.rel_logits_proj.proj`` is [16, 1024] (a different, un-adapted tensor), so
it is NOT the target of relative_position_bias; the shape check in this script
would reject that mapping anyway.

Math: W' = W + (lora_alpha / r) * (B @ A), accumulated in float32 and rounded
once to bfloat16 (round-to-nearest-even). Requires numpy.

Usage:
    python scripts/merge_inkling_nvfp4.py --base DIR --adapter DIR --out DIR [--scale-mult X] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import struct
import sys
from pathlib import Path
from typing import Any

_COPY_CHUNK = 16 * 1024 * 1024

# LoRA module name -> base attention tensor name (verified against the real
# model.safetensors.index.json; see module docstring).
MODULE_MAP = {
    "q_proj": "wq_du",
    "k_proj": "wk_dv",
    "v_proj": "wv_dv",
    "o_proj": "wo_ud",
    "relative_position_bias": "wr_du",
}

_LORA_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?model\.language_model\.layers\.(?P<layer>\d+)\.self_attn\."
    r"(?P<mod>[A-Za-z_]+)\.(?:linear\.)?lora_(?P<ab>[AB])(?:\.default)?\.weight$"
)

_DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4}


class MergeError(RuntimeError):
    """Raised for any mapping / validation failure (never silently skipped)."""


# ----------------------------------------------------------- safetensors I/O

def read_header(path: Path) -> tuple[dict[str, Any], int]:
    """Return (header dict, data_start offset) for a safetensors file."""
    with open(path, "rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        if n > 100 * 1024 * 1024:
            raise MergeError(f"{path}: implausible safetensors header size {n}")
        header = json.loads(fh.read(n))
    return header, 8 + n


def _tensor_span(header: dict[str, Any], name: str, data_start: int) -> tuple[int, int]:
    a, b = header[name]["data_offsets"]
    return data_start + a, data_start + b


def _np():
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise MergeError("numpy is required (pip install numpy)") from exc
    return np


def bf16_to_f32(raw: bytes, shape: list[int]):
    np = _np()
    u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_bytes(arr) -> bytes:
    """float32 -> bfloat16 bytes, round-to-nearest-even (NaN preserved)."""
    np = _np()
    a = np.ascontiguousarray(arr, dtype=np.float32)
    bits = a.view(np.uint32)
    rounded = ((bits + np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))) >> 16).astype(np.uint16)
    rounded = np.where(np.isnan(a), np.uint16(0x7FC0), rounded).astype(np.uint16)
    return rounded.astype("<u2").tobytes()


def _load_as_f32(raw: bytes, dtype: str, shape: list[int]):
    np = _np()
    if dtype == "BF16":
        return bf16_to_f32(raw, shape)
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).astype(np.float32)
    raise MergeError(f"unsupported LoRA dtype {dtype}")


def load_lora_tensors(path: Path) -> dict[str, tuple[str, list[int], bytes]]:
    header, start = read_header(path)
    out: dict[str, tuple[str, list[int], bytes]] = {}
    with open(path, "rb") as fh:
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            a, b = meta["data_offsets"]
            fh.seek(start + a)
            out[name] = (meta["dtype"], list(meta["shape"]), fh.read(b - a))
    return out


# --------------------------------------------------------------- adapter cfg

def load_adapter_config(adapter_dir: Path) -> dict[str, Any]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    problems = []
    if cfg.get("peft_type", "LORA") != "LORA":
        problems.append(f"peft_type={cfg.get('peft_type')}")
    for flag in ("use_dora", "lora_bias", "fan_in_fan_out"):
        if cfg.get(flag):
            problems.append(f"{flag}=true is not supported")
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        problems.append("rank_pattern/alpha_pattern are not supported")
    if problems:
        raise MergeError("unsupported adapter_config: " + "; ".join(problems))
    scale = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r
    return {"r": r, "alpha": alpha, "scale": scale, "raw": cfg}


# ------------------------------------------------------------------ mapping

def map_lora_key(key: str) -> tuple[int, str, str, str]:
    """Return (layer, base_tensor_name, 'A'|'B', module) or raise MergeError."""
    m = _LORA_KEY_RE.match(key)
    if not m:
        raise MergeError(f"unmapped LoRA key (unknown pattern): {key}")
    mod = m.group("mod")
    if mod not in MODULE_MAP:
        raise MergeError(f"unmapped LoRA module {mod!r} in key: {key}")
    layer = int(m.group("layer"))
    base = f"model.llm.layers.{layer}.attn.{MODULE_MAP[mod]}.weight"
    return layer, base, m.group("ab"), mod


def build_plan(
    lora_headers: dict[str, dict[str, Any]],
    base_weight_map: dict[str, str],
    base_headers: dict[str, dict[str, Any]],
    r: int,
) -> list[dict[str, Any]]:
    """Validate every LoRA key and return one plan entry per merged base tensor.

    ``base_headers`` maps shard filename -> header; a shard missing from it
    (dry-run without downloaded weights) skips only the dtype/shape check.
    """
    pairs: dict[str, dict[str, str]] = {}
    for key in sorted(k for k in lora_headers if k != "__metadata__"):
        _layer, base, ab, mod = map_lora_key(key)
        if base not in base_weight_map:
            raise MergeError(f"LoRA key {key} maps to {base}, which is not in the base index")
        slot = pairs.setdefault(base, {"mod": mod})
        if ab in slot:
            raise MergeError(f"duplicate LoRA {ab} for {base}")
        slot[ab] = key
    plan = []
    for base, slot in sorted(pairs.items(), key=lambda kv: _natural(kv[0])):
        if "A" not in slot or "B" not in slot:
            raise MergeError(f"{base}: LoRA pair incomplete (have {sorted(k for k in slot if k in 'AB')})")
        a_shape = list(lora_headers[slot["A"]]["shape"])
        b_shape = list(lora_headers[slot["B"]]["shape"])
        if len(a_shape) != 2 or len(b_shape) != 2 or a_shape[0] != r or b_shape[1] != r:
            raise MergeError(f"{base}: LoRA shapes A{a_shape} B{b_shape} do not match r={r}")
        out_dim, in_dim = b_shape[0], a_shape[1]
        shard = base_weight_map[base]
        if shard in base_headers:
            meta = base_headers[shard].get(base)
            if meta is None:
                raise MergeError(f"{base} listed in index but missing from shard {shard}")
            if meta["dtype"] != "BF16":
                raise MergeError(f"{base}: base dtype {meta['dtype']} is not BF16 (refusing to merge into a quantized tensor)")
            if list(meta["shape"]) != [out_dim, in_dim]:
                raise MergeError(
                    f"{base}: base shape {meta['shape']} != LoRA delta shape [{out_dim}, {in_dim}] "
                    f"(module {slot['mod']})"
                )
        plan.append(
            {
                "base": base,
                "shard": shard,
                "module": slot["mod"],
                "lora_A": slot["A"],
                "lora_B": slot["B"],
                "shape": [out_dim, in_dim],
            }
        )
    return plan


def _natural(s: str) -> list[Any]:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


# -------------------------------------------------------------------- merge

def _copy_file(src: Path, dst: Path) -> None:
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        while True:
            chunk = fi.read(_COPY_CHUNK)
            if not chunk:
                break
            fo.write(chunk)
    shutil.copystat(src, dst)


def merge(base_dir: Path, adapter_dir: Path, out_dir: Path | None = None, *, dry_run: bool = False,
          log=print, scale_mult: float = 1.0, in_place: bool = False) -> dict[str, Any]:
    if not (isinstance(scale_mult, (int, float)) and math.isfinite(scale_mult) and scale_mult > 0):
        raise MergeError(f"--scale-mult must be a finite number > 0, got {scale_mult!r}")
    scale_mult = float(scale_mult)
    base_dir, adapter_dir = Path(base_dir), Path(adapter_dir)
    if in_place:
        if out_dir is None:
            out_dir = base_dir
        else:
            out_dir = Path(out_dir)
            if out_dir.resolve() != base_dir.resolve():
                raise MergeError("--in-place requires --out to be omitted or equal to --base")
    else:
        if out_dir is None:
            raise MergeError("--out is required unless --in-place is set")
        out_dir = Path(out_dir)
        if out_dir.resolve() == base_dir.resolve():
            raise MergeError("--out must differ from --base (the base checkpoint is never modified)")
    cfg = load_adapter_config(adapter_dir)
    base_scale = cfg["scale"]
    cfg["scale"] = base_scale * scale_mult  # effective merge scale
    index_path = base_dir / "model.safetensors.index.json"
    if not index_path.exists():
        raise MergeError(f"{index_path} not found")
    index = json.loads(index_path.read_text())
    weight_map: dict[str, str] = index["weight_map"]
    adapter_file = adapter_dir / "adapter_model.safetensors"
    lora_header, _ = read_header(adapter_file)

    base_headers: dict[str, dict[str, Any]] = {}
    for shard in sorted(set(weight_map.values())):
        if (base_dir / shard).exists():
            base_headers[shard] = read_header(base_dir / shard)[0]
        elif not dry_run:
            raise MergeError(f"base shard {base_dir / shard} is missing")
        else:
            log(f"[dry-run] WARNING shard {shard} not present: dtype/shape check skipped")

    plan = build_plan(lora_header, weight_map, base_headers, cfg["r"])
    log(f"adapter r={cfg['r']} alpha={cfg['alpha']:g} base_scale={base_scale:g} scale_mult={scale_mult:g} "
        f"effective_scale={cfg['scale']:g}; "
        f"{len(plan)} base tensors to merge, {len(weight_map)} total in base")
    for p in plan:
        log(f"  {p['lora_A'].rsplit('.lora_A', 1)[0]} -> {p['base']} {p['shape']} [{p['shard']}]")
    report: dict[str, Any] = {
        "merged_tensors": len(plan),
        "scale": cfg["scale"],
        "base_scale": base_scale,
        "scale_mult": scale_mult,
        "r": cfg["r"],
        "alpha": cfg["alpha"],
        "dry_run": dry_run,
        "plan": plan,
    }
    if dry_run:
        log("[dry-run] mapping OK; nothing written")
        return report

    np = _np()
    lora = load_lora_tensors(adapter_file)
    by_shard: dict[str, list[dict[str, Any]]] = {}
    for p in plan:
        by_shard.setdefault(p["shard"], []).append(p)

    shards = set(weight_map.values())
    if in_place:
        for shard in sorted(shards):
            dst = base_dir / shard
            if dst.is_symlink():
                raise MergeError(f"{dst}: refusing --in-place on a symlink (would mutate shared cache)")
            if dst.stat().st_nlink > 1:
                raise MergeError(f"{dst}: refusing --in-place on a hardlinked file (st_nlink={dst.stat().st_nlink})")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        # Everything that is not a weight shard (config, tokenizer, templates, ...) is copied verbatim.
        for f in sorted(base_dir.iterdir()):
            if f.name in shards or f.name == "model.safetensors.index.json" or not f.is_file():
                continue
            _copy_file(f, out_dir / f.name)

    for shard in sorted(shards):
        src, dst = base_dir / shard, out_dir / shard
        header, start = base_headers[shard], read_header(src)[1]
        if in_place:
            target = dst
        else:
            target = out_dir / (shard + ".tmp")
            _copy_file(src, target)  # byte-identical copy; untouched tensors never re-encoded
        with open(target, "r+b") as fh:
            for p in by_shard.get(shard, []):
                a, b = _tensor_span(header, p["base"], start)
                fh.seek(a)
                w = bf16_to_f32(fh.read(b - a), p["shape"])
                da, sa, ra = lora[p["lora_A"]]
                db, sb, rb = lora[p["lora_B"]]
                A = _load_as_f32(ra, da, sa)
                B = _load_as_f32(rb, db, sb)
                merged = w + np.float32(cfg["scale"]) * (B @ A)
                payload = f32_to_bf16_bytes(merged)
                if len(payload) != b - a:
                    raise MergeError(f"{p['base']}: merged byte size {len(payload)} != {b - a}")
                fh.seek(a)
                fh.write(payload)
        if not in_place:
            target.replace(dst)
        log(f"  wrote {dst.name}: {len(by_shard.get(shard, []))} tensors merged" + (" (in-place)" if in_place else ""))

    new_index = dict(index)
    meta = dict(index.get("metadata") or {})
    meta["phoneref_lora_merge"] = {
        "r": cfg["r"], "lora_alpha": cfg["alpha"], "scale": cfg["scale"],
        "base_scale": base_scale, "scale_mult": scale_mult,
        "merged_tensors": len(plan), "note": "BF16 attention only; NVFP4/MXFP8/DSpark byte-identical",
    }
    new_index["metadata"] = meta
    idx_tmp = out_dir / "model.safetensors.index.json.tmp"
    idx_tmp.write_text(json.dumps(new_index, indent=2) + "\n")
    idx_tmp.replace(out_dir / "model.safetensors.index.json")
    report["out"] = str(out_dir)
    log(f"done -> {out_dir}")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True, help="dir with the NVFP4 checkpoint (index + shards + config)")
    ap.add_argument("--adapter", required=True, help="dir with adapter_config.json + adapter_model.safetensors")
    ap.add_argument("--out", default=None, help="output dir (must differ from --base unless --in-place is set)")
    ap.add_argument("--in-place", action="store_true",
                    help="overwrite the 120 BF16 attention tensors directly inside --base (refuses symlinks/hardlinks)")
    ap.add_argument("--scale-mult", type=float, default=1.0,
                    help="multiply the LoRA scale (alpha/r) by this factor, > 0 (default 1.0; 0.3 = diagnostic 0.3x merge)")
    ap.add_argument("--dry-run", action="store_true", help="print the key mapping, write nothing, fail on any unmapped key")
    args = ap.parse_args(argv)
    try:
        merge(Path(args.base), Path(args.adapter), Path(args.out) if args.out else None,
              dry_run=args.dry_run, scale_mult=args.scale_mult, in_place=args.in_place)
    except MergeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
