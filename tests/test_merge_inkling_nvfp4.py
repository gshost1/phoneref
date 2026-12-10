"""Tests for scripts/merge_inkling_nvfp4.py using tiny synthetic safetensors."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import struct
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

_SPEC = importlib.util.spec_from_file_location(
    "merge_inkling_nvfp4", Path(__file__).resolve().parents[1] / "scripts" / "merge_inkling_nvfp4.py"
)
merge_mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(merge_mod)

SHARD = "model-00001-of-00001.safetensors"
R, ALPHA = 4, 8
HID, QOUT, KOUT, REL = 16, 24, 8, 12


def _bf16(arr: np.ndarray) -> bytes:
    return merge_mod.f32_to_bf16_bytes(arr.astype(np.float32))


def _write_safetensors(path: Path, tensors: dict) -> None:
    """tensors: name -> (dtype_str, shape, raw bytes)."""
    header, off = {"__metadata__": {"format": "pt"}}, 0
    for name, (dt, shape, raw) in tensors.items():
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hb)))
        fh.write(hb)
        for _dt, _s, raw in tensors.values():
            fh.write(raw)


def _read_tensor(path: Path, name: str) -> tuple[str, list, bytes]:
    header, start = merge_mod.read_header(path)
    meta = header[name]
    a, b = meta["data_offsets"]
    with open(path, "rb") as fh:
        fh.seek(start + a)
        return meta["dtype"], meta["shape"], fh.read(b - a)


def _make_fixture(tmp_path: Path, *, extra_lora: dict | None = None, rslora: bool = False):
    rng = np.random.default_rng(0)
    base_dir, ad_dir = tmp_path / "base", tmp_path / "adapter"
    base_dir.mkdir()
    ad_dir.mkdir()
    shapes = {
        "wq_du": (QOUT, HID), "wk_dv": (KOUT, HID), "wv_dv": (KOUT, HID),
        "wo_ud": (HID, QOUT), "wr_du": (REL, HID),
    }
    base_f32: dict[str, np.ndarray] = {}
    tensors: dict = {}
    for layer in range(2):
        for w, shp in shapes.items():
            name = f"model.llm.layers.{layer}.attn.{w}.weight"
            base_f32[name] = rng.standard_normal(shp).astype(np.float32)
            tensors[name] = ("BF16", shp, _bf16(base_f32[name]))
        # decoys that must stay byte-identical
        tensors[f"model.llm.layers.{layer}.attn.rel_logits_proj.proj"] = ("BF16", (4, 6), _bf16(rng.standard_normal((4, 6))))
        tensors[f"model.llm.layers.{layer}.mlp.experts.w13_weight"] = ("U8", (2, 8, 4), rng.integers(0, 255, 64, dtype=np.uint8).tobytes())
        tensors[f"model.llm.layers.{layer}.mlp.experts.w13_weight_scale"] = ("F8_E4M3", (2, 8, 1), rng.integers(0, 120, 16, dtype=np.uint8).tobytes())
        tensors[f"model.llm.layers.{layer}.mlp.experts.w13_weight_amax"] = ("F32", (2,), rng.standard_normal(2).astype(np.float32).tobytes())
    tensors["model.llm.mtp.dspark.weight"] = ("BF16", (3, 3), _bf16(rng.standard_normal((3, 3))))
    _write_safetensors(base_dir / SHARD, tensors)
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 1}, "weight_map": {k: SHARD for k in tensors}}))
    (base_dir / "config.json").write_text('{"model_type": "inkling2_loop"}')
    (base_dir / "tokenizer.json").write_text("{}")

    mods = {"q_proj": "wq_du", "k_proj": "wk_dv", "v_proj": "wv_dv", "o_proj": "wo_ud", "relative_position_bias": "wr_du"}
    lora_t: dict = {}
    lora_f32: dict[str, np.ndarray] = {}
    for layer in range(2):
        for mod, w in mods.items():
            out_dim, in_dim = shapes[w]
            pre = f"base_model.model.model.language_model.layers.{layer}.self_attn.{mod}.linear"
            A = rng.standard_normal((R, in_dim)).astype(np.float32) * 0.1
            B = rng.standard_normal((out_dim, R)).astype(np.float32) * 0.1
            A, B = np.frombuffer(_bf16(A), "<u2"), np.frombuffer(_bf16(B), "<u2")
            lora_t[f"{pre}.lora_A.weight"] = ("BF16", (R, in_dim), A.tobytes())
            lora_t[f"{pre}.lora_B.weight"] = ("BF16", (out_dim, R), B.tobytes())
            lora_f32[w + str(layer)] = (
                merge_mod.bf16_to_f32(B.tobytes(), [out_dim, R]),
                merge_mod.bf16_to_f32(A.tobytes(), [R, in_dim]),
            )
    lora_t.update(extra_lora or {})
    _write_safetensors(ad_dir / "adapter_model.safetensors", lora_t)
    cfg = {"r": R, "lora_alpha": ALPHA, "peft_type": "LORA", "use_rslora": rslora, "use_dora": False,
           "lora_bias": False, "fan_in_fan_out": False, "rank_pattern": {}, "alpha_pattern": {}}
    (ad_dir / "adapter_config.json").write_text(json.dumps(cfg))
    return base_dir, ad_dir, base_f32, lora_f32


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def test_merge_math_and_byte_identical_rest(tmp_path):
    base_dir, ad_dir, base_f32, lora_f32 = _make_fixture(tmp_path)
    out = tmp_path / "out"
    report = merge_mod.merge(base_dir, ad_dir, out, log=lambda *_: None)
    assert report["merged_tensors"] == 10 and report["scale"] == ALPHA / R

    base_header, _ = merge_mod.read_header(base_dir / SHARD)
    out_header, _ = merge_mod.read_header(out / SHARD)
    assert base_header == out_header  # layout unchanged
    merged_names = {n for n in base_f32}
    for name in base_header:
        if name == "__metadata__":
            continue
        bdt, bshape, braw = _read_tensor(base_dir / SHARD, name)
        odt, oshape, oraw = _read_tensor(out / SHARD, name)
        assert (bdt, bshape) == (odt, oshape)
        if name in merged_names:
            w = name.split(".attn.")[1].split(".")[0]
            layer = name.split("layers.")[1].split(".")[0]
            B, A = lora_f32[w + layer]
            expected = merge_mod.bf16_to_f32(braw, bshape) + (ALPHA / R) * (B @ A)
            got = merge_mod.bf16_to_f32(oraw, oshape)
            # one bf16 rounding of the f32 sum: relative error <= 2^-8
            np.testing.assert_allclose(got, expected, rtol=2 ** -8, atol=1e-6)
            assert braw != oraw
        else:  # FP4/FP8 experts, scales, amax, DSpark, rel_logits_proj: byte-identical
            assert _sha(braw) == _sha(oraw), name
    # sidecar files copied, new index written with same weight_map
    assert (out / "config.json").read_text() == (base_dir / "config.json").read_text()
    assert (out / "tokenizer.json").exists()
    idx = json.loads((out / "model.safetensors.index.json").read_text())
    assert idx["weight_map"] == json.loads((base_dir / "model.safetensors.index.json").read_text())["weight_map"]
    assert idx["metadata"]["phoneref_lora_merge"]["merged_tensors"] == 10
    # base untouched
    assert not (out / (SHARD + ".tmp")).exists()


def test_relative_position_bias_maps_to_wr_du_not_rel_logits_proj():
    _layer, base, ab, mod = merge_mod.map_lora_key(
        "base_model.model.model.language_model.layers.7.self_attn.relative_position_bias.linear.lora_B.weight")
    assert (base, ab, mod) == ("model.llm.layers.7.attn.wr_du.weight", "B", "relative_position_bias")


def test_unmapped_key_fails_loudly(tmp_path):
    bad = {"base_model.model.model.language_model.layers.0.self_attn.gate_proj.linear.lora_A.weight":
           ("BF16", (R, HID), _bf16(np.zeros((R, HID))))}
    base_dir, ad_dir, *_ = _make_fixture(tmp_path, extra_lora=bad)
    with pytest.raises(merge_mod.MergeError, match="unmapped LoRA module"):
        merge_mod.merge(base_dir, ad_dir, tmp_path / "out", dry_run=True, log=lambda *_: None)
    assert not (tmp_path / "out").exists()
    assert merge_mod.main(["--base", str(base_dir), "--adapter", str(ad_dir), "--out", str(tmp_path / "o2"), "--dry-run"]) == 2


def test_unknown_key_pattern_and_missing_base_key():
    with pytest.raises(merge_mod.MergeError, match="unmapped LoRA key"):
        merge_mod.map_lora_key("something.else.lora_A.weight")
    hdr = {"base_model.model.model.language_model.layers.99.self_attn.q_proj.linear.lora_A.weight":
           {"dtype": "BF16", "shape": [R, HID], "data_offsets": [0, 1]},
           "base_model.model.model.language_model.layers.99.self_attn.q_proj.linear.lora_B.weight":
           {"dtype": "BF16", "shape": [QOUT, R], "data_offsets": [0, 1]}}
    with pytest.raises(merge_mod.MergeError, match="not in the base index"):
        merge_mod.build_plan(hdr, {"model.llm.layers.0.attn.wq_du.weight": SHARD}, {}, R)


def test_shape_mismatch_and_quantized_target_rejected(tmp_path):
    base_dir, ad_dir, *_ = _make_fixture(tmp_path)
    # point q_proj LoRA at a wrong-sized adapter by lying about r
    cfg = json.loads((ad_dir / "adapter_config.json").read_text())
    cfg["r"] = R * 2
    (ad_dir / "adapter_config.json").write_text(json.dumps(cfg))
    with pytest.raises(merge_mod.MergeError, match="do not match r="):
        merge_mod.merge(base_dir, ad_dir, tmp_path / "out", dry_run=True, log=lambda *_: None)

    hdr = {"base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_A.weight":
           {"dtype": "BF16", "shape": [R, HID], "data_offsets": [0, 1]},
           "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_B.weight":
           {"dtype": "BF16", "shape": [QOUT, R], "data_offsets": [0, 1]}}
    name = "model.llm.layers.0.attn.wq_du.weight"
    with pytest.raises(merge_mod.MergeError, match="not BF16"):
        merge_mod.build_plan(hdr, {name: SHARD}, {SHARD: {name: {"dtype": "U8", "shape": [QOUT, HID]}}}, R)
    with pytest.raises(merge_mod.MergeError, match="base shape"):
        merge_mod.build_plan(hdr, {name: SHARD}, {SHARD: {name: {"dtype": "BF16", "shape": [QOUT, HID + 1]}}}, R)


def test_dry_run_prints_mapping_and_writes_nothing(tmp_path):
    base_dir, ad_dir, *_ = _make_fixture(tmp_path)
    lines: list[str] = []
    rep = merge_mod.merge(base_dir, ad_dir, tmp_path / "out", dry_run=True, log=lines.append)
    assert rep["dry_run"] and not (tmp_path / "out").exists()
    text = "\n".join(lines)
    assert "relative_position_bias.linear -> model.llm.layers.0.attn.wr_du.weight" in text


def test_unsupported_adapter_features_rejected(tmp_path):
    base_dir, ad_dir, *_ = _make_fixture(tmp_path)
    cfg = json.loads((ad_dir / "adapter_config.json").read_text())
    cfg["use_dora"] = True
    (ad_dir / "adapter_config.json").write_text(json.dumps(cfg))
    with pytest.raises(merge_mod.MergeError, match="use_dora"):
        merge_mod.load_adapter_config(ad_dir)


def test_out_must_differ_from_base(tmp_path):
    base_dir, ad_dir, *_ = _make_fixture(tmp_path)
    with pytest.raises(merge_mod.MergeError, match="must differ"):
        merge_mod.merge(base_dir, ad_dir, base_dir, log=lambda *_: None)


def test_bf16_roundtrip_rne():
    x = np.array([1.0, -2.5, 3.14159265, 1e-8, 65504.0], dtype=np.float32)
    back = merge_mod.bf16_to_f32(merge_mod.f32_to_bf16_bytes(x), [5])
    np.testing.assert_allclose(back, x, rtol=2 ** -8)
    # tie rounds to even: 1 + 2^-8 sits exactly between two bf16 values -> 1.0
    assert merge_mod.bf16_to_f32(merge_mod.f32_to_bf16_bytes(np.array([1 + 2 ** -8], np.float32)), [1])[0] == 1.0


def _merged_delta(base_dir, out, base_f32):
    """name -> (merged_f32 - base_f32) for every attention tensor, read back from the output shard."""
    deltas = {}
    for name in base_f32:
        _dt, shape, raw = _read_tensor(out / SHARD, name)
        deltas[name] = merge_mod.bf16_to_f32(raw, shape) - merge_mod.bf16_to_f32(
            _read_tensor(base_dir / SHARD, name)[2], shape)
    return deltas


def test_scale_mult_default_matches_existing_behavior(tmp_path):
    base_dir, ad_dir, *_ = _make_fixture(tmp_path)
    out_default, out_one = tmp_path / "out_default", tmp_path / "out_one"
    rep_default = merge_mod.merge(base_dir, ad_dir, out_default, log=lambda *_: None)
    rep_one = merge_mod.merge(base_dir, ad_dir, out_one, log=lambda *_: None, scale_mult=1.0)
    assert (out_default / SHARD).read_bytes() == (out_one / SHARD).read_bytes()
    assert rep_default["scale"] == rep_one["scale"] == ALPHA / R
    assert rep_default["scale_mult"] == 1.0 and rep_default["base_scale"] == ALPHA / R
    idx = json.loads((out_default / "model.safetensors.index.json").read_text())
    assert idx["metadata"]["phoneref_lora_merge"]["scale_mult"] == 1.0
    assert merge_mod.main(["--base", str(base_dir), "--adapter", str(ad_dir), "--out", str(tmp_path / "o3")]) == 0
    assert (tmp_path / "o3" / SHARD).read_bytes() == (out_default / SHARD).read_bytes()


def test_scale_mult_scales_deltas_and_records_manifest(tmp_path):
    base_dir, ad_dir, base_f32, lora_f32 = _make_fixture(tmp_path)
    out = tmp_path / "out03"
    rep = merge_mod.merge(base_dir, ad_dir, out, log=lambda *_: None, scale_mult=0.3)
    assert rep["scale_mult"] == 0.3 and rep["base_scale"] == ALPHA / R
    assert rep["scale"] == pytest.approx(0.3 * ALPHA / R)
    idx = json.loads((out / "model.safetensors.index.json").read_text())
    m = idx["metadata"]["phoneref_lora_merge"]
    assert m["scale_mult"] == 0.3 and m["scale"] == pytest.approx(0.3 * ALPHA / R) and m["base_scale"] == ALPHA / R
    for name in base_f32:
        w = name.split(".attn.")[1].split(".")[0]
        layer = name.split("layers.")[1].split(".")[0]
        B, A = lora_f32[w + layer]
        _dt, shape, braw = _read_tensor(base_dir / SHARD, name)
        expected = merge_mod.bf16_to_f32(braw, shape) + np.float32(0.3 * ALPHA / R) * (B @ A)
        got = merge_mod.bf16_to_f32(_read_tensor(out / SHARD, name)[2], shape)
        np.testing.assert_allclose(got, expected, rtol=2 ** -8, atol=1e-6)
    # delta vs 1.0x merge is ~0.3x (up to bf16 rounding of the sum)
    out1 = tmp_path / "out1"
    merge_mod.merge(base_dir, ad_dir, out1, log=lambda *_: None)
    d03, d10 = _merged_delta(base_dir, out, base_f32), _merged_delta(base_dir, out1, base_f32)
    num = sum(float((d03[n] * d10[n]).sum()) for n in d03)
    den = sum(float((d10[n] ** 2).sum()) for n in d03)
    assert num / den == pytest.approx(0.3, abs=0.03)
    # everything else byte-identical, same as at 1.0x
    for name in _read_names(base_dir / SHARD):
        if name not in base_f32:
            assert _read_tensor(base_dir / SHARD, name)[2] == _read_tensor(out / SHARD, name)[2], name


def _read_names(path):
    return [n for n in merge_mod.read_header(path)[0] if n != "__metadata__"]


@pytest.mark.parametrize("bad", [0, 0.0, -0.3, float("nan"), float("inf")])
def test_scale_mult_must_be_positive_and_finite(tmp_path, bad):
    base_dir, ad_dir, *_ = _make_fixture(tmp_path)
    with pytest.raises(merge_mod.MergeError, match="scale-mult"):
        merge_mod.merge(base_dir, ad_dir, tmp_path / "out", dry_run=True, log=lambda *_: None, scale_mult=bad)
    assert not (tmp_path / "out").exists()


def test_scale_mult_cli_flag(tmp_path):
    base_dir, ad_dir, *_ = _make_fixture(tmp_path)
    assert merge_mod.main(["--base", str(base_dir), "--adapter", str(ad_dir), "--out", str(tmp_path / "o"),
                           "--scale-mult", "0"]) == 2
    assert merge_mod.main(["--base", str(base_dir), "--adapter", str(ad_dir), "--out", str(tmp_path / "o"),
                           "--scale-mult", "0.3"]) == 0
    idx = json.loads((tmp_path / "o" / "model.safetensors.index.json").read_text())
    assert idx["metadata"]["phoneref_lora_merge"]["scale_mult"] == 0.3


def test_in_place_merge_byte_identical_and_guards_symlinks(tmp_path):
    import shutil

    base_dir, ad_dir, *_ = _make_fixture(tmp_path)
    out_copy = tmp_path / "out_copy"
    merge_mod.merge(base_dir, ad_dir, out_copy, log=lambda *_: None, scale_mult=0.7)

    inplace_dir = tmp_path / "inplace_base"
    shutil.copytree(base_dir, inplace_dir)
    assert merge_mod.main(["--base", str(inplace_dir), "--adapter", str(ad_dir),
                           "--in-place", "--scale-mult", "0.7"]) == 0
    assert (inplace_dir / SHARD).read_bytes() == (out_copy / SHARD).read_bytes()
    assert json.loads((inplace_dir / "model.safetensors.index.json").read_text()) == json.loads(
        (out_copy / "model.safetensors.index.json").read_text()
    )

    sym_dir = tmp_path / "sym_base"
    sym_dir.mkdir()
    for p in base_dir.iterdir():
        if p.name == SHARD:
            (sym_dir / p.name).symlink_to(p)
        else:
            shutil.copy2(p, sym_dir / p.name)
    with pytest.raises(merge_mod.MergeError, match="symlink"):
        merge_mod.merge(sym_dir, ad_dir, in_place=True, log=lambda *_: None)
