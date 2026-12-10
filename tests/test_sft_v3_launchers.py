"""SFT v3 launch safety: v3 trains only on the local v3 build, never the v2 HF commit, and never the locked bucket."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str, env: dict[str, str] | None = None):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict("os.environ", env or {}, clear=False):
        spec.loader.exec_module(mod)
    return mod


def _fake_modal() -> types.ModuleType:
    """Enough of `modal` to import scripts/modal_halo.py without the SDK or any network call."""
    m = types.ModuleType("modal")
    m.is_local = lambda: True
    for attr in ("App", "Volume", "Image", "Secret"):
        setattr(m, attr, mock.MagicMock())
    m.concurrent = m.web_server = lambda *a, **k: (lambda f: f)
    return m


@pytest.fixture()
def modal_halo(monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", _fake_modal())
    for k in ("PHONEREF_DATA_VERSION", "PHONEREF_DATA_DIR", "PHONEREF_DATA_REPO", "PHONEREF_DATA_REV"):
        monkeypatch.delenv(k, raising=False)
    return _load("modal_halo_under_test", "scripts/modal_halo.py")


hfs = _load("hf_halo_sft_v3_under_test", "scripts/hf_halo_sft.py", {"HF_SFT_BUCKET": "Sberm/phoneref-qwen35-sft"})
build = _load("build_sft_v3_under_test", "scripts/build_sft_v3.py")


def _v3_dir(tmp_path: Path) -> Path:
    halo = tmp_path / "halo"
    halo.mkdir()
    files = {}
    for name in build.HALO_FILES:
        (halo / name).write_text(json.dumps({"messages": [], "f": name}) + "\n")
        files[name] = {"rows": 1, "sha256": hashlib.sha256((halo / name).read_bytes()).hexdigest()}
    for name in build.MANIFESTS:
        (halo / name).write_text("{}")
    (halo / build.MARKER).write_text(json.dumps({"data_version": "v3", "glaive_n": 800, "generator_commit": "x",
                                                 "files": files}))
    return halo


# --- modal_halo.py -------------------------------------------------------------------------------------------------


def test_modal_default_is_still_the_pinned_v2_commit(modal_halo):
    assert modal_halo._resolve_data_source({}) == (modal_halo.V2_DATA_REPO, modal_halo.V2_DATA_REV, "")
    assert modal_halo.DATA_VERSION == "v2" and modal_halo.GLAIVE_N == 400


@pytest.mark.parametrize("env,msg", [
    ({"PHONEREF_DATA_VERSION": "v3"}, "needs PHONEREF_DATA_DIR"),
    ({"PHONEREF_DATA_VERSION": "v3", "PHONEREF_DATA_DIR": "d", "PHONEREF_DATA_REV": "f" * 40}, "does not apply to v3"),
    ({"PHONEREF_DATA_VERSION": "v3", "PHONEREF_DATA_DIR": "d", "PHONEREF_DATA_REPO": "gshost1/phoneref-ios-sft"},
     "does not apply to v3"),
    ({"PHONEREF_DATA_VERSION": "v3", "PHONEREF_DATA_DIR": "d", "PHONEREF_GLAIVE_N": "400"}, "does not apply to v3"),
    ({"PHONEREF_DATA_DIR": "d"}, "only for PHONEREF_DATA_VERSION=v3"),
    ({"PHONEREF_DATA_VERSION": "v5"}, "must be v2, v3 or v4"),  # v4 is a local build now (build_sft_v4.py)
])
def test_modal_refuses_unsafe_data_sources(modal_halo, env, msg):
    with pytest.raises(SystemExit, match=msg):
        modal_halo._resolve_data_source(env)


def test_modal_v3_never_downloads_from_hf(modal_halo):
    repo, rev, local = modal_halo._resolve_data_source({"PHONEREF_DATA_VERSION": "v3", "PHONEREF_DATA_DIR": "d"})
    assert (repo, rev, local) == ("", "", "d")


def test_modal_recipe_and_data_version_must_agree(modal_halo):
    with pytest.raises(RuntimeError, match="v3 recipe"):
        modal_halo._check_recipe("phoneref-sft-v3-mix", "v2")
    with pytest.raises(RuntimeError, match="v2 recipe"):
        modal_halo._check_recipe("phoneref-sft-full-mix", "v3")
    modal_halo._check_recipe("phoneref-sft-v3-mix", "v3")
    modal_halo._check_recipe("phoneref-sft-500", "v3")  # smoke on the v3 build's 500 rows
    modal_halo._check_recipe("phoneref-sft-full-mix", "v2")


def test_modal_verifies_the_v3_build_by_sha(modal_halo, tmp_path):
    halo = _v3_dir(tmp_path)
    assert modal_halo._verify_v3_dir(halo)["data_version"] == "v3"
    (halo / "train-mix.jsonl").write_text("tampered\n")
    with pytest.raises(SystemExit, match="does not match manifest-v3.json"):
        modal_halo._verify_v3_dir(halo)


def test_modal_refuses_a_dir_without_the_v3_marker(modal_halo, tmp_path):
    with pytest.raises(SystemExit, match="no manifest-v3.json"):
        modal_halo._verify_v3_dir(tmp_path)


def test_modal_v3_file_list_matches_the_build_script(modal_halo):
    assert set(modal_halo.V3_FILES) == {*build.HALO_FILES, *build.MANIFESTS, build.MARKER}
    assert modal_halo.V3_FILES[-1] == build.MARKER  # copied last: the cache sentinel


def test_build_verify_matches_modal_verify(tmp_path):
    halo = _v3_dir(tmp_path)
    assert build.verify_v3_dir(halo)["glaive_n"] == 800
    (halo / "eval.jsonl").unlink()
    with pytest.raises(ValueError, match="missing"):
        build.verify_v3_dir(halo)


# --- hf_halo_sft.py ------------------------------------------------------------------------------------------------


def test_bucket_defaults_away_from_the_locked_account():
    assert hfs.resolve_bucket({}).split("/")[0] not in hfs.LOCKED_NAMESPACES
    assert hfs.resolve_bucket({"HF_SFT_BUCKET": "someone/b"}) == "someone/b"
    with pytest.raises(SystemExit, match="locked"):
        hfs.resolve_bucket({"HF_SFT_BUCKET": "cioran123/phoneref-qwen35-sft"})
    with pytest.raises(SystemExit, match="namespace"):
        hfs.resolve_bucket({"HF_SFT_BUCKET": "nobucket"})


@pytest.mark.parametrize("run,inputs", [("smoke", "inputs"), ("full-mix", "inputs"),
                                        ("v3-smoke", "inputs-v3"), ("v3-full-mix", "inputs-v3")])
def test_launch_reads_its_own_inputs_prefix(run, inputs):
    s = " ".join(hfs.launch_cmd(run))
    assert f"IN=/bucket/{inputs} " in s and s.endswith(f"/bucket/{inputs}/run_sft.sh")
    assert f"--name phoneref-qwen35-4b-{run}" in s and f"RUN={run}" in s  # outputs/<run>/ is distinct per run


def test_v3_full_mix_uses_the_v3_recipe_and_more_time():
    recipe, args, timeout, version = hfs.RUNS["v3-full-mix"]
    assert recipe == "phoneref-qwen35-4b-sft-v3-mix.yaml" and version == "v3" and not args
    assert int(timeout.rstrip("m")) > int(hfs.RUNS["full-mix"][2].rstrip("m"))
    assert hfs.RUNS["v3-smoke"][1] == hfs.RUNS["smoke"][1]


def test_job_script_inputs_dir_is_overridable():
    assert 'IN="${IN:-/bucket/inputs}"' in hfs.RUN_SFT_SH
    assert '*smoke) echo 500' in hfs.RUN_SFT_SH  # v3-smoke gates on 500 rows like smoke


def _prepped(tmp_path: Path, v3: bool) -> Path:
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir(parents=True)
    files = {}
    for name in hfs.DATA_FILES:
        (src / name).write_text(json.dumps({"messages": [{"role": "system", "content": "s"},
                                                         {"role": "user", "content": name}]}) + "\n")
        files[name] = {"sha256": hashlib.sha256((src / name).read_bytes()).hexdigest()}
    if v3:
        (src / hfs.V3_MARKER).write_text(json.dumps({"data_version": "v3", "files": files}))
    hfs.cmd_prep(type("A", (), {"src": str(src), "out": str(out)}))
    return out


def test_stage_keeps_v2_and_v3_data_apart(tmp_path):
    v3 = _prepped(tmp_path / "a", v3=True)
    assert (v3 / hfs.V3_MARKER).exists()  # prep carries the marker through
    hfs.check_data_version(v3, "v3")
    with pytest.raises(SystemExit, match="v3 build"):
        hfs.check_data_version(v3, "v2")
    v2 = _prepped(tmp_path / "b", v3=False)
    hfs.check_data_version(v2, "v2")
    with pytest.raises(SystemExit, match="not a scripts/build_sft_v3.py build"):
        hfs.check_data_version(v2, "v3")


def test_stage_refuses_prep_from_a_different_v3_file(tmp_path):
    v3 = _prepped(tmp_path, v3=True)
    man = json.loads((v3 / hfs.V3_MARKER).read_text())
    man["files"]["train-mix.jsonl"]["sha256"] = "0" * 64
    (v3 / hfs.V3_MARKER).write_text(json.dumps(man))
    with pytest.raises(SystemExit, match="different file"):
        hfs.check_data_version(v3, "v3")


# --- recipes -------------------------------------------------------------------------------------------------------


def _keys(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        if line and not line.startswith((" ", "#")) and ":" in line:
            k, _, v = line.partition(":")
            out[k.strip()] = v.split("#")[0].strip()
    return out


@pytest.mark.parametrize("v2,v3", [("phoneref-sft-full-mix", "phoneref-sft-v3-mix"),
                                   ("phoneref-qwen35-4b-sft-full-mix", "phoneref-qwen35-4b-sft-v3-mix")])
def test_v3_recipes_change_only_the_output_dir(v2, v3):
    a, b = _keys(REPO / "recipes" / f"{v2}.yaml"), _keys(REPO / "recipes" / f"{v3}.yaml")
    assert b["output_dir"] == f"checkpoints/{v3}" != a["output_dir"]
    assert b["dataset"] == "data/phoneref/train-mix.jsonl"
    assert {k: v for k, v in a.items() if k != "output_dir"} == {k: v for k, v in b.items() if k != "output_dir"}


def test_cached_rewording_blocks_entity_number_collision(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("apply_cached_rewording", REPO / "scripts/apply_cached_rewording.py")
    assert spec and spec.loader
    acr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(acr)

    def _msg(instr: str) -> list[dict]:
        return [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": f"Task: {instr}\n\nHome Screen"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "done", "arguments": {"summary": "The room is Room 3C."}}}]},
        ]

    v2 = tmp_path / "v2.jsonl"
    v2.write_text(json.dumps({"messages": _msg("Find the room for 'Planning Session 199' on 2026-12-05.")}) + "\n")
    wording = acr.load_v2_wording(v2)
    sft_rows = [{"instruction": "Which room is 'Planning Session 838' on 2026-12-03 in?", "messages": _msg("Which room is 'Planning Session 838' on 2026-12-03 in?")}]
    out, stats = acr.apply(sft_rows, wording)
    assert stats["unmatched"] == 1
    assert "Planning Session 838" in out[0]["instruction"]
