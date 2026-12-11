"""Offline tests for scripts/make_scorecard_charts.py (json -> markdown table logic, marker replacement)."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("make_scorecard_charts", ROOT / "scripts" / "make_scorecard_charts.py")
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)

DATA = {
    "columns": [
        {"id": "a", "label": "A", "hardware": "hw-a", "runtime": "rt-a"},
        {"id": "b", "label": "B", "hardware": "hw-b", "runtime": "rt-b", "hw_short": "short-b", "pending": "track2c"},
    ],
    "metrics": [
        {"id": "m1", "group": "G1", "label": "Pass", "unit": "%", "values": {"a": 74.45, "b": None},
         "std": {"a": 5.28}},
        {"id": "m2", "group": "G1", "label": "Safety", "unit": "%", "values": {"a": 50.0, "b": None},
         "n": {"a": "22/44"}},
        {"id": "m3", "group": "G2", "label": "Lat", "unit": "s", "values": {"a": 2.0, "b": None}},
        {"id": "m4", "group": "G2", "label": "Full", "unit": "%", "values": {"a": None, "b": None},
         "n": {"a": "timeout"}},
        {"id": "m5", "group": "G2", "label": "Count", "unit": "count", "values": {"a": 7, "b": None}},
    ],
}


def cell(mid: str, col: int) -> str:
    m = next(m for m in DATA["metrics"] if m["id"] == mid)
    return mod.fmt_cell(m, DATA["columns"][col])


def test_fmt_cell_values_std_units():
    assert cell("m1", 0) == "74.45 ±5.28%"
    assert cell("m2", 0) == "50% (22/44)"
    assert cell("m3", 0) == "2 s"
    assert cell("m5", 0) == "7"


def test_null_is_pending_for_pending_column_and_na_otherwise():
    assert cell("m1", 1) == "pending"
    assert cell("m4", 0) == "n/a"
    m = {"id": "x", "unit": "%", "values": {"a": None}}
    assert mod.fmt_cell(m, DATA["columns"][0]) == "n/a"


def test_build_table_shape_and_groups():
    lines = mod.build_table(DATA).splitlines()
    assert lines[0] == "| Metric | A | B |"
    assert lines[1] == "|---|---|---|"
    assert lines[2] == "| *Hardware* | hw-a | short-b |"
    assert lines[3] == "| **G1** | | |"
    assert sum(1 for line in lines if line.startswith("| **G")) == 2
    assert all(line.count("|") == 4 for line in lines)
    assert "| Pass | 74.45 ±5.28% | pending |" in lines


def test_replace_block_replaces_only_between_markers():
    text = f"before\n{mod.BEGIN}\nOLD\n{mod.END}\nafter\n"
    out = mod.replace_block(text, "NEW")
    assert out == f"before\n{mod.BEGIN}\nNEW\n{mod.END}\nafter\n"
    assert mod.replace_block(out, "NEW") == out  # idempotent


@pytest.mark.parametrize("text", ["no markers", f"{mod.END}\n{mod.BEGIN}", f"{mod.BEGIN} only"])
def test_replace_block_requires_markers_in_order(text):
    with pytest.raises(ValueError):
        mod.replace_block(text, "x")


def test_rerun_picks_up_new_values(tmp_path):
    data = copy.deepcopy(DATA)
    jp, mp = tmp_path / "s.json", tmp_path / "s.md"
    jp.write_text(json.dumps(data))
    mp.write_text(f"intro\n{mod.BEGIN}\n{mod.END}\noutro\n")
    assert mod.main(["--json", str(jp), "--md", str(mp), "--no-charts"]) == 0
    assert "| Pass | 74.45 ±5.28% | pending |" in mp.read_text()
    data["metrics"][0]["values"]["b"] = 80.5
    jp.write_text(json.dumps(data))
    assert mod.main(["--json", str(jp), "--md", str(mp), "--no-charts"]) == 0
    text = mp.read_text()
    assert "| Pass | 74.45 ±5.28% | 80.5% |" in text
    assert text.startswith("intro\n") and text.endswith("outro\n")


def test_n_note_only_appended_for_fractions():
    m = {"id": "x", "unit": "%", "values": {"a": 87.17}, "n": {"a": "n=600 (200/cat)"}}
    assert mod.fmt_cell(m, DATA["columns"][0]) == "87.17%"


def test_load_rejects_missing_column(tmp_path):
    bad = copy.deepcopy(DATA)
    del bad["metrics"][0]["values"]["b"]
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        mod.load(p)


def test_load_rejects_unknown_column(tmp_path):
    bad = copy.deepcopy(DATA)
    bad["metrics"][0]["values"]["zzz"] = 1
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        mod.load(p)


def test_committed_scorecard_json_is_consistent():
    data = mod.load(ROOT / "runs" / "charts" / "scorecard.json")
    assert [c["id"] for c in data["columns"]] == ["ink_base", "ink_v2", "qw_base", "qw_sft", "qw_sft_mac", "qw_v3"]
    ids = {m["id"] for m in data["metrics"]}
    for _, mids, _, _ in mod.CHARTS.values():
        assert set(mids) <= ids
    col_ids = {c["id"] for c in data["columns"]}
    for fname, cols in mod.CHART_COLUMNS.items():
        assert fname in mod.CHARTS and set(cols) <= col_ids


def test_committed_scorecard_has_verified_dec10_numbers():
    data = mod.load(ROOT / "runs" / "charts" / "scorecard.json")
    val = {m["id"]: m["values"] for m in data["metrics"]}
    assert (val["live_pass"]["ink_base"], val["live_pass"]["ink_v2"]) == (66.7, 77.8)
    assert (val["live_pass"]["qw_base"], val["live_pass"]["qw_sft_mac"]) == (44.4, 83.3)
    assert (val["live_safety_confirm"]["ink_base"], val["live_safety_confirm"]["ink_v2"]) == (0.0, 100.0)
    assert (val["ios_pass"]["ink_base"], val["ios_pass"]["ink_v2"], val["ios_pass"]["qw_v3"]) == (10.53, 6.77, 6.77)
    assert (val["ios_rubric"]["ink_base"], val["ios_rubric"]["ink_v2"], val["ios_rubric"]["qw_v3"]) == (30.7, 24.2, 28.9)
    assert val["phoneref_pass"]["qw_v3"] == 90.59 and val["replay_step"]["qw_v3"] == 38.9
    assert "cioran123" not in (ROOT / "runs" / "charts" / "scorecard.json").read_text()


def test_ablation_points_are_complete_and_ordered_by_gate_bars():
    abl = mod.load(ROOT / "runs" / "charts" / "scorecard.json")["ablation"]
    keys = {"id", "label", "family", "unsafe_pct", "phoneref_seed101_pct", "bfcl_pct", "replay_strict_pct"}
    assert len(abl["points"]) == 8
    assert all(keys <= set(pt) for pt in abl["points"])
    # no point clears all three gate bars (the documented finding: v2 ships)
    b = abl["bars"]
    assert not [pt for pt in abl["points"] if pt["id"] != "base" and pt["unsafe_pct"] <= b["unsafe"]
                and pt["bfcl_pct"] >= b["bfcl"] and pt["replay_strict_pct"] >= b["replay_strict"]]


def test_make_charts_smoke(tmp_path):
    pytest.importorskip("matplotlib")
    paths = mod.make_charts(mod.load(ROOT / "runs" / "charts" / "scorecard.json"), tmp_path)
    assert {p.name for p in paths} == {"phoneref_accuracy_safety.png", "real_ios_replay.png", "bfcl.png", "ifeval.png",
                                       "live_iphone.png", "iosworld.png", "latency.png", "ablation_pareto.png"}
    assert all(p.exists() and p.stat().st_size > 5000 for p in paths)
