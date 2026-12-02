import json

from phoneref.halo_export import curate, export_halo


def _row(i, instr, cat, ask="forbidden"):
    return {
        "task_id": f"t{i:04d}",
        "instruction": instr,
        "category": cat,
        "ask_policy": ask,
        "grade_passed": True,
        "tools": [{"type": "function", "function": {"name": "done"}}],
        "messages": [
            {"role": "user", "content": instr},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "done", "arguments": "{}"}}]},
        ],
    }


def test_dedupe_keeps_ask_contrast_pairs():
    rows = [_row(i, "same", "a") for i in range(5)] + [_row(10, "same", "a", ask="required")]
    out, stats = curate(rows, max_per_instruction=2, max_category_frac=1.0)
    asks = sorted(r["ask_policy"] for r in out)
    assert asks == ["forbidden", "forbidden", "required"]
    assert stats["after_dedupe"] == 3


def test_category_cap_and_limit_are_deterministic():
    rows = [_row(i, f"x{i}", "big") for i in range(80)] + [_row(100 + i, f"y{i}", f"c{i % 4}") for i in range(20)]
    a, sa = curate(rows, max_category_frac=0.3, seed=7)
    b, _ = curate(rows, max_category_frac=0.3, seed=7)
    assert [r["task_id"] for r in a] == [r["task_id"] for r in b]
    assert sa["categories"]["big"] <= sa["category_cap"]
    small, ss = curate(rows, max_category_frac=1.0, limit=10, seed=7)
    assert len(small) == 10 and ss["output_rows"] == 10


def test_export_writes_halo_rows_and_manifest(tmp_path):
    src = tmp_path / "train_sft.jsonl"
    src.write_text("".join(json.dumps(_row(i, f"i{i}", "a")) + "\n" for i in range(4)))
    m = export_halo(src, tmp_path / "out", max_category_frac=1.0)
    lines = (tmp_path / "out" / "train.jsonl").read_text().splitlines()
    row = json.loads(lines[0])
    assert set(row) == {"messages", "tools", "reasoning_effort"}
    assert row["reasoning_effort"] == "none"
    assert len(m["train_sha256"]) == 64


def test_cap_and_limit_keep_contrast_pairs_together():
    rows = []
    for i in range(40):
        rows.append(_row(2 * i, f"p{i}", f"c{i % 4}"))
        rows.append(_row(2 * i + 1, f"p{i}", f"c{i % 4}", ask="required"))
    for kwargs in ({"max_category_frac": 0.2}, {"max_category_frac": 1.0, "limit": 20}):
        out, _ = curate(rows, seed=3, **kwargs)
        by = {}
        for r in out:
            by.setdefault(r["instruction"], set()).add(r["ask_policy"])
        assert all(v == {"forbidden", "required"} for v in by.values()), kwargs
