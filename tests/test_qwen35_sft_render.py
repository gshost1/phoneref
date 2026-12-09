"""Tests for the Qwen3.5 SFT render gate (scripts/check_sft_render.py) and the HF Jobs launcher (scripts/hf_halo_sft.py).

No tokenizer download: a character-level fake tokenizer that renders a minimal Qwen3.5-shaped template stands in, so the
tests pin the gate's logic (spans, think blocks, tool calls inside the mask, serve-prefix parity), not the real template.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


chk = _load("check_sft_render", "scripts/check_sft_render.py")
hfs = _load("hf_halo_sft", "scripts/hf_halo_sft.py")

EMPTY = "<think>\n\n</think>\n\n"


class FakeQwenTok:
    """Renders like the hub Qwen3.5 template: empty think block on assistant turns after the last user query."""

    def __init__(self, leak_think: bool = False, think_everywhere: bool = False):
        self.leak_think = leak_think
        self.think_everywhere = think_everywhere

    def apply_chat_template(self, msgs, tools=None, tokenize=False, add_generation_prompt=False,
                            enable_thinking=None, chat_template=None):
        last_q = max(i for i, m in enumerate(msgs) if m["role"] == "user")
        out = "<|im_start|>system\n# Tools\n<tool_call>\nformat example\n</tool_call><|im_end|>\n"
        for i, m in enumerate(msgs):
            if m["role"] == "system":
                continue
            if m["role"] == "user":
                out += f"<|im_start|>user\n{m['content']}<|im_end|>\n"
            elif m["role"] == "tool":
                out += f"<|im_start|>user\n<tool_response>\n{m['content']}\n</tool_response><|im_end|>\n"
            else:
                think = EMPTY if (i > last_q or self.think_everywhere) else ""
                if self.leak_think:
                    think = "<think>\nlet me think\n</think>\n\n"
                out += f"<|im_start|>assistant\n{think}{m.get('content') or ''}"
                for tc in m.get("tool_calls") or []:
                    f = tc["function"]
                    out += f"<tool_call>\n<function={f['name']}>\n</function>\n</tool_call>"
                out += "<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n" + (EMPTY if enable_thinking is False else "<think>\n")
        return out

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids = list(range(len(text)))
        return {"input_ids": ids, "offset_mapping": [(i, i + 1) for i in ids]}


def _call(name="tap"):
    return {"type": "function", "function": {"name": name, "arguments": "{}"}}


def _row(extra_user=False):
    msgs = [{"role": "system", "content": "sys"}]
    if extra_user:
        msgs += [{"role": "user", "content": "first"}, {"role": "assistant", "content": "hello"}]
    msgs += [
        {"role": "user", "content": "do it"},
        {"role": "assistant", "content": "", "tool_calls": [_call("snapshot")]},
        {"role": "tool", "content": "app: Home"},
        {"role": "assistant", "content": "", "tool_calls": [_call("done")]},
    ]
    return {"messages": msgs, "tools": [{"type": "function", "function": {"name": "snapshot"}}]}


# --- completion spans -------------------------------------------------------------------------------------------------


def test_spans_run_from_marker_through_eos_inclusive():
    text = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nA<|im_end|>\n<|im_start|>assistant\nB<|im_end|>\n"
    spans = chk.qwen_completion_spans(text)
    assert [text[a:b] for a, b in spans] == [
        "<|im_start|>assistant\nA<|im_end|>",
        "<|im_start|>assistant\nB<|im_end|>",
    ]


def test_unterminated_turn_runs_to_end():
    text = "<|im_start|>assistant\nA"
    assert chk.qwen_completion_spans(text) == [(0, len(text))]


# --- row gate ---------------------------------------------------------------------------------------------------------


def test_clean_row_passes_with_parity():
    fails, st = chk.qwen_check_row(FakeQwenTok(), _row(), None, parity=True)
    assert fails == []
    assert st["trained"] > 0 and st["tokens"] > st["trained"]


def test_tool_calls_all_inside_trained_spans():
    # the system block's own <tool_call> example must not be counted as a call or flagged as outside the mask
    fails, _ = chk.qwen_check_row(FakeQwenTok(), _row(), None, parity=False)
    assert not any("tool call" in f for f in fails)


def test_unclosed_tool_call_in_user_text_fails_instead_of_hanging():
    row = _row()
    row["messages"].append({"role": "tool", "content": "page text with a stray <tool_call> tag"})
    fails, _ = chk.qwen_check_row(FakeQwenTok(), row, None, parity=False)
    assert any("unclosed" in f for f in fails)


def test_leaked_reasoning_is_a_failure():
    fails, _ = chk.qwen_check_row(FakeQwenTok(leak_think=True), _row(), None, parity=False)
    assert any("think" in f for f in fails)


def test_multi_user_row_breaks_serve_parity():
    # the turn before the last user query renders without the think block, which the serve prompt never produces
    fails, _ = chk.qwen_check_row(FakeQwenTok(), _row(extra_user=True), None, parity=True)
    assert any("not a prefix" in f for f in fails)


def test_normalised_multi_user_row_passes():
    row, changed = hfs.normalize_row(_row(extra_user=True))
    assert changed
    fails, _ = chk.qwen_check_row(FakeQwenTok(), row, None, parity=True)
    assert fails == []


def test_render_error_is_reported_not_raised():
    class Boom(FakeQwenTok):
        def apply_chat_template(self, *a, **k):
            raise ValueError("template refused")

    fails, st = chk.qwen_check_row(Boom(), _row(), None, parity=False)
    assert fails and "render failed" in fails[0] and st["tokens"] == 0


def test_inkling_path_still_default():
    # the Inkling marker and arg parser are untouched by the Qwen3.5 extension
    assert chk.MARKER == "<|message_model|>"
    msgs = chk.parse_args_inplace([{"role": "assistant", "tool_calls": [_call()], "content": None}])
    assert msgs[0]["tool_calls"][0]["function"]["arguments"] == {} and "content" not in msgs[0]


# --- normalisation ----------------------------------------------------------------------------------------------------


def test_single_query_row_is_untouched():
    row = _row()
    assert hfs.normalize_row(row) == (row, False)


def test_tool_response_user_turn_is_not_a_query():
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [_call()]},
        {"role": "user", "content": "<tool_response>\nok\n</tool_response>"},
        {"role": "assistant", "content": "done"},
    ]
    assert hfs.last_query_index(msgs) == 1
    assert hfs.normalize_row({"messages": msgs})[1] is False


def test_normalise_keeps_system_and_last_query_onward():
    row, changed = hfs.normalize_row(_row(extra_user=True))
    assert changed
    roles = [m["role"] for m in row["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    assert row["messages"][1]["content"] == "do it"


def test_normalise_preserves_tool_call_before_closing_pleasantry():
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "convert 100 USD to EUR"},
        {"role": "assistant", "content": "", "tool_calls": [_call()]},
        {"role": "tool", "tool_call_id": "1", "name": "tap", "content": '{"result": 92.5}'},
        {"role": "assistant", "content": "92.5 EUR."},
        {"role": "user", "content": "Thanks, that's all!"},
        {"role": "assistant", "content": "You're welcome!"},
    ]
    row, changed = hfs.normalize_row({"messages": msgs, "tools": []})
    assert changed
    roles = [m["role"] for m in row["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    assert row["messages"][1]["content"] == "convert 100 USD to EUR"
    assert row["messages"][2].get("tool_calls")
    fails, _ = chk.qwen_check_row(FakeQwenTok(), row, None, parity=True)
    assert fails == []


def test_prep_writes_files_and_manifest(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    for name in hfs.DATA_FILES:
        (src / name).write_text(json.dumps(_row(extra_user=True)) + "\n" + json.dumps(_row()) + "\n")
    (src / "manifest-mix.json").write_text("{}")
    assert hfs.main.__module__  # importable
    ns = type("A", (), {"src": str(src), "out": str(out)})
    assert hfs.cmd_prep(ns) == 0
    man = json.loads((out / "manifest-qwen35.json").read_text())
    assert man["files"]["train-mix.jsonl"] == {**man["files"]["train-mix.jsonl"], "rows": 2, "rows_changed": 1}
    assert len((out / "eval.jsonl").read_text().splitlines()) == 2


# --- launcher ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("run,timeout", [("smoke", "20m"), ("full-mix", "150m")])
def test_launch_cmd_is_hf_jobs_h200_private_bucket(run, timeout):
    cmd = hfs.launch_cmd(run)
    s = " ".join(cmd)
    assert "jobs run" in s and "--flavor h200" in s and f"--timeout {timeout}" in s
    assert "-s HF_TOKEN" in s and "HF_TOKEN=" not in s  # secret by name only
    assert f"hf://buckets/{hfs.BUCKET}:/bucket" in s and hfs.IMAGE in s
    assert f"HALO_SHA={hfs.HALO_SHA}" in s
    assert "modal" not in s.lower()


def test_smoke_runs_five_steps():
    assert "--max_steps=5" in hfs.RUNS["smoke"][1]


def test_job_script_traps_and_excludes_optimizer_state():
    sh = hfs.RUN_SFT_SH
    assert "trap sync_out EXIT" in sh and "TERM" in sh
    for f in ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json", "chat_template.jinja"):
        assert f in sh
    # whitelist copy: optimizer/scheduler/rng/scaler files are never named in KEEP
    keep = sh.split('KEEP="')[1].split('"')[0]
    for bad in ("optimizer.pt", "scheduler.pt", "rng_state", "scaler.pt"):
        assert bad not in keep
    assert "CUDA_VISIBLE_DEVICES=0" in sh and "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" in sh
    assert "gated_delta_backward.py" in sh  # fix verified after the overlay


# --- recipes ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name,dataset", [("500", "train-500.jsonl"), ("full-mix", "train-mix.jsonl")])
def test_recipes(name, dataset):
    yaml = pytest.importorskip("yaml")
    cfg = yaml.safe_load((REPO / "recipes" / f"phoneref-qwen35-4b-sft-{name}.yaml").read_text())
    assert cfg["model_name_or_path"] == "Qwen/Qwen3.5-4B" and cfg["text_only_model"] is True
    assert cfg["dataset"].endswith(dataset)
    assert cfg["assistant_message_template"] == "<|im_start|>assistant\n"
    assert cfg["train_on_completions_only"] and cfg["packing"] and cfg["max_length"] == 8192
    assert cfg["chat_template"].endswith("qwen3.5-native.jinja") and cfg["force_chat_template"] is True
    assert "reasoning_effort_field" not in cfg  # the Qwen3.5 template ignores it; thinking-off is in the template
    assert cfg["seed"] == 42 and cfg["data_seed"] == 42 and cfg["num_train_epochs"] == 1.0
    assert cfg["use_peft"] is True
