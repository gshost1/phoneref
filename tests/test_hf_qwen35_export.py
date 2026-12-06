"""Light tests for scripts/hf_qwen35_export.py + .sh: launch command, private-repo guards, arch check, shell safety."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import sys
import types

import pytest

REPO = Path(__file__).resolve().parents[1]
PY = REPO / "scripts" / "hf_qwen35_export.py"
SH = REPO / "scripts" / "hf_qwen35_export.sh"


def _load():
    spec = importlib.util.spec_from_file_location("hf_qwen35_export", PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["hf_qwen35_export"] = mod
    spec.loader.exec_module(mod)
    return mod


exp = _load()


def test_repos_are_private_targets_under_cioran123():
    assert set(exp.PRIVATE_REPOS) == {
        "cioran123/phoneref-qwen35-4b-sft-lora",
        "cioran123/phoneref-qwen35-4b-sft-gguf",
        "cioran123/phoneref-qwen35-4b-sft-bf16",
    }


def test_never_creates_a_public_repo():
    for path in (PY, SH):
        text = path.read_text()
        assert "private=False" not in text
        assert "--public" not in text
    assert "private=True" in PY.read_text()


def test_job_command_cheap_timeboxed_and_token_by_name_only():
    cmd = exp.job_command()
    assert cmd[cmd.index("--flavor") + 1] == "cpu-upgrade"
    timeout = cmd[cmd.index("--timeout") + 1]
    assert re.fullmatch(r"\d+m", timeout) and int(timeout[:-1]) <= 35
    # the secret is passed by name; a value would end up in shell history / process list
    assert cmd[cmd.index("-s") + 1] == "HF_TOKEN"
    assert not any(a.startswith("HF_TOKEN=") or a.startswith("hf_") for a in cmd)
    assert "--detach" in cmd
    vol = cmd[cmd.index("-v") + 1]
    assert vol == "hf://buckets/cioran123/phoneref-qwen35-sft:/bucket"
    assert cmd[-2:] == ["bash", "/bucket/inputs/export/hf_qwen35_export.sh"]


def test_launch_dry_run_submits_nothing(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(exp.subprocess, "run", lambda c, **k: calls.append(c) or types.SimpleNamespace(returncode=0))
    assert exp.main(["launch", "--dry-run"]) == 0
    assert len(calls) == 1 and "--dry-run" in calls[0]  # no bucket upload, only the dry-run job config


def test_assert_private_rejects_public_repo():
    api = types.SimpleNamespace(model_info=lambda r: types.SimpleNamespace(private=False))
    with pytest.raises(AssertionError):
        exp.assert_private(api, exp.REPO_LORA)
    exp.assert_private(types.SimpleNamespace(model_info=lambda r: types.SimpleNamespace(private=True)), exp.REPO_LORA)


def test_ensure_private_repo_refuses_unknown_repo():
    with pytest.raises(AssertionError):
        exp.ensure_private_repo("cioran123/something-else")


@pytest.mark.parametrize("kind", ["lora", "bf16", "gguf"])
def test_model_card(kind):
    card = exp.model_card(kind)
    assert card.startswith("---\nbase_model: Qwen/Qwen3.5-4B\n")
    assert "checkpoint-172" in card and "enable_thinking=False" in card


def test_architecture_supported(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"architectures": ["Qwen3_5ForCausalLM"]}))
    llama = tmp_path / "llama.cpp"
    (llama / "conversion").mkdir(parents=True)
    (llama / "convert_hf_to_gguf.py").write_text("# nothing here\n")
    assert exp.architecture_supported(cfg, llama) == ("Qwen3_5ForCausalLM", False)
    (llama / "conversion" / "qwen.py").write_text('@ModelBase.register("Qwen3_5ForCausalLM", "Qwen3_5TextModel")\n')
    assert exp.architecture_supported(cfg, llama) == ("Qwen3_5ForCausalLM", True)


def test_shortest_row_picks_shortest_tool_call_row(tmp_path):
    def row(text, call=True):
        a = {"role": "assistant", "content": "", **({"tool_calls": [{"function": {"name": "tap", "arguments": {}}}]} if call else {})}
        return {"messages": [{"role": "user", "content": text}, a]}

    data = tmp_path / "eval.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in [row("x" * 50), row("y" * 5, call=False), row("z" * 10)]) + "\n")
    assert exp.shortest_row(data, 10)["messages"][0]["content"] == "z" * 10


def test_parse_tool_arguments_turns_json_strings_into_dicts():
    msgs = [{"role": "assistant", "tool_calls": [{"function": {"name": "tap", "arguments": '{"ref": "@e1"}'}}]}, {"role": "user", "content": "x"}]
    out = exp.parse_tool_arguments(msgs)
    assert out[0]["tool_calls"][0]["function"]["arguments"] == {"ref": "@e1"}
    assert msgs[0]["tool_calls"][0]["function"]["arguments"] == '{"ref": "@e1"}'  # input untouched
    assert out[1] == msgs[1]


def test_first_tool_call_index_skips_plain_assistant_turns():
    msgs = [{"role": "user"}, {"role": "assistant", "content": "hi"}, {"role": "assistant", "tool_calls": [{}]}]
    assert exp.first_tool_call_index(msgs) == 2


def test_shell_script_parses_and_handles_review_findings():
    import subprocess

    assert subprocess.run(["bash", "-n", str(SH)]).returncode == 0
    sh = SH.read_text()
    assert "printf '%b' \"$NOTE\"" in sh  # a note starting with "- " must not be parsed as a printf option
    assert 'LLAMA_SHA=' in sh and "kill -0" in sh and "env -u HF_TOKEN" in sh


def test_shell_script_is_strict_and_always_uploads_log():
    sh = SH.read_text()
    assert "set -euo pipefail" in sh
    assert re.search(r"^trap on_exit EXIT$", sh, re.M)
    assert 'cp -f "$LOG" "$OUT/job.log"' in sh
    assert "set -x" not in sh and "echo \"$HF_TOKEN\"" not in sh
    # GGUF failing must not cost the LoRA / BF16 uploads: those stages run before it and are independent
    assert sh.index("run_stage 1_upload_lora") < sh.index("run_stage 3_upload_bf16") < sh.index("run_stage 4_gguf")
    assert "--no-mtp" in sh and "IQ4_XS" in sh and "Q4_K_M" in sh
