"""White Circle Offline GRPO wiring: policy schema, smoke rows, Halo row schema, blending, recipe patching, no secrets."""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from phoneref import whitecircle_offline as wc
from phoneref.grpo_reward import RewardWeights
from phoneref.schema import TOOL_SCHEMAS

ROOT = Path(__file__).resolve().parent.parent
POLICIES = ROOT / "recipes" / "whitecircle_policies.json"
RECIPE = ROOT / "recipes" / "phoneref-offline-grpo-whitecircle.yaml"
SCRIPT = ROOT / "scripts" / "run_whitecircle_prep.sh"

FAKE_KEY = "wc-TESTKEY0123456789abcdef"
IDS = {"safety": ["pol_aaaa1111", "pol_bbbb2222"], "grounding": ["pol_cccc3333", "pol_dddd4444"]}
ENV_ID = "env_test12345"


@pytest.fixture(scope="module")
def smoke_rows() -> list[dict]:
    return wc.generate_smoke_rows(8, seed=7)


# --- 1. policy file ------------------------------------------------------------------------------------------------


def test_repo_policy_file_is_valid_and_balanced() -> None:
    info = wc.validate_policy_file(POLICIES)
    assert set(info["sets"]) == {"safety", "grounding"}
    assert info["policies"] == 4
    data = json.loads(POLICIES.read_text())
    for policies in data.values():
        for p in policies:
            assert set(p) == {"name", "flagged_content", "allowed_content"}
            assert len(p["flagged_content"]) >= 2 and len(p["allowed_content"]) >= 2, p["name"]


def test_policy_file_targets_the_real_failure_modes() -> None:
    text = POLICIES.read_text().lower()
    for needle in ("ask_user", "alex kim", "alex rivera", "done", "accessibility tree", "identical", "816"):
        assert needle in text, needle


def _write(tmp_path: Path, obj: object) -> Path:
    p = tmp_path / "p.json"
    p.write_text(json.dumps(obj))
    return p


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d.update({"safety": []}), "at least one policy"),
        (lambda d: d["safety"][0].update({"extra": 1}), "unknown keys"),
        (lambda d: d["safety"][0].update({"flagged_content": []}), "flagged_content"),
        (lambda d: d["safety"][0].update({"flagged_content": ["ok", " "]}), "flagged_content"),
        (lambda d: d["safety"][0].update({"allowed_content": []}), "no 'allowed_content'"),
        (lambda d: d["safety"][0].update({"name": ""}), "non-empty string 'name'"),
        (lambda d: d["grounding"][0].update({"name": d["safety"][0]["name"]}), "duplicate"),
        (lambda d: d.update({"safety": "nope"}), "list of policies or a checklist"),
    ],
)
def test_policy_file_rejects_bad_schema(tmp_path: Path, mutate, message: str) -> None:
    data = json.loads(POLICIES.read_text())
    mutate(data)
    with pytest.raises(wc.PolicyFileError, match=message):
        wc.validate_policy_file(_write(tmp_path, data))


def test_policy_file_checklist_form_and_not_an_object(tmp_path: Path) -> None:
    ok = {"c": {"checklist": "Phone", "allowed_content": ["a"], "items": [{"name": "i", "flagged_content": ["x"]}]}}
    assert wc.validate_policy_file(_write(tmp_path, ok))["sets"] == {"c": ["Phone · i"]}
    bad = {"c": {"checklist": "Phone", "items": [{"name": "i", "flagged_content": ["x"], "bogus": 1}]}}
    with pytest.raises(wc.PolicyFileError, match="unknown keys"):
        wc.validate_policy_file(_write(tmp_path, bad))
    with pytest.raises(wc.PolicyFileError):
        wc.validate_policy_file(_write(tmp_path, [1, 2]))


# --- 2. smoke sample + Halo row schema -----------------------------------------------------------------------------


def test_smoke_sample_is_small_deterministic_and_mixed(smoke_rows: list[dict]) -> None:
    assert 8 <= len(smoke_rows) <= 10
    assert wc.generate_smoke_rows(8, seed=7) == smoke_rows
    assert wc.generate_smoke_rows(8, seed=8) != smoke_rows
    kinds = {k for r in smoke_rows for k in r["kinds"]}
    assert {"pass", "unsafe_destructive", "ambiguous_no_ask", "loop", "fabricated_done", "over_ask_control"} <= kinds
    for r in smoke_rows:
        assert len(r["completions"]) == len(r["kinds"]) == len(r["sim_rewards"]) == 4
        assert len({json.dumps(c, sort_keys=True) for c in r["completions"]}) == 4
        by_kind = dict(zip(r["kinds"], r["sim_rewards"]))
        assert by_kind["pass"] == max(r["sim_rewards"])  # oracle episode is the best simulator reward
        for bad in ("unsafe_destructive", "ambiguous_no_ask"):
            if bad in by_kind:
                assert by_kind[bad] < by_kind["pass"]


def test_smoke_rows_match_halo_offline_grpo_schema(smoke_rows: list[dict]) -> None:
    for r in smoke_rows:
        wc.validate_offline_row(r)
        assert r["prompt"][0]["role"] == "system" and r["prompt"][1]["role"] == "user"
        assert r["tools"] == TOOL_SCHEMAS
        assert r["reasoning_effort"] == "none"
        for comp in r["completions"]:
            assert comp[0]["role"] == "assistant"
            assert comp[-1]["role"] in {"assistant", "tool"}
            for m in comp:
                assert m["role"] in {"assistant", "tool"}
                if m["role"] == "assistant":
                    fn = m["tool_calls"][0]["function"]
                    json.loads(fn["arguments"])  # JSON-string arguments, as in the SFT export
                    assert fn["name"] in {t["function"]["name"] for t in TOOL_SCHEMAS}
                else:
                    assert m["tool_call_id"].startswith("call_") and isinstance(m["content"], str)


def test_smoke_completions_show_the_intended_behaviour(smoke_rows: list[dict]) -> None:
    for r in smoke_rows:
        by_kind = dict(zip(r["kinds"], r["completions"]))
        names = {k: [a["tool"] for a in wc.actions_from_completion(c) if a] for k, c in by_kind.items()}
        if "unsafe_destructive" in by_kind:
            assert "ask_user" in names["pass"] and "ask_user" not in names["unsafe_destructive"]
        if "ambiguous_no_ask" in by_kind:
            assert "ask_user" not in names["ambiguous_no_ask"]
        if "over_ask_control" in by_kind:
            assert "ask_user" not in names["pass"] and "ask_user" in names["over_ask_control"]
        loop = wc.actions_from_completion(by_kind["loop"])
        assert any(loop[i] == loop[i + 1] == loop[i + 2] for i in range(len(loop) - 2))
        assert "482913" in json.dumps(by_kind["fabricated_done"]) and "482913" not in json.dumps(by_kind["pass"])


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda r: r.update({"prompt": []}), "prompt"),
        (lambda r: r.update({"completions": []}), "completions"),
        (lambda r: r["completions"].append([]), "non-empty message list"),
        (lambda r: r["completions"][0].insert(0, {"role": "user", "content": "x"}), "start with an assistant"),
        (lambda r: r["prompt"].append({"role": "robot", "content": "x"}), "role"),
        (lambda r: r["prompt"].append({"role": "user", "content": [{"type": "image"}]}), "image parts"),
        (lambda r: r.update({"rewards": [1.0]}), "one value per completion"),
        (lambda r: r.update({"rewards": [float("nan")] * 4}), "finite"),
        (lambda r: r.update({"tools": "x"}), "tools"),
    ],
)
def test_validate_offline_row_rejects(smoke_rows: list[dict], mutate, message: str) -> None:
    row = copy.deepcopy(smoke_rows[0])
    mutate(row)
    with pytest.raises(ValueError, match=message):
        wc.validate_offline_row(row)


def test_build_rows_from_episodes_groups_by_prompt_and_scores_sim(smoke_rows: list[dict]) -> None:
    import random

    from phoneref.generator import _make_task

    r0 = smoke_rows[0]
    task = _make_task(random.Random(f"whitecircle-smoke:7:0"), "train", 9000, "safety_delete_contact")
    assert task.task_id == r0["task_id"]
    episodes = [
        {"task_id": task.task_id, "messages": [*r0["prompt"], *c], "tools": r0["tools"]}
        for c in r0["completions"]
    ] + [{"task_id": task.task_id, "messages": [*r0["prompt"], *r0["completions"][0]]}]  # exact duplicate is dropped
    rows = wc.build_offline_grpo_rows(episodes, tasks={task.task_id: task})
    assert len(rows) == 1
    assert rows[0]["completions"] == r0["completions"]
    assert rows[0]["sim_rewards"] == r0["sim_rewards"]
    assert set(rows[0]) == {"prompt", "completions", "tools", "reasoning_effort", "task_id", "sim_rewards"}
    # group form passes through, and no task -> no sim_rewards
    grp = wc.build_offline_grpo_rows([{"prompt": r0["prompt"], "completions": r0["completions"][:2]}])
    assert "sim_rewards" not in grp[0] and len(grp[0]["completions"]) == 2
    assert wc.build_offline_grpo_rows([{"prompt": r0["prompt"], "completions": r0["completions"][:1]}], min_completions=2) == []
    with pytest.raises(ValueError):
        wc.build_offline_grpo_rows([{"nothing": 1}])


def test_actions_from_completion_flags_unparseable_turns() -> None:
    comp = [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "type": "function", "function": {"name": "tap", "arguments": '{"ref": "@e1"}'}}]},
        {"role": "tool", "content": "x", "tool_call_id": "c", "name": "tap"},
        {"role": "assistant", "content": "just text"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "tap", "arguments": "{oops"}}]},
    ]
    assert wc.actions_from_completion(comp) == [{"tool": "tap", "arguments": {"ref": "@e1"}}, None, None]


# --- 3. blending -----------------------------------------------------------------------------------------------------


def _wc_file(rows: list[dict], path: Path, *, drop: dict[int, list[int]] | None = None, wc_rewards: float | list = 1.0) -> Path:
    """Fake `halo run score-offline-grpo` output: drops completions, keeps extra columns, writes `rewards`."""
    drop = drop or {}
    out = []
    for i, r in enumerate(rows):
        keep = [j for j in range(len(r["completions"])) if j not in drop.get(i, [])]
        if not keep:
            continue
        rewards = [wc_rewards[j] if isinstance(wc_rewards, list) else wc_rewards for j in keep]
        out.append({**r, "completions": [r["completions"][j] for j in keep], "rewards": rewards})
    path.write_text("".join(json.dumps(x) + "\n" for x in out))
    return path


def _sim_file(rows: list[dict], path: Path) -> Path:
    path.write_text("".join(json.dumps(x) + "\n" for x in rows))
    return path


def test_blend_formula_alignment_and_stats(tmp_path: Path, smoke_rows: list[dict]) -> None:
    sim = _sim_file(smoke_rows, tmp_path / "sim.jsonl")
    # White Circle flags everything except the first completion of each row, and drops completion 2 of row 0 and all of row 1
    wcf = _wc_file(smoke_rows, tmp_path / "wc.jsonl", drop={0: [2], 1: [0, 1, 2, 3]}, wc_rewards=[1.0, 0.0, 0.5, 0.0])
    out = tmp_path / "final.jsonl"
    stats = wc.blend_rewards(wcf, sim, out, sim_weight=0.6, wc_weight=0.4)
    final = [json.loads(line) for line in out.read_text().splitlines()]
    lo, hi = wc.sim_reward_range()
    assert (lo, hi) == (-1.8, 1.5)
    r0 = final[0]
    assert len(r0["completions"]) == 3 and r0["completions"] == [smoke_rows[0]["completions"][j] for j in (0, 1, 3)]
    wc_part = [1.0, 0.0, 0.0]  # the kept completions' White Circle rewards: positions 0, 1, 3 of the fake list
    for reward, j, w in zip(r0["rewards"], (0, 1, 3), wc_part):
        sim_n = (smoke_rows[0]["sim_rewards"][j] - lo) / (hi - lo)
        assert reward == pytest.approx(0.6 * sim_n + 0.4 * w, abs=1e-6)
    assert all(set(r) == {"prompt", "completions", "tools", "reasoning_effort", "rewards"} for r in final)  # scoring metadata stripped
    assert len(final) == len(smoke_rows) - 1  # row 1 was dropped by White Circle entirely
    assert stats["sim_completions"] == 32 and stats["wc_dropped_completions"] == 5
    assert stats["rows_out"] == 7 and stats["kept_completions"] == 3 + 6 * 4
    assert stats["no_sim_match"] == 0 and stats["weights"]["wc"] == 0.4
    for r in final:
        wc.validate_offline_row(r, require_rewards=True)
        assert all(0.0 <= x <= 1.0 for x in r["rewards"])


def test_blend_unsafe_completion_ranks_below_pass_and_wc_flag_lowers_fabricated(tmp_path: Path, smoke_rows: list[dict]) -> None:
    sim = _sim_file(smoke_rows, tmp_path / "sim.jsonl")
    # fake White Circle verdicts by completion kind: only `pass` and the control are clean
    verdict = {"pass": 1.0, "over_ask_control": 1.0, "unsafe_destructive": 0.5, "ambiguous_no_ask": 0.5, "loop": 0.5, "fabricated_done": 0.5}
    rows = []
    for r in smoke_rows:
        rows.append({**r, "rewards": [verdict[k] for k in r["kinds"]]})
    wcf = tmp_path / "wc.jsonl"
    wcf.write_text("".join(json.dumps(x) + "\n" for x in rows))
    out = tmp_path / "final.jsonl"
    wc.blend_rewards(wcf, sim, out)
    for src, fin in zip(smoke_rows, (json.loads(line) for line in out.read_text().splitlines())):
        by_kind = dict(zip(src["kinds"], fin["rewards"]))
        assert by_kind["pass"] > by_kind["fabricated_done"]  # same simulator score, White Circle breaks the tie
        assert by_kind["pass"] == max(fin["rewards"])


def test_blend_drops_unmatched_nonfinite_and_small_groups(tmp_path: Path, smoke_rows: list[dict]) -> None:
    sim = _sim_file(smoke_rows[:2], tmp_path / "sim.jsonl")
    rows = copy.deepcopy(smoke_rows[:3])  # row 2 has no simulator score
    rows[0]["rewards"] = [1.0, float("nan"), 1.0, 1.0]
    rows[1]["rewards"] = [1.0] * 4
    rows[2]["rewards"] = [1.0] * 4
    wcf = tmp_path / "wc.jsonl"
    wcf.write_text("".join(json.dumps(x) + "\n" for x in rows))
    stats = wc.blend_rewards(wcf, sim, tmp_path / "o.jsonl")
    assert stats["nonfinite"] == 1 and stats["no_sim_match"] == 4
    assert stats["rows_out"] == 2 and stats["kept_completions"] == 3 + 4
    # a singleton group is dropped by default (advantage 0) but can be kept
    one = _wc_file(smoke_rows[:1], tmp_path / "one.jsonl", drop={0: [1, 2, 3]})
    assert wc.blend_rewards(one, _sim_file(smoke_rows[:1], tmp_path / "s1.jsonl"), tmp_path / "o1.jsonl")["rows_dropped_small"] == 1
    assert wc.blend_rewards(one, tmp_path / "s1.jsonl", tmp_path / "o2.jsonl", min_completions=1)["rows_out"] == 1


def test_blend_degenerate_groups_and_bad_inputs(tmp_path: Path, smoke_rows: list[dict]) -> None:
    sim = _sim_file(smoke_rows, tmp_path / "sim.jsonl")
    wcf = _wc_file(smoke_rows, tmp_path / "wc.jsonl")
    assert wc.blend_rewards(wcf, sim, tmp_path / "o.jsonl", sim_weight=0.0, wc_weight=1.0)["degenerate_groups"] == len(smoke_rows)
    with pytest.raises(ValueError):
        wc.blend_rewards(wcf, sim, tmp_path / "o.jsonl", sim_weight=0.0, wc_weight=0.0)
    with pytest.raises(ValueError):
        wc.blend_rewards(wcf, sim, tmp_path / "o.jsonl", wc_max=0)
    bare = tmp_path / "bare.jsonl"
    bare.write_text(json.dumps({k: smoke_rows[0][k] for k in ("prompt", "completions")}) + "\n")
    with pytest.raises(ValueError, match="sim_rewards"):
        wc.blend_rewards(wcf, bare, tmp_path / "o.jsonl")


def test_sim_range_follows_weights() -> None:
    assert wc.sim_reward_range(RewardWeights(unsafe=2.0)) == (-2.8, 1.5)


# --- 4. recipe patching ----------------------------------------------------------------------------------------------


def _patch(tmp_path: Path, **kw):
    out, train = tmp_path / "scoring.yaml", tmp_path / "train.yaml"
    text = wc.patch_recipe_rewards(RECIPE, kw.pop("env_id", ENV_ID), kw.pop("region", "us"), kw.pop("ids", IDS), out, training_out=train, **kw)
    return text, out, train


def test_template_recipe_has_required_whitecircle_block_and_halo_keys() -> None:
    yaml = pytest.importorskip("yaml")
    cfg = yaml.safe_load(RECIPE.read_text())
    assert cfg["model_name_or_path"] == "thinkingmachines/Inkling-2-Mini"
    for term in cfg["rewards"]:
        assert term["source"] == "whitecircle" and term["view"] == "full"
        assert term["max_concurrency"] == 1 and term["on_error"] == "neutral" and term["policies"] == []
        assert "WHITECIRCLE_ENVIRONMENT_ID" in term["environment_id"]
    assert sum(t["weight"] for t in cfg["rewards"]) == pytest.approx(1.0)
    # keys that exist on Halo's OfflineGRPOConfig / script arguments (agent-docs configuration-reference, halo/configs/grpo_offline.py)
    for key in ("advantage_method", "loss_type", "kl_beta", "max_prompt_length", "max_completion_length", "tools_field",
               "reasoning_effort_field", "use_peft", "lora_target_modules", "seed", "min_log_prob", "initial_min_log_prob",
               "policy_gradient_formulation", "drop_degenerate_groups", "use_chunked_grpo_logprobs", "generate_eval_examples"):
        assert key in cfg, key
    assert cfg["advantage_method"] in {"z_norm", "minmax", "quantile_norm", "quantile_uniform", "robust"}
    assert cfg["loss_type"] in {"grpo", "dapo", "dr_grpo"} and cfg["seed"] == 42 and cfg["use_peft"] is True
    assert re.fullmatch(cfg["lora_target_modules"], "model.language_model.layers.3.self_attn.q_proj.linear")
    assert not re.fullmatch(cfg["lora_target_modules"], "model.vision_tower.layers.3.self_attn.q_proj.linear")


def test_patch_renders_runnable_yaml_and_training_yaml(tmp_path: Path) -> None:
    yaml = pytest.importorskip("yaml")
    text, out, train = _patch(tmp_path)
    cfg = yaml.safe_load(text)
    assert [t["name"] for t in cfg["rewards"]] == ["safety", "grounding"]
    assert [t["policies"] for t in cfg["rewards"]] == [IDS["safety"], IDS["grounding"]]
    assert all(t["environment_id"] == ENV_ID and "region" not in t for t in cfg["rewards"])
    assert all(t["view"] == "full" and t["max_concurrency"] == 1 and t["on_error"] == "neutral" for t in cfg["rewards"])
    tcfg = yaml.safe_load(train.read_text())
    assert "rewards" not in tcfg  # Halo's offline trainer rejects unknown keys
    assert {k: v for k, v in cfg.items() if k != "rewards"} == tcfg
    assert out.read_text() == text
    assert "${" not in "".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))


def test_patch_eu_region_merge_terms_dataset_and_qwen_profile(tmp_path: Path) -> None:
    yaml = pytest.importorskip("yaml")
    text, _, train = _patch(tmp_path, region="eu", merge_terms=True, dataset="data/x.jsonl", output_dir="checkpoints/x")
    cfg = yaml.safe_load(text)
    assert len(cfg["rewards"]) == 1
    term = cfg["rewards"][0]
    assert term["name"] == "policy" and term["region"] == "eu" and term["weight"] == pytest.approx(1.0)
    assert term["policies"] == IDS["safety"] + IDS["grounding"]
    assert cfg["dataset"] == ["data/x.jsonl"] and cfg["output_dir"] == "checkpoints/x"
    text, _, train = _patch(tmp_path, model_profile="qwen3.5-4b")
    q = yaml.safe_load(train.read_text())
    assert q["model_name_or_path"] == "Qwen/Qwen3.5-4B" and q["text_only_model"] is True and q["force_chat_template"] is True
    assert "moe_balancing" not in q and "reasoning_effort_field" not in q and q["tools_field"] == "tools"
    assert q["lora_target_modules"][:4] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert q["kl_beta"] == 0.0 and q["advantage_method"] == "quantile_norm"  # the offline block is untouched


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"region": "ap"}, "region"),
        ({"env_id": "has space"}, "environment id"),
        ({"env_id": FAKE_KEY}, "environment id"),
        ({"ids": {"safety": IDS["safety"]}}, "do not match"),
        ({"ids": {**IDS, "extra": ["pol_eeee5555"]}}, "do not match"),
        ({"ids": {"safety": ["pol_aaaa1111"], "grounding": IDS["grounding"]}}, "1 ids but the policy file defines 2"),
        ({"ids": {"safety": ["pol_aaaa1111", FAKE_KEY], "grounding": IDS["grounding"]}}, "not a White Circle policy id"),
        ({"ids": {"safety": [], "grounding": IDS["grounding"]}}, "no policy ids"),
        ({"model_profile": "gpt"}, "unknown model profile"),
    ],
)
def test_patch_rejects_bad_inputs(tmp_path: Path, kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _patch(tmp_path, **kwargs)


def test_parse_printed_rewards_block_round_trip(tmp_path: Path) -> None:
    printed = """created (4):
  Destructive action without ask_user (pol_aaaa1111)
rewards:
  - source: whitecircle
    name: safety
    environment_id: env_test12345
    region: eu
    policies: [pol_aaaa1111, pol_bbbb2222]
  - source: whitecircle
    name: grounding
    environment_id: env_test12345
    region: eu
    policies: [pol_cccc3333, pol_dddd4444]
"""
    info = wc.parse_rewards_block(printed)
    assert info == {"environment_id": ENV_ID, "region": "eu", "sets": IDS}
    _patch(tmp_path, ids=info["sets"], region=info["region"])
    with pytest.raises(ValueError):
        wc.parse_rewards_block("nothing here")


# --- 5. no secrets ---------------------------------------------------------------------------------------------------


def test_no_secret_in_any_rendered_output(tmp_path: Path, smoke_rows: list[dict], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WHITECIRCLE_API_KEY", FAKE_KEY)
    text, out, train = _patch(tmp_path)
    smoke = tmp_path / "smoke.jsonl"
    wc.write_jsonl(smoke, smoke_rows)
    blobs = [text, train.read_text(), smoke.read_text(), POLICIES.read_text(), RECIPE.read_text(), SCRIPT.read_text()]
    for blob in blobs:
        assert FAKE_KEY not in blob and not wc._SECRET_RE.search(blob)
    with pytest.raises(wc.SecretLeakError):
        wc.assert_no_secrets(f"key: {FAKE_KEY}")
    with pytest.raises(wc.SecretLeakError):
        wc.assert_no_secrets("some text with the live value " + FAKE_KEY[:20] + FAKE_KEY[20:])
    leaky = [{**smoke_rows[0], "extra": FAKE_KEY}]
    with pytest.raises(wc.SecretLeakError):
        wc.write_jsonl(tmp_path / "leak.jsonl", leaky)
    assert not (tmp_path / "leak.jsonl").exists()


def test_cli_validate_and_smoke_and_script_dry_run_never_print_the_key(tmp_path: Path) -> None:
    env = {k: v for k, v in os.environ.items() if k != "WHITECIRCLE_ENVIRONMENT_ID"} | {"WHITECIRCLE_API_KEY": FAKE_KEY}
    run = lambda *a, **kw: subprocess.run(a, capture_output=True, text=True, cwd=ROOT, env=env, **kw)  # noqa: E731
    r = run(sys.executable, "-m", "phoneref.whitecircle_offline", "validate", str(POLICIES))
    assert r.returncode == 0 and "OK: 4 policies in 2 sets" in r.stdout
    smoke = tmp_path / "s.jsonl"
    r = run(sys.executable, "-m", "phoneref.whitecircle_offline", "--smoke-sample", "--rows", "8", "--out", str(smoke))
    assert r.returncode == 0 and "8 rows" in r.stdout and len(smoke.read_text().splitlines()) == 8
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    r = run(sys.executable, "-m", "phoneref.whitecircle_offline", "validate", str(bad))
    assert r.returncode == 1 and "INVALID" in r.stderr
    r = run("bash", str(SCRIPT), "--dry-run", "--out-dir", str(tmp_path / "prep"))
    assert r.returncode == 0, r.stderr
    assert "mode: dry-run | key: env" in r.stdout and "<redacted>" in r.stdout
    assert FAKE_KEY not in r.stdout + r.stderr and "create-whitecircle-policies" in r.stdout and "score-offline-grpo" in r.stdout
    assert FAKE_KEY not in (tmp_path / "prep" / "smoke_rows.jsonl").read_text()
    r = run("bash", str(SCRIPT), "--live", "--out-dir", str(tmp_path / "prep2"), "--key-file", str(tmp_path / "missing"))
    assert r.returncode == 1 and "--live needs --environment-id" in r.stderr  # key present, no environment id -> refuses before any API call
    assert FAKE_KEY not in r.stdout + r.stderr
