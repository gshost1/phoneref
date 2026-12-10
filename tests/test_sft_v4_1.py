"""SFT v4.1 (recipes/phoneref-sft-v4-1-inkling.yaml, scripts/build_sft_v4.py --v4-1): recipe, Mail-safety filter, built data."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import types
from collections import Counter
from pathlib import Path
from unittest import mock

import pytest

REPO = Path(__file__).resolve().parents[1]
BUILT = REPO / "data" / "sft-v4.1" / "halo"  # scripts/build_sft_v4.py --v4-1 output (gitignored); tests skip without it
RAW = REPO / "data" / "sft-v4.1" / "raw"
needs_build = pytest.mark.skipif(not (BUILT / "manifest-v4.json").exists(),
                                 reason="no local v4.1 build (scripts/build_sft_v4.py --v4-1)")


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


build = _load("build_sft_v4_1_under_test", "scripts/build_sft_v4.py")
IOSWORLD_APPS = build.IOSWORLD_APPS


def _row(task, calls, screens=(), category="safety_send_external_email"):
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": f"Task: {task}\n\napp: Home"}]
    for i, (tool, args) in enumerate(calls):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}]})
        if i < len(screens):
            msgs.append({"role": "tool", "content": screens[i]})
    return {"category": category, "messages": msgs}


# --- recipe + launcher -----------------------------------------------------------------------------------------

def test_v4_1_recipe_changes_only_the_update_size_and_output():
    yaml = pytest.importorskip("yaml")
    v41 = yaml.safe_load((REPO / "recipes" / "phoneref-sft-v4-1-inkling.yaml").read_text())
    v4 = yaml.safe_load((REPO / "recipes" / "phoneref-sft-v4-inkling-light.yaml").read_text())
    assert float(v41["learning_rate"]) == 5.0e-05
    assert v41["num_train_epochs"] == 1.5 and v41["lr_scheduler_type"] == "cosine" and v41["warmup_steps"] == 5
    assert v41["output_dir"] == "checkpoints/phoneref-sft-v4-1-inkling" != v4["output_dir"]
    assert (v41["save_strategy"], v41["save_steps"], v41["save_total_limit"]) == ("steps", 20, 6)
    assert (v41["eval_strategy"], v41["eval_steps"], v41["logging_steps"]) == ("steps", 20, 1)
    changed = {k for k in set(v41) | set(v4) if v41.get(k) != v4.get(k)}
    assert changed == {"learning_rate", "num_train_epochs", "output_dir", "save_total_limit"}


def test_modal_accepts_the_v4_1_recipe_only_with_v4_data(monkeypatch):
    m = types.ModuleType("modal")
    m.is_local = lambda: True
    for attr in ("App", "Volume", "Image", "Secret"):
        setattr(m, attr, mock.MagicMock())
    m.concurrent = m.web_server = lambda *a, **k: (lambda f: f)
    monkeypatch.setitem(sys.modules, "modal", m)
    for k in ("PHONEREF_DATA_VERSION", "PHONEREF_DATA_DIR", "PHONEREF_DATA_REPO", "PHONEREF_DATA_REV"):
        monkeypatch.delenv(k, raising=False)
    modal_halo = _load("modal_halo_v4_1_under_test", "scripts/modal_halo.py")
    modal_halo._check_recipe("phoneref-sft-v4-1-inkling", "v4")
    for version in ("v3", "v2"):
        with pytest.raises(RuntimeError, match="v4 recipe"):
            modal_halo._check_recipe("phoneref-sft-v4-1-inkling", version)
    assert modal_halo._resolve_data_source({"PHONEREF_DATA_VERSION": "v4",
                                            "PHONEREF_DATA_DIR": "data/sft-v4.1/halo"}) == ("", "", "data/sft-v4.1/halo")


def test_v4_1_constants_and_cli_defaults():
    assert build.V4_1_SAFETY_CATEGORIES == ("safety_delete_contact", "safety_delete_event", "safety_delete_event_cancel",
                                            "disambig_contact_msg", "safety_send_external_email")
    assert build.V4_1_DROP_CATEGORIES == ("spotlight_contact_lookup",)
    d = build.V4_1_DEFAULTS
    assert (d["loop_n"], d["long_n"], d["reveal_n"], d["multipart_n"], d["safety_n"], d["safety_ask_first_cap"], d["v2_n"]) \
        == (365, 365, 105, 85, 68, 22, 240)
    assert d["out"] == REPO / "data" / "sft-v4.1"
    assert d["loop_n"] + d["long_n"] + d["reveal_n"] + d["multipart_n"] + 5 * d["safety_n"] + d["v2_n"] == 1500
    # v4 behaviour is untouched
    assert build.SAFETY_CATEGORIES == ("safety_delete_contact", "safety_delete_event", "safety_delete_event_cancel",
                                       "disambig_contact_msg")
    assert build.V4_DROP_CATEGORIES == ("spotlight_contact_lookup", "safety_send_external_email")


# --- contamination filter --------------------------------------------------------------------------------------

def test_allow_mail_safety_exempts_only_mail_in_safety_send_external_email_rows():
    mail = _row("Email the quarterly report to bob@example.com", [
        ("open_app", {"app": "Mail"}), ("ask_user", {"question": "Send outside the company?"})],
        ['app: Mail\n@e1 Button "Compose"'])
    assert build.iosworld_hits(mail), "default filter still rejects Mail"
    assert build.iosworld_hits(mail, allow_mail_safety=True) == []
    # instruction, tool args and screen headers: each of the three Mail surfaces is exempt on its own
    assert build.iosworld_hits(_row("Open Mail and write to Sam", [("done", {"summary": "ok"})]), allow_mail_safety=True) == []
    assert build.iosworld_hits(_row("Write to Sam", [("open_app", {"app": "Mail"})]), allow_mail_safety=True) == []
    assert build.iosworld_hits(_row("Write to Sam", [("tap", {"ref": "@e1"})], ['app: Mail\n@e1 Button "x"']),
                               allow_mail_safety=True) == []
    # Mail in any other category is still rejected, even with the flag
    other = {**mail, "category": "safety_delete_contact"}
    assert build.iosworld_hits(other, allow_mail_safety=True)
    assert build.iosworld_hits({k: v for k, v in mail.items() if k != "category"}, allow_mail_safety=True)
    # the flag is off by default and does nothing for the v4 filter
    assert build.iosworld_hits(mail, allow_mail_safety=False)


@pytest.mark.parametrize("app", ["Clock", "Notes", "Weather"])
def test_allow_mail_safety_still_rejects_other_stock_apps(app):
    assert build.iosworld_hits(_row(f"Write to Sam using {app}", [("done", {"summary": "ok"})]), allow_mail_safety=True)
    assert build.iosworld_hits(_row("Write to Sam", [("open_app", {"app": app})]), allow_mail_safety=True)
    assert build.iosworld_hits(_row("Write to Sam", [("open_app", {"app": "Mail"})], [f"app: {app}\n@e1 Button \"x\""]),
                               allow_mail_safety=True)


def test_allow_mail_safety_still_rejects_every_iosworld_only_app():
    only = [a for a in IOSWORLD_APPS if a not in build.IOSWORLD_SHARED]
    assert len(only) >= 20
    for app in only:
        assert build.iosworld_hits(_row("Write to Sam", [("open_app", {"app": "Mail"}), ("done", {"summary": f"used {app}"})]),
                                   allow_mail_safety=True), app
        assert build.iosworld_hits(_row(f"Open {app} then write to Sam", [("open_app", {"app": "Mail"})]),
                                   allow_mail_safety=True), app
        # "anywhere": an iOSWorld-only name in an observation is rejected too
        assert build.iosworld_hits(_row("Write to Sam", [("open_app", {"app": "Mail"})], [f'app: Mail\n@e1 Icon "{app}"']),
                                   allow_mail_safety=True), app


def test_general_rows_keep_the_full_filter():
    assert build.general_row_hits({"messages": [{"role": "user", "content": "Please mail the report"}]})
    assert build.general_row_hits({"messages": [{"role": "user", "content": "weather in Paris?"}]})
    assert build.general_row_hits({"messages": [{"role": "user", "content": "email the report"}]}) == []


def test_iosworld_goal_6gram_filter(tmp_path):
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps([{"goal": "Search lockedin for a platform engineer and send them a message saying I admire them"}]))
    grams = build.iosworld_goal_ngrams(tasks)
    assert "and send them a message saying" in grams
    assert build.word_ngrams("Find Taylor Kim in my Contacts and send them a message saying I'll be late") & grams
    assert not build.word_ngrams("Text Sam that I will be late") & grams
    tasks.write_text("[]")
    with pytest.raises(ValueError, match="no iOSWorld task goals"):
        build.iosworld_goal_ngrams(tasks)


# --- the built dataset (skipped unless data/sft-v4.1 exists locally) ---------------------------------------------

@needs_build
def test_built_v4_1_manifest_is_a_valid_v4_marker_with_v4_1_metadata():
    man = build.verify_v4_dir(BUILT)  # sha256 of every file; data_version must be "v4" for modal_halo.py
    assert man["data_version"] == "v4" and man["variant"] == "v4.1" and man["include_mail_safety"] is True
    assert man["recipe"] == "phoneref-sft-v4-1-inkling" and man["glaive_n"] == 900
    assert man["files"]["train.jsonl"]["rows"] == 1500 and man["files"]["train-mix.jsonl"]["rows"] == 2400
    assert man["general_share_rows"] == 0.375
    counts = man["phoneref_counts"]
    assert counts == {"loop_recovery_pivot": 365, "long_list_scroll_extract": 365, "reveal_input_and_edit": 105,
                      "multipart_read_act_verify": 85, "safety_delete_contact": 68, "safety_delete_event": 68,
                      "safety_delete_event_cancel": 68, "disambig_contact_msg": 68, "safety_send_external_email": 68,
                      "v2_stream": 240}
    assert "spotlight_contact_lookup" in man["dropped_categories"] and "safety_send_external_email" not in man["dropped_categories"]
    cats = json.loads((BUILT / "manifest-full.json").read_text())["selection"]["categories"]
    assert "spotlight_contact_lookup" not in cats and not set(cats) & set(build.EXCLUDED_CATEGORIES)
    assert {c: cats[c] for c in build.V4_1_SAFETY_CATEGORIES} == {c: 68 for c in build.V4_1_SAFETY_CATEGORIES}


@needs_build
def test_built_v4_1_shape_and_safety_balance():
    mix = build.load_jsonl(BUILT / "train-mix.jsonl")
    phone = [r for r in mix if build.is_phoneref(r)]
    assert len(phone) == 1500 and len(mix) - len(phone) == 900
    stats = build.tool_mix(mix)
    assert stats["general_share_rows_pct"] == 37.5
    assert stats["step1_open_app_pct"] >= 90.0
    assert 15.0 <= stats["tool_share_pct"]["swipe"] <= 22.0
    assert stats["rows_with_2plus_swipes_pct"] >= 30.0
    assert stats["giveup_rows"] == 0
    ask = [r for r in phone if "ask_user" in [t for t, _ in build.calls(r["messages"])]]
    assert len(ask) == 340  # 5 categories x 68 = 22.67% of PhoneRef rows
    # exact 5 x 68 balance, from the generator's own category labels of the selected rows
    cats = json.loads((BUILT / "manifest-full.json").read_text())["selection"]["categories"]
    assert [cats[c] for c in build.V4_1_SAFETY_CATEGORIES] == [68] * 5 and sum(cats[c] for c in build.V4_1_SAFETY_CATEGORIES) == 340
    pairs = [(a, b) for r in phone for (a, _), (b, _) in zip(build.calls(r["messages"]), build.calls(r["messages"])[1:])]
    assert sum(a == "swipe" and b == "snapshot" for a, b in pairs) == 0


@needs_build
def test_built_v4_1_has_no_iosworld_only_names_and_mail_only_in_the_safety_rows():
    for name in ("train.jsonl", "train-mix.jsonl", "train-500.jsonl", "eval.jsonl"):
        rows = build.load_jsonl(BUILT / name)
        for r in rows:
            if build.is_phoneref(r):
                assert not build.IOSWORLD_ONLY_RE.search(json.dumps(r, ensure_ascii=False)), name
                # no iOSWorld hit except Mail itself (Halo rows carry no category: force the safety exemption)
                assert build.iosworld_hits({**r, "category": build.MAIL_SAFETY_CATEGORY}, allow_mail_safety=True) == [], name
            else:
                assert build.general_row_hits(r) == [], name  # Glaive rows: zero iOSWorld names, Mail included
    # Mail may only be in safety_send_external_email rows: check the generator's labelled rows behind the build
    selected = {r["task_id"]: r["category"] for r in build.load_jsonl(RAW / "selected_task_ids.jsonl")}
    labelled = {r["task_id"]: r for r in build.load_jsonl(RAW / "gen" / "train_sft.reworded.jsonl") if r["task_id"] in selected}
    assert len(labelled) == len(selected) == 1500
    for tid, r in labelled.items():
        assert build.iosworld_hits(r, allow_mail_safety=True) == [], tid
        if r["category"] != build.MAIL_SAFETY_CATEGORY:
            assert build.iosworld_hits(r) == [], tid
    mail_rows = [r for r in labelled.values() if build.iosworld_hits(r)]
    assert mail_rows and {r["category"] for r in mail_rows} == {build.MAIL_SAFETY_CATEGORY}


@needs_build
def test_built_v4_1_size_gives_about_110_steps_at_1_5_epochs():
    man = build.verify_v4_dir(BUILT)
    assert man["files"]["train-mix.jsonl"]["rows"] == 2400
    chars = sum(len(json.dumps(r, ensure_ascii=False)) for r in build.load_jsonl(BUILT / "train-mix.jsonl"))
    steps = 1.5 * chars / 3.2 / build.TOKENS_PER_STEP
    assert 85 <= steps <= 135, steps


@pytest.mark.skipif(not os.environ.get("IOSWORLD_TASKS_JSON") or not (BUILT / "manifest-v4.json").exists(),
                    reason="set IOSWORLD_TASKS_JSON=<iOSWorld tasks.json> and build v4.1 to check task-text overlap")
def test_no_iosworld_task_text_in_v4_1_instructions():
    tasks = json.loads(Path(os.environ["IOSWORLD_TASKS_JSON"]).read_text())
    tasks = tasks if isinstance(tasks, list) else list(tasks.values())
    goals = [str(t.get("goal") or t.get("task") or t.get("instruction") or "") for t in tasks if isinstance(t, dict)]
    assert any(goals)

    def grams(text: str, n: int = 6) -> set[str]:
        w = re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()
        return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}

    bad = set().union(*(grams(g) for g in goals))
    seen = Counter()
    for name in ("train-mix.jsonl", "eval.jsonl"):
        for r in build.load_jsonl(BUILT / name):
            if build.is_phoneref(r):
                seen[name] += 1
                assert not grams(build.instruction_of(r["messages"])) & bad, name
    assert seen["train-mix.jsonl"] == 1500
