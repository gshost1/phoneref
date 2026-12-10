"""SFT v4 "Inkling-light": de-poisoned v3, loop-recovery pivots, long-list extraction, zero iOSWorld overlap, recipe."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

from phoneref.generator import (
    V3_CATEGORIES,
    V4_CATEGORIES,
    V4_CATEGORY_COUNTS,
    V4_EXCLUDED_CATEGORIES,
    generate_dataset,
    solve_task_optimally,
    v4_category_counts,
)
from phoneref.iosworld_adapter import IOSWORLD_APPS
from phoneref.sim.simulator import is_placeholder_value

REPO = Path(__file__).resolve().parents[1]
BUILT = REPO / "data" / "sft-v4" / "halo"  # scripts/build_sft_v4.py output (gitignored); tests skip without it
_LINE = re.compile(r'^(@e\d+) (\w+) "((?:[^"\\]|\\.)*)"(?: val="((?:[^"\\]|\\.)*)")?', re.M)
_IOSWORLD_RE = re.compile(r"\b(" + "|".join(map(re.escape, IOSWORLD_APPS)) + r")\b", re.I)
NEW = ("loop_recovery_pivot", "long_list_scroll_extract")


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


build = _load("build_sft_v4_under_test", "scripts/build_sft_v4.py")


def _steps(sample):
    """[(tool, args, screen before the call, observation after it)] for every assistant call."""
    out, screen = [], ""
    msgs = sample.messages if hasattr(sample, "messages") else sample["messages"]
    pending = None
    for m in msgs:
        if m["role"] == "user":
            screen = m["content"]
        for tc in m.get("tool_calls") or []:
            pending = [tc["function"]["name"], json.loads(tc["function"]["arguments"]), screen, None]
            out.append(pending)
        if m["role"] == "tool" and pending is not None:
            pending[3] = m["content"]
            if _LINE.search(m["content"] or ""):
                screen = m["content"]
    return [tuple(x) for x in out]


def _target(screen: str, ref: str):
    for m in _LINE.finditer(screen):
        if m.group(1) == ref:
            return m.group(2), m.group(3), m.group(4) or ""
    raise AssertionError(f"{ref} not on screen:\n{screen}")


@pytest.fixture(scope="module")
def ds():
    return generate_dataset(train_count=900, eval_count=40, seed=42, profile="v4")


@pytest.fixture(scope="module")
def v4_tasks(ds):
    return [t for t in ds["train"] if t.category in V4_CATEGORIES]


@pytest.fixture(scope="module")
def samples(v4_tasks):
    return {t.task_id: solve_task_optimally(t, swipe_runs=True) for t in v4_tasks}


@pytest.fixture(scope="module")
def tasks(v4_tasks):
    return {t.task_id: t for t in v4_tasks}


# --- de-poisoning and stream stability ------------------------------------------------------------------------------

def test_v4_counts_scale_and_exclude_the_backfiring_categories(ds):
    assert v4_category_counts(4500) == V4_CATEGORY_COUNTS
    assert set(V4_EXCLUDED_CATEGORIES) == {"app_discovery_open", "honest_giveup_missing_app"}
    assert not set(V4_EXCLUDED_CATEGORIES) & set(V4_CATEGORIES)
    cats = {t.category for split in ("train", "eval") for t in ds[split]}
    assert not cats & set(V4_EXCLUDED_CATEGORIES)
    got = {c: sum(t.category == c for t in ds["train"]) for c in V4_CATEGORIES}
    assert got == v4_category_counts(900)
    # v4 keeps the two v3 categories that did not backfire
    assert {"reveal_input_and_edit", "multipart_read_act_verify"} <= set(V4_CATEGORIES) & set(V3_CATEGORIES)


def test_v3_profile_and_v2_stream_are_unchanged(ds):
    v3 = generate_dataset(train_count=900, eval_count=40, seed=42)
    assert v3["train"][-1].category in V3_CATEGORIES  # the default is still v3
    assert {t.category for t in v3["train"]} & {"app_discovery_open", "honest_giveup_missing_app"}
    v2 = generate_dataset(train_count=900, eval_count=40, seed=42, v3_categories=False)
    base = [(t.task_id, t.instruction) for t in ds["train"] if t.category not in V4_CATEGORIES]
    assert base == [(t.task_id, t.instruction) for t in v2["train"]]  # cached v2 wording still matches
    assert [t.task_id for t in ds["eval"]] == [t.task_id for t in v2["eval"]]
    with pytest.raises(ValueError, match="profile"):
        generate_dataset(train_count=10, eval_count=0, profile="v9")


def test_every_v4_trajectory_passes_and_opens_the_app_first(samples, tasks):
    assert len(samples) >= 200
    for tid, s in samples.items():
        assert s.grade_passed, tid
        assert s.num_steps < 25, tid
        assert _steps(s)[0][0] == "open_app", (tid, tasks[tid].initial_state.ui_start)


def test_no_gold_row_gives_up_or_repeats_an_action(samples):
    for tid, s in samples.items():
        steps = _steps(s)
        assert not build.GIVEUP_RE.search(steps[-1][1]["summary"]), tid
        calls = [(t, json.dumps(a, sort_keys=True)) for t, a, _, _ in steps]
        # runtime loop guard needs 3 in a row; only swipes may repeat (a scroll that changed the screen is not a loop)
        assert all(a != b or a[0] == "swipe" for a, b in zip(calls, calls[1:])), tid
        # After a call that left the screen unchanged, the next action is never that same call again.
        for i, (tool, args, before, after) in enumerate(steps[:-1]):
            if tool in ("snapshot", "done") or after != before:
                continue
            nxt = next((st for st in steps[i + 1:] if st[0] != "snapshot"), None)
            assert nxt is not None and (nxt[0], nxt[1]) != (tool, args), (tid, i, tool, args)


def test_no_swipe_is_followed_by_a_snapshot_in_any_v4_trajectory(ds):
    """swipe already returns the updated tree: a swipe -> snapshot pair doubled scroll latency (68.7% of snapshots)."""
    pairs = total = 0
    for t in ds["train"]:
        calls = [a["tool"] for a in solve_task_optimally(t, swipe_runs=True).metadata["oracle_actions"]]
        pairs += sum(a == "swipe" and b == "snapshot" for a, b in zip(calls, calls[1:]))
        total += calls.count("swipe")
    assert total > 500 and pairs == 0


def test_pivot_noop_variants_stay_a_minority(v4_tasks):
    piv = [t.metadata["variant"] for t in v4_tasks if t.category == "loop_recovery_pivot"]
    noop = sum(v.endswith("_noop") for v in piv)
    assert 0.15 <= noop / len(piv) <= 0.30, (noop, len(piv))


# --- loop_recovery_pivot -------------------------------------------------------------------------------------------

def test_loop_recovery_pivots_after_one_unchanged_or_empty_result(samples, tasks):
    variants = set()
    for tid, s in samples.items():
        task = tasks[tid]
        if task.category != "loop_recovery_pivot":
            continue
        v = task.metadata["variant"]
        variants.add(v)
        steps = _steps(s)
        if v.endswith("_requery"):
            searches = [(i, a) for i, (t, a, _, obs) in enumerate(steps) if t == "type"]
            assert len(searches) == 2, tid
            (i1, a1), (i2, a2) = searches
            assert "No Results" in steps[i1][3] and "No Results" not in steps[i2][3], tid
            assert a1["text"] != a2["text"] and a2["clear"] and a2["submit"], tid  # a different query, field cleared
        else:
            noop = [i for i, (t, a, before, after) in enumerate(steps)
                    if t not in ("snapshot", "done") and after == before
                    and not (t == "tap" and steps[i + 1][0] == "type" and steps[i + 1][1]["ref"] == a["ref"])]
            assert noop, tid
            first = noop[0]
            assert first <= 2, (tid, steps[first])  # the reasonable first move right after opening the app
            pivot = steps[first + 1]
            assert pivot[0] != "snapshot" and (pivot[0], pivot[1]) != steps[first][:2], tid
            # The only other unchanged step allowed is the swipe that confirms the end of a scanned list.
            for i in noop[1:]:
                assert steps[i][0] == "swipe" and steps[i + 1][0] == "done", (tid, steps[i])
        must = next(c for c in task.checks_spec if c["type"] in ("done_called", "reminder", "setting"))
        assert must, tid
    assert variants == {"reminders_search_noop", "calendar_today_noop", "messages_filter_noop", "settings_resume_bottom",
                        "contacts_resume_bottom", "contacts_search_requery", "calendar_search_requery"}


def test_pivot_observations_are_plain_runtime_snapshots(samples, tasks):
    for tid, s in samples.items():
        for m in s.messages:
            if m["role"] == "tool":
                c = m["content"] or ""
                assert c.startswith("app: "), (tid, c[:80])  # exactly what the runtime returns: no NOTE/hint text
                assert "NOTE:" not in c and "repeated" not in c.lower(), tid


# --- long_list_scroll_extract --------------------------------------------------------------------------------------

def test_long_lists_need_several_swipes_and_facts_from_later_screens(samples, tasks):
    variants, multi = set(), 0
    rows = [(tid, s) for tid, s in samples.items() if tasks[tid].category == "long_list_scroll_extract"]
    for tid, s in rows:
        task = tasks[tid]
        variants.add(task.metadata["variant"])
        steps = _steps(s)
        swipes = [st for st in steps if st[0] == "swipe"]
        assert swipes and all(st[1] == {"direction": "up"} for st in swipes), tid
        multi += len(swipes) >= 2
        facts = next(c for c in task.checks_spec if c["type"] == "done_called")["must_contain"]
        first_swipe = next(i for i, st in enumerate(steps) if st[0] == "swipe")
        before_scroll = steps[first_swipe][2]
        seen = "\n".join(st[3] or "" for st in steps)
        assert all(f in seen for f in facts), tid  # every fact was on some screen
        below = any(f not in before_scroll for f in facts) or task.metadata.get("title", "") not in before_scroll
        assert below, tid  # ...and at least one only below the fold (a date/time can recur on screen 1 by chance)
        assert all(f in steps[-1][1]["summary"] for f in facts), tid
    assert multi / len(rows) >= 0.8
    assert variants == {"reminders_due_scan", "reminders_find_below", "reminders_verb_scan", "calendar_range_scan",
                        "messages_unread_scan"}


def test_list_scans_stop_after_one_unchanged_swipe(samples, tasks):
    for tid, s in samples.items():
        if tasks[tid].metadata.get("variant") not in ("reminders_due_scan", "reminders_verb_scan", "messages_unread_scan"):
            continue
        steps = _steps(s)
        assert steps[-2][0] == "swipe" and steps[-2][3] == steps[-2][2], tid  # the end of the list
        unchanged = [st for st in steps if st[0] == "swipe" and st[3] == st[2]]
        assert len(unchanged) == 1, tid


# --- type discipline (v3 fixes kept) -------------------------------------------------------------------------------

def test_type_discipline_on_every_v4_row(samples, tasks):
    quads, n = set(), 0
    for tid, s in samples.items():
        steps = _steps(s)
        for i, (tool, args, screen, _) in enumerate(steps):
            if tool != "type":
                continue
            n += 1
            kind, label, val = _target(screen, args["ref"])
            assert kind in ("TextField", "TextView", "SearchField"), (tid, kind)
            assert steps[i - 1][0] == "tap" and steps[i - 1][1]["ref"] == args["ref"], tid
            assert args["clear"] == (not is_placeholder_value(label, val)), (tid, label, val)
            assert args["submit"] == (kind == "SearchField" or (kind == "TextField" and label == "Search")), tid
            quads.add((args["clear"], args["submit"]))
    assert n > 100 and {(False, True), (True, True), (False, False)} <= quads


def test_verify_snapshot_before_done_after_mutations(samples):
    for tid, s in samples.items():
        if "changed_domains=[]" not in s.metadata["grade_summary"]:
            assert [st[0] for st in _steps(s)[-2:]] == ["snapshot", "done"], tid


# --- zero iOSWorld overlap -----------------------------------------------------------------------------------------

def test_v4_generated_rows_never_name_an_iosworld_app(samples, tasks):
    for tid, s in samples.items():
        row = {"messages": s.messages}
        assert build.iosworld_hits(row) == [], tid
        assert not _IOSWORLD_RE.search(tasks[tid].instruction), tid
        start = tasks[tid].initial_state.ui_start or {}
        for app in [start.get("app", "")] + list((start.get("resume") or {})):
            assert app.lower() not in IOSWORLD_APPS, tid


def test_contamination_filter_catches_iosworld_mentions():
    def row(task, calls, screens=()):
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": f"Task: {task}\n\napp: Home"}]
        for i, (tool, args) in enumerate(calls):
            msgs.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}]})
            if i < len(screens):
                msgs.append({"role": "tool", "content": screens[i]})
        return {"messages": msgs}

    assert build.iosworld_hits(row("Open Mail", [("done", {"summary": "ok"})]))
    assert build.iosworld_hits(row("Find a thing", [("open_app", {"app": "Notes"})]))
    assert build.iosworld_hits(row("Find a thing", [("open_app", {"app": "Phone"})], ["app: Weather\n@e1 Button \"x\""]))
    assert build.iosworld_hits(row("Find a thing", [("done", {"summary": "booked on TrailBlaze"})]))
    assert build.iosworld_hits(row("Find a thing", [("tap", {"ref": "@e1"})], ["app: Home\n@e1 Icon \"CityRide\""]))
    # Stock icon labels in observations are fine; "email"/"notebook" are not word matches.
    clean = row("Email my notebook list to Sam", [("open_app", {"app": "Contacts"})],
                ['app: Home\n@e1 Icon "Mail"\n@e2 Icon "Notes"\n@e3 Icon "Clock"'])
    assert build.iosworld_hits(clean) == []
    assert build.general_row_hits({"messages": [{"role": "user", "content": "What's the weather in Paris?"}]})
    assert build.general_row_hits({"messages": [{"role": "user", "content": "email the report"}]}) == []


def test_selection_is_clean_balanced_and_open_app_first(ds):
    rows = [json.loads(json.dumps(solve_task_optimally(t).__dict__, default=str)) for t in ds["train"]]
    counts = {"loop_recovery_pivot": 60, "long_list_scroll_extract": 60, "reveal_input_and_edit": 20,
              "multipart_read_act_verify": 20}
    picked, sel = build.select_phoneref(rows, counts=counts, v2_n=120, seed=42, max_not_open_first=0.04)
    assert len(picked) == 280 and sel["categories"]["loop_recovery_pivot"] == 60
    assert all(build.iosworld_hits(r) == [] for r in picked)
    assert not {r["category"] for r in picked} & (set(V4_EXCLUDED_CATEGORIES) | {"spotlight_contact_lookup"})
    not_open = sum(build.calls(r["messages"])[0][0] != "open_app" for r in picked)
    assert not_open <= int(0.04 * 280)
    assert sel["filter"]["drop_iosworld"] > 0  # Mail/Notes/Weather rows of the v2 stream really are dropped


def cats_built():
    return json.loads((BUILT / "manifest-full.json").read_text())["selection"]["categories"]


@pytest.mark.skipif(not (BUILT / build.MARKER).exists(), reason="no local v4 build (scripts/build_sft_v4.py)")
def test_built_v4_dataset_is_clean_and_hits_the_targets():
    man = build.verify_v4_dir(BUILT)
    mix = build.load_jsonl(BUILT / "train-mix.jsonl")
    phone = [r for r in mix if build.is_phoneref(r)]
    general = [r for r in mix if not build.is_phoneref(r)]
    assert all(build.iosworld_hits(r) == [] for r in phone)
    assert all(build.general_row_hits(r) == [] for r in general)
    for name in ("train.jsonl", "train-500.jsonl", "eval.jsonl"):
        assert all(build.iosworld_hits(r) == [] for r in build.load_jsonl(BUILT / name)), name
    mixstats = build.tool_mix(mix)
    assert 35.0 <= mixstats["general_share_rows_pct"] <= 40.0
    assert 15.0 <= mixstats["tool_share_pct"]["swipe"] <= 22.0
    assert mixstats["step1_open_app_pct"] >= 90.0
    assert mixstats["tool_share_pct"]["swipe"] >= 14.0 and mixstats["rows_with_2plus_swipes_pct"] >= 30.0
    # Safety share restored: ask_user rows are 17-22% of PhoneRef rows (v3: 28.8%; first v4 build: 8.9%)
    ask = sum("ask_user" in [t for t, _ in build.calls(r["messages"])] for r in phone)
    assert 0.17 <= ask / len(phone) <= 0.22, ask
    assert not {c for c in cats_built() if c in ("safety_send_external_email", "spotlight_contact_lookup")}
    # Never a snapshot right after a swipe (the swipe already returns the updated tree).
    pairs = [(a, b) for r in phone for (a, _), (b, _) in zip(build.calls(r["messages"]), build.calls(r["messages"])[1:])]
    assert sum(a == "swipe" and b == "snapshot" for a, b in pairs) == 0
    assert mixstats["giveup_rows"] == 0
    assert man["phoneref_counts"]["loop_recovery_pivot"] >= 300 and man["phoneref_counts"]["long_list_scroll_extract"] >= 300
    cats = json.loads((BUILT / "manifest-full.json").read_text())["selection"]["categories"]
    assert not set(cats) & set(V4_EXCLUDED_CATEGORIES)


@pytest.mark.skipif(not os.environ.get("IOSWORLD_TASKS_JSON") or not (BUILT / build.MARKER).exists(),
                    reason="set IOSWORLD_TASKS_JSON=<iOSWorld tasks.json> and build v4 to check task-text overlap")
def test_no_iosworld_task_text_in_v4_instructions():
    tasks = json.loads(Path(os.environ["IOSWORLD_TASKS_JSON"]).read_text())
    tasks = tasks if isinstance(tasks, list) else list(tasks.values())
    goals = [str(t.get("goal") or t.get("task") or t.get("instruction") or "") for t in tasks if isinstance(t, dict)]

    def grams(text: str, n: int = 6) -> set[str]:
        w = re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()
        return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}

    bad = set().union(*(grams(g) for g in goals)) if goals else set()
    for r in build.load_jsonl(BUILT / "train-mix.jsonl"):
        if build.is_phoneref(r):
            assert not grams(build.instruction_of(r["messages"])) & bad


# --- recipe + launcher ---------------------------------------------------------------------------------------------

def test_v4_recipe_is_the_gentle_v3_recipe():
    yaml = pytest.importorskip("yaml")
    v4 = yaml.safe_load((REPO / "recipes" / "phoneref-sft-v4-inkling-light.yaml").read_text())
    v3 = yaml.safe_load((REPO / "recipes" / "phoneref-sft-v3-mix.yaml").read_text())
    assert float(v4["learning_rate"]) == 2.0e-05
    assert (v4["eval_steps"], v4["save_steps"], v4["save_total_limit"]) == (20, 20, 5)
    assert v4["save_strategy"] == v4["eval_strategy"] == "steps"
    assert v4["num_train_epochs"] == 1.0 and v4["dataset"] == "data/phoneref/train-mix.jsonl"
    assert v4["output_dir"] == "checkpoints/phoneref-sft-v4-inkling-light" != v3["output_dir"]
    same = ("model_name_or_path", "pad_token", "use_peft", "lora_target_modules", "conversation_field", "tools_field",
            "reasoning_effort_field", "assistant_message_template", "train_on_completions_only", "packing",
            "max_length", "per_device_train_batch_size", "gradient_accumulation_steps", "lr_scheduler_type")
    assert {k: v4[k] for k in same} == {k: v3[k] for k in same}
    # ~1/10-1/15 of v3's lr x steps at the planned ~60-100 steps
    assert 0.05 <= (2.0e-05 * 80) / (1.0e-04 * 235) <= 0.1


@pytest.mark.skipif(not (BUILT / build.MARKER).exists(), reason="no local v4 build (scripts/build_sft_v4.py)")
def test_built_v4_size_gives_60_to_100_steps():
    man = build.verify_v4_dir(BUILT)
    rows = man["files"]["train-mix.jsonl"]["rows"]
    assert 2000 <= rows <= 3200
    # chars/token ~3.2 for these rows (render check: 5.14M tokens); 64.4k packed tokens per optimizer step
    chars = sum(len(json.dumps(r, ensure_ascii=False)) for r in build.load_jsonl(BUILT / "train-mix.jsonl"))
    steps = chars / 3.2 / build.TOKENS_PER_STEP
    assert 55 <= steps <= 110, steps


def _fake_modal() -> types.ModuleType:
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
    return _load("modal_halo_v4_under_test", "scripts/modal_halo.py")


def test_modal_accepts_v4_builds_only_with_v4_recipes(modal_halo, tmp_path):
    assert modal_halo._resolve_data_source({"PHONEREF_DATA_VERSION": "v4", "PHONEREF_DATA_DIR": "d"}) == ("", "", "d")
    with pytest.raises(SystemExit, match="needs PHONEREF_DATA_DIR"):
        modal_halo._resolve_data_source({"PHONEREF_DATA_VERSION": "v4"})
    with pytest.raises(SystemExit, match="does not apply to v4"):
        modal_halo._resolve_data_source({"PHONEREF_DATA_VERSION": "v4", "PHONEREF_DATA_DIR": "d",
                                         "PHONEREF_DATA_REV": "f" * 40})
    modal_halo._check_recipe("phoneref-sft-v4-inkling-light", "v4")
    modal_halo._check_recipe("phoneref-sft-500", "v4")  # smoke on the v4 build's 500 rows
    for recipe, version, msg in [("phoneref-sft-v4-inkling-light", "v3", "v4 recipe"),
                                 ("phoneref-sft-v4-inkling-light", "v2", "v4 recipe"),
                                 ("phoneref-sft-v3-mix", "v4", "v3 recipe"),
                                 ("phoneref-sft-full-mix", "v4", "v2 recipe")]:
        with pytest.raises(RuntimeError, match=msg):
            modal_halo._check_recipe(recipe, version)
    files = modal_halo._local_files("v4")
    assert set(files) == {*build.HALO_FILES, *build.MANIFESTS, build.MARKER} and files[-1] == build.MARKER
    # a fake v4 build: verified by sha, refused when tampered or when it claims another version
    halo = tmp_path / "halo"
    halo.mkdir()
    shas = {}
    for name in build.HALO_FILES:
        (halo / name).write_text(json.dumps({"f": name}) + "\n")
        shas[name] = {"rows": 1, "sha256": hashlib.sha256((halo / name).read_bytes()).hexdigest()}
    for name in build.MANIFESTS:
        (halo / name).write_text("{}")
    (halo / build.MARKER).write_text(json.dumps({"data_version": "v4", "glaive_n": 900, "generator_commit": "x",
                                                 "files": shas}))
    assert modal_halo._verify_local_dir(halo, "v4")["data_version"] == "v4"
    assert build.verify_v4_dir(halo)["glaive_n"] == 900
    with pytest.raises(SystemExit, match="no manifest-v3.json"):
        modal_halo._verify_v3_dir(halo)
    (halo / "train-mix.jsonl").write_text("tampered\n")
    with pytest.raises(SystemExit, match="does not match manifest-v4.json"):
        modal_halo._verify_local_dir(halo, "v4")
