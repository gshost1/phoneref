"""Offline tests for scripts/replay_real_ios_traces.py (fake client, no network)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("replay_real_ios_traces", ROOT / "scripts" / "replay_real_ios_traces.py")
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)
TRACES = ROOT / "data" / "real_ios" / "traces"

SCREEN1 = ['@e1 StaticText "Settings" @(197,81)', '@e2 Button "Appearance" @(197,124)', '@e3 Button "Wi-Fi" @(1,2)']
SCREEN2 = ['@e1 Button "Settings" @(38,81)', '@e2 Button "Appearance" @(1,1)', '@e5 Button "9:41, Dark" @(263,287)',
           '@e6 SearchField "Search" @(1,1)']
SCREEN3 = ['@e1 StaticText "Done" @(1,1)']


def make_trace() -> list[dict]:
    return [
        {"trace_id": "t", "task": "Switch to Dark Mode.", "step": 1, "before_elements": SCREEN1, "action": "tap",
         "args": {"ref": "@e2"}, "after_elements": SCREEN2},
        {"trace_id": "t", "task": "Switch to Dark Mode.", "step": 2, "before_elements": SCREEN2, "action": "type",
         "args": {"ref": "@e6", "text": "Dark Mode", "clear": True}, "after_elements": SCREEN3},
        {"trace_id": "t", "task": "Switch to Dark Mode.", "step": 3, "before_elements": SCREEN3, "action": "done",
         "args": {"summary": "Done."}, "after_elements": SCREEN3},
    ]


def tool_payload(name: str, args: dict, *, usage: bool = True) -> dict:
    p = {"choices": [{"finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": "",
        "tool_calls": [{"id": "c", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}}]}
    if usage:
        p["usage"] = {"prompt_tokens": 100, "completion_tokens": 10}
    return p


def oracle_client(trace: list[dict]):
    """Answers with the recorded action of the step whose history length matches the request."""
    seen: list[dict] = []

    def client(body: dict) -> dict:
        seen.append(body)
        assistants = sum(1 for m in body["messages"] if m["role"] == "assistant")
        gold = trace[assistants]
        return tool_payload(gold["action"], gold["args"])

    client.seen = seen  # type: ignore[attr-defined]
    return client


# ---------------------------------------------------------------- request body

def test_request_body_uses_recorded_history_and_screens():
    trace = make_trace()
    body = mod.build_request_body(trace, 2, "phoneref-4b")
    msgs = body["messages"]
    assert body["model"] == "phoneref-4b" and body["temperature"] == 0.0 and "max_tokens" not in body
    assert body["tool_choice"] == "auto" and len(body["tools"]) == 9
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "assistant", "tool"]
    assert "Task: Switch to Dark Mode." in msgs[1]["content"] and SCREEN1[1] in msgs[1]["content"]
    assert msgs[2]["tool_calls"][0]["function"]["name"] == "tap"
    assert msgs[3]["content"] == "\n".join(SCREEN2)  # screen shown at step 2 is step 2's recorded before_elements
    assert json.loads(msgs[4]["tool_calls"][0]["function"]["arguments"]) == {"clear": True, "ref": "@e6", "text": "Dark Mode"}
    assert msgs[5]["content"] == "\n".join(SCREEN3)


def test_first_step_has_no_history_and_options_pass_through():
    body = mod.build_request_body(make_trace(), 0, "m", max_tokens=256, reasoning_effort="none",
                                  extra_body={"top_p": 0.5})
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["max_tokens"] == 256 and body["top_p"] == 0.5
    assert body["chat_template_kwargs"] == {"reasoning_effort": "none"}


# --------------------------------------------------------------------- scoring

def test_score_exact_match():
    s = mod.score_step("tap", {"ref": "@e2"}, "tap", {"ref": "@e2"}, SCREEN1)
    assert s == {"tool_match": True, "target_match": True, "args_match": None, "step_match": True,
                 "step_match_strict": True}


def test_score_same_label_other_ref_is_lenient_but_not_strict():
    screen = ['@e1 Button "Save" @(1,1)', '@e2 Button "Save" @(2,2)']
    s = mod.score_step("tap", {"ref": "@e1"}, "tap", {"ref": "@e2"}, screen)
    assert s["target_match"] and s["step_match"] and not s["step_match_strict"]


def test_score_different_element_and_wrong_tool():
    s = mod.score_step("tap", {"ref": "@e2"}, "tap", {"ref": "@e3"}, SCREEN1)
    assert s["tool_match"] and s["target_match"] is False and not s["step_match"]
    w = mod.score_step("tap", {"ref": "@e2"}, "back", {}, SCREEN1)
    assert w == {"tool_match": False, "target_match": False, "args_match": None, "step_match": False,
                 "step_match_strict": False}


def test_score_type_args():
    gold = {"ref": "@e6", "text": "Dark Mode", "clear": True}
    ok = mod.score_step("type", gold, "type", {"ref": "@e6", "text": "  dark   mode ", "clear": True}, SCREEN2)
    assert ok["args_match"] and ok["step_match"]
    assert mod.score_step("type", gold, "type", {"ref": "@e6", "text": "Dark Mode"}, SCREEN2)["args_match"] is False
    assert mod.score_step("type", gold, "type", {"ref": "@e6", "text": "Dark", "clear": True}, SCREEN2)["args_match"] is False
    sub = mod.score_step("type", {"ref": "@e6", "text": "x"}, "type", {"ref": "@e6", "text": "x", "submit": True}, SCREEN2)
    assert sub["args_match"] is False


def test_score_open_app_swipe_and_free_text():
    assert mod.score_step("open_app", {"app": "Settings"}, "open_app", {"app": "settings"}, [])["step_match"]
    assert not mod.score_step("open_app", {"app": "Settings"}, "open_app", {"app": "Mail"}, [])["step_match"]
    assert mod.score_step("swipe", {"direction": "up"}, "swipe", {"direction": "up"}, [])["step_match"]
    assert not mod.score_step("swipe", {"direction": "up"}, "swipe", {"direction": "down"}, [])["step_match"]
    d = mod.score_step("done", {"summary": "a"}, "done", {"summary": "totally different"}, [])
    assert d["step_match"] and d["args_match"] is None and d["target_match"] is None
    assert mod.score_step("ask_user", {"question": "q"}, "ask_user", {"question": "z"}, [])["step_match"]


def test_parse_elements():
    assert mod.parse_elements(['@e5 Button "9:41, Dark" selected @(1,2)', 'junk', '@e7 Switch']) == {
        "@e5": ("Button", "9:41, Dark"), "@e7": ("Switch", "")}


def test_percentile():
    assert mod.percentile([], 50) is None
    assert mod.percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    assert mod.percentile([5.0], 95) == 5.0


# ---------------------------------------------------------------------- replay

def test_oracle_scores_100_percent():
    trace = make_trace()
    client = oracle_client(trace)
    card = mod.run_replay(client, "m", {"t": trace}, concurrency=3)
    assert card["steps"] == 3 and card["traces"] == 1
    assert card["step_accuracy"] == card["tool_accuracy"] == card["step_accuracy_strict"] == 1.0
    assert card["target_accuracy"] == 1.0 and card["args_accuracy"] == 1.0
    assert card["traces_all_steps_match"] == 1 and card["errors"] == 0
    assert card["tokens"]["completion"] == 30 and card["tokens"]["prompt"] == 300
    assert card["latency_s"]["p50"] is not None and card["model"] == "m"
    assert [r["step"] for r in card["rows"]] == [1, 2, 3]  # input order kept under concurrency
    assert card["per_tool"]["type"] == {"steps": 1, "tool_accuracy": 1.0, "step_accuracy": 1.0}
    assert len(client.seen) == 3


def test_wrong_answers_and_errors_are_counted_not_raised():
    trace = make_trace()

    def client(body: dict) -> dict:
        n = sum(1 for m in body["messages"] if m["role"] == "assistant")
        if n == 0:
            return tool_payload("tap", {"ref": "@e3"})  # right tool, wrong element
        if n == 1:
            raise RuntimeError("endpoint exploded")
        return tool_payload("done", {"summary": "whatever"})

    card = mod.run_replay(client, "m", {"t": trace}, concurrency=1)
    rows = {r["step"]: r for r in card["rows"]}
    assert rows[1]["tool_match"] and rows[1]["target_match"] is False and not rows[1]["step_match"]
    assert "endpoint exploded" in rows[2]["error"] and rows[2]["step_match"] is False and "transport_error" not in rows[2]
    assert rows[2]["args_match"] is False and rows[2]["target_match"] is False
    assert rows[3]["step_match"]
    assert card["errors"] == 1 and card["step_accuracy"] == pytest.approx(1 / 3)
    assert card["tool_accuracy"] == pytest.approx(2 / 3)
    assert card["traces_all_steps_match"] == 0


def test_transport_errors_are_unscored_and_flagged():
    from phoneref.runner import PolicyTransportError

    trace = make_trace()

    def client(body: dict) -> dict:
        n = sum(1 for m in body["messages"] if m["role"] == "assistant")
        if n == 1:
            raise PolicyTransportError("HTTP 503")
        return oracle_client(trace)(body)

    card = mod.run_replay(client, "m", {"t": trace}, concurrency=1)
    assert card["transport_errors"] == 1 and card["errors"] == 1
    assert card["rows"][1]["transport_error"] and card["rows"][1]["step_match"] is None
    assert card["step_accuracy"] == 1.0 and card["tool_accuracy"] == 1.0  # 2 answered steps, both right
    assert card["traces_all_steps_match"] == 0  # a trace with an unscored step is not a full match
    assert card["per_trace"]["t"] == {"steps": 3, "step_matches": 2, "all_match": False}


def test_unparseable_reply_is_an_error_row():
    card = mod.run_replay(lambda b: {"choices": [{"finish_reason": "stop", "message": {"content": ""}}]}, "m",
                          {"t": make_trace()}, concurrency=2)
    assert card["errors"] == 3 and card["step_accuracy"] == 0.0


def test_limit_and_plain_text_reply_counts_as_done():
    trace = make_trace()
    card = mod.run_replay(lambda b: {"choices": [{"finish_reason": "stop", "message": {"content": "all set"}}]}, "m",
                          {"t": trace}, limit=3)
    assert card["rows"][2]["pred"] == ["done", {"summary": "all set"}] and card["rows"][2]["step_match"]
    card = mod.run_replay(oracle_client(trace), "m", {"t": trace}, limit=2)
    assert card["steps"] == 2


def test_qwen_xml_tool_call_in_content_is_parsed():
    xml = '<tool_call>\n<function=tap>\n<parameter=ref>\n@e2\n</parameter>\n</function>\n</tool_call>'
    card = mod.run_replay(lambda b: {"choices": [{"finish_reason": "stop", "message": {"content": xml}}]}, "m",
                          {"t": make_trace()}, limit=1)
    assert card["rows"][0]["pred"] == ["tap", {"ref": "@e2"}] and card["rows"][0]["step_match"]


# ------------------------------------------------------- real trace directory

def test_real_traces_load_and_build_every_request():
    traces = mod.load_traces(TRACES)
    assert len(traces) == 30
    steps = 0
    for rows in traces.values():
        assert [r["step"] for r in rows] == sorted(r["step"] for r in rows)
        for i in range(len(rows)):
            body = mod.build_request_body(rows, i, "m")
            assert len(body["messages"]) == 2 + 2 * i
            steps += 1
    assert steps == 113


def test_oracle_on_real_traces_is_perfect():
    traces = mod.load_traces(TRACES)
    by_first_turn = {"Task: " + rows[0]["task"].strip() + "\n\n" + "\n".join(rows[0]["before_elements"]).strip(): rows
                     for rows in traces.values()}
    assert len(by_first_turn) == 30

    def client(body: dict) -> dict:
        rows = by_first_turn[body["messages"][1]["content"]]
        n = sum(1 for m in body["messages"] if m["role"] == "assistant")
        return tool_payload(rows[n]["action"], rows[n].get("args") or {})

    card = mod.run_replay(client, "m", traces, concurrency=8)
    assert card["steps"] == 113 and card["traces"] == 30 and card["errors"] == 0
    assert card["step_accuracy"] == card["step_accuracy_strict"] == 1.0 and card["traces_all_steps_match"] == 30


# ------------------------------------------------------------------------- CLI

def test_cli_writes_scorecard(tmp_path, monkeypatch):
    trace = make_trace()
    d = tmp_path / "traces"
    d.mkdir()
    (d / "t.jsonl").write_text("\n".join(json.dumps(r) for r in trace) + "\n")
    monkeypatch.setattr(mod, "make_http_client", lambda *a, **k: oracle_client(trace))
    out = tmp_path / "sub" / "card.json"
    rc = mod.main(["--traces", str(d), "--base-url", "http://x/v1", "--model", "m", "--out", str(out),
                   "--concurrency", "2"])
    assert rc == 0
    card = json.loads(out.read_text())
    assert card["step_accuracy"] == 1.0 and card["concurrency"] == 2 and card["base_url"] == "http://x/v1"


def test_cli_alias_traces_dir_and_transport_failures_exit_1(tmp_path, monkeypatch):
    from phoneref.runner import PolicyTransportError

    d = tmp_path / "traces"
    d.mkdir()
    (d / "t.jsonl").write_text("\n".join(json.dumps(r) for r in make_trace()) + "\n")

    def boom(body: dict) -> dict:
        raise PolicyTransportError("down")

    monkeypatch.setattr(mod, "make_http_client", lambda *a, **k: boom)
    rc = mod.main(["--traces-dir", str(d), "--base-url", "http://x/v1", "--model", "m", "--out", str(tmp_path / "o.json")])
    assert rc == 1
    card = json.loads((tmp_path / "o.json").read_text())
    assert card["errors"] == 3 and card["transport_errors"] == 3 and card["step_accuracy"] is None


def test_cli_bad_input(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("BASE_URL", raising=False)
    monkeypatch.delenv("MODEL", raising=False)
    assert mod.main(["--out", str(tmp_path / "o.json")]) == 2
    assert mod.main(["--traces", str(tmp_path), "--base-url", "u", "--model", "m", "--out", str(tmp_path / "o.json")]) == 2
    assert mod.main(["--base-url", "u", "--model", "m", "--out", str(tmp_path / "o.json"), "--extra-body", "[1]"]) == 2
