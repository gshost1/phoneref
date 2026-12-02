import json

import pytest

from phoneref.glaive import BenchIndex, GlaiveParseError, build_slice, parse_glaive_row

FN = {"name": "get_rate", "description": "rate", "parameters": {"type": "object", "properties": {
    "base": {"type": "string"}}, "required": ["base"]}}
SYS = "SYSTEM: You are a helpful assistant with access to the following functions. Use them if required -\n" + \
    json.dumps(FN, indent=4) + "\n"


def _call_row(args="'{\"base\": \"USD\"}'"):
    return {"system": SYS, "chat": (
        "USER: What is the USD rate?\n\n\nASSISTANT: <functioncall> {\"name\": \"get_rate\", \"arguments\": "
        + args + "} <|endoftext|>\n\n\nFUNCTION RESPONSE: {\"rate\": 1.1}\n\n\n"
        "ASSISTANT: It is 1.1. <|endoftext|>\n\n\nUSER: thanks\n\n\n")}


def test_parse_call_row_single_quoted_args_and_trailing_user_dropped():
    row, kind = parse_glaive_row(_call_row())
    assert kind == "call"
    roles = [m["role"] for m in row["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    call = row["messages"][2]["tool_calls"][0]
    assert json.loads(call["function"]["arguments"]) == {"base": "USD"}
    assert row["messages"][3]["tool_call_id"] == call["id"] and row["tools"][0]["function"]["name"] == "get_rate"


def test_parse_plain_chat_with_two_newlines_and_no_call():
    row, kind = parse_glaive_row({"system": "SYSTEM: You are a helpful assistant, with no access to external functions.\n\n",
                                  "chat": "USER: hi there friend\n\nASSISTANT: hello! <|endoftext|>"})
    assert kind == "chat" and row["tools"] == [] and row["messages"][-1]["content"] == "hello!"
    row, kind = parse_glaive_row({"system": SYS, "chat": "USER: book a flight\n\n\nASSISTANT: I can't do that. <|endoftext|>"})
    assert kind == "no_call"


@pytest.mark.parametrize("row", [
    _call_row("'{\"other\": 1}'"),  # missing required arg
    {"system": SYS, "chat": "USER: x\n\n\nASSISTANT: <functioncall> {\"name\": \"nope\", \"arguments\": '{}'} <|endoftext|>"},
    {"system": SYS, "chat": "USER: x\n\n\nFUNCTION RESPONSE: {}\n\n\nASSISTANT: y"},
    {"system": SYS, "chat": "ASSISTANT: y"},
])
def test_parse_rejects_bad_rows(row):
    with pytest.raises(GlaiveParseError):
        parse_glaive_row(row)


def test_decontamination_and_seeded_mix():
    idx = BenchIndex(["what is the usd rate please tell me now ok"], ["calculate_bmi"])
    clean = _call_row()
    leaked = _call_row()
    leaked["chat"] = leaked["chat"].replace("What is the USD rate?", "So what is the USD rate please tell me now ok?")
    assert idx.why_contaminated(parse_glaive_row(leaked)[0]) == "ngram_overlap"
    assert idx.why_contaminated(parse_glaive_row(clean)[0]) == ""
    shared = {"system": SYS.replace("get_rate", "calculate_bmi"), "chat": clean["chat"].replace("get_rate", "calculate_bmi")}
    assert idx.why_contaminated(parse_glaive_row(shared)[0]) == "shared_function_name"
    chat = {"system": "SYSTEM: You are a helpful assistant, with no access to external functions.",
            "chat": "USER: hi\n\nASSISTANT: hello"}
    nocall = {"system": SYS, "chat": "USER: book a flight\n\n\nASSISTANT: I can't."}
    rows = [clean] * 6 + [nocall] * 3 + [chat] * 2 + [leaked]
    a, stats = build_slice(rows, idx, n=5, seed=1, mix={"call": 0.6, "no_call": 0.2, "chat": 0.2})
    b, _ = build_slice(rows, idx, n=5, seed=1, mix={"call": 0.6, "no_call": 0.2, "chat": 0.2})
    assert a == b and len(a) == 5 and stats["drop_ngram_overlap"] == 1 and stats["clean_call"] == 6


def test_export_mixes_extra_rows(tmp_path):
    from phoneref.halo_export import export_halo
    from tests.test_halo_export import _row

    train = tmp_path / "train.jsonl"
    train.write_text("".join(json.dumps(_row(i, f"x{i}", "a")) + "\n" for i in range(4)))
    extra = tmp_path / "extra.jsonl"
    general, _ = parse_glaive_row(_call_row())
    extra.write_text(json.dumps(general) + "\n")
    man = export_halo(train, tmp_path / "out", max_category_frac=1.0, extra_rows=extra)
    out = [json.loads(line) for line in (tmp_path / "out/train.jsonl").read_text().splitlines()]
    assert man["train_rows_total"] == 5 and man["extra_rows"]["count"] == 1 and general in out
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({**general, "task_id": "x"}) + "\n")
    with pytest.raises(ValueError):
        export_halo(train, tmp_path / "out2", max_category_frac=1.0, extra_rows=bad)


def test_text_then_call_is_one_assistant_turn():
    row = _call_row()
    row["chat"] = row["chat"].replace("ASSISTANT: <functioncall>", "ASSISTANT: Let me check. <|endoftext|>\n\n\nASSISTANT: <functioncall>", 1)
    msgs = parse_glaive_row(row)[0]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "assistant"]
    assert msgs[2]["content"] == "Let me check." and msgs[2]["tool_calls"][0]["function"]["name"] == "get_rate"


def test_dotted_bfcl_names_are_matched_in_eval_form():
    idx = BenchIndex([], ["database.query"])
    row = {"tools": [{"function": {"name": "database_query"}}], "messages": []}
    assert idx.why_contaminated(row) == "shared_function_name"
