import json

from phoneref import bench
from phoneref.chat import OpenAICompatPolicy
from phoneref.tree import Snapshot


def test_openai_schema_maps_bfcl_types():
    tools, back = bench.bfcl_tools([{
        "name": "math.hypot", "description": "d",
        "parameters": {"type": "dict", "properties": {
            "x": {"type": "float"}, "pt": {"type": "tuple", "items": {"type": "integer"}}, "v": {"type": "any"}},
            "required": ["x"]}}])
    fn = tools[0]["function"]
    assert fn["name"] == "math_hypot" and back["math_hypot"] == "math.hypot"
    props = fn["parameters"]["properties"]
    assert fn["parameters"]["type"] == "object"
    assert props["x"]["type"] == "number" and props["pt"]["type"] == "array" and "type" not in props["v"]


TRUTH = [{"calculate_triangle_area": {"base": [10], "height": [5], "unit": ["units", ""]}}]
BACK = {"calculate_triangle_area": "calculate_triangle_area"}


def test_bfcl_check_accepts_optional_omitted_and_int_for_float():
    assert bench.bfcl_check([("calculate_triangle_area", {"base": 10, "height": 5})], TRUTH, BACK)[0]
    assert bench.bfcl_check([("calculate_triangle_area", {"base": 10.0, "height": 5, "unit": "Units"})],
                            TRUTH, BACK)[0]


def test_bfcl_check_rejects_wrong_value_extra_key_bool_and_call_count():
    assert not bench.bfcl_check([("calculate_triangle_area", {"base": 10, "height": 6})], TRUTH, BACK)[0]
    assert not bench.bfcl_check([("calculate_triangle_area", {"base": 10, "height": 5, "x": 1})], TRUTH, BACK)[0]
    assert not bench.bfcl_check([("calculate_triangle_area", {"base": True, "height": 5})],
                                [{"calculate_triangle_area": {"base": [1], "height": [5]}}], BACK)[0]
    assert not bench.bfcl_check([], TRUTH, BACK)[0]
    assert not bench.bfcl_check([("other", {})], TRUTH, BACK)[0]


def test_bfcl_check_nested_dict_and_list():
    truth = [{"f": {"opts": [{"a": [1], "b": ["x", ""]}], "xs": [[1, 2]]}}]
    assert bench.bfcl_check([("f", {"opts": {"a": 1}, "xs": [1, 2]})], truth, {"f": "f"})[0]
    assert not bench.bfcl_check([("f", {"opts": {"a": 2}, "xs": [1, 2]})], truth, {"f": "f"})[0]
    assert not bench.bfcl_check([("f", {"opts": {"a": 1}, "xs": [2, 1]})], truth, {"f": "f"})[0]


def test_bfcl_irrelevance_passes_only_without_calls():
    assert bench.bfcl_check([], None, {})[0]
    assert not bench.bfcl_check([("f", {})], None, {"f": "f"})[0]


def test_extract_calls_tool_calls_and_raw_inkling():
    msg = {"tool_calls": [{"function": {"name": "f", "arguments": '{"a": 1}'}}]}
    assert bench.extract_calls(msg, {"f"}) == [("f", {"a": 1})]
    raw = {"content": 'f{"name": "f", "args": {"a": 2}}'}
    assert bench.extract_calls(raw, {"f"}) == [("f", {"a": 2})]
    assert bench.extract_calls({"content": '{"name": "Alice"}'}, {"f"}) == []


def test_stride_is_spread_and_deterministic():
    rows = list(range(100))
    assert bench._stride(rows, 4) == [0, 25, 50, 75]
    assert bench._stride(rows, None) == rows


def test_extra_body_reaches_policy_request():
    pol = OpenAICompatPolicy("http://x/v1", "m", reasoning_effort=None,
                             extra_body={"reasoning": {"enabled": False}})
    snap = Snapshot(bundle_id="com.apple.springboard", screen="home", elements=[], text="screen")
    body = pol.build_request_body("task", snap, [])
    assert body["reasoning"] == {"enabled": False} and "chat_template_kwargs" not in body


def test_run_bfcl_with_fake_client(tmp_path):
    cache = tmp_path
    d = cache / bench.BFCL_REPO.replace("/", "__") / bench.BFCL_REV[:12]
    (d / "possible_answer").mkdir(parents=True)
    fn = {"name": "a.b", "description": "", "parameters": {"type": "dict", "properties": {"n": {"type": "integer"}}}}
    (d / "BFCL_v3_simple.json").write_text(json.dumps({"id": "s0", "question": [[{"role": "user", "content": "q"}]],
                                                       "function": [fn]}) + "\n")
    (d / "possible_answer/BFCL_v3_simple.json").write_text(json.dumps({"id": "s0",
                                                                       "ground_truth": [{"a.b": {"n": [3]}}]}) + "\n")

    class Fake:
        model, base_url = "fake", "http://fake"

        def chat(self, messages, tools=None, max_tokens=0):
            assert tools[0]["function"]["name"] == "a_b"
            return {"tool_calls": [{"function": {"name": "a_b", "arguments": '{"n": 3}'}}]}, "stop"

    rep = bench.run_bfcl(Fake(), cache=cache, categories=("simple",), workers=1)
    assert rep["score"] == 1.0 and rep["errors"] == 0


def test_merge_extra_body_protects_core_fields_and_keeps_reasoning_effort():
    import pytest

    from phoneref.chat import merge_extra_body, parse_extra_body

    body = {"model": "m", "chat_template_kwargs": {"reasoning_effort": "none"}}
    merged = merge_extra_body(body, {"chat_template_kwargs": {"x": 1, "reasoning_effort": "high"}, "reasoning": {}})
    assert merged["chat_template_kwargs"] == {"x": 1, "reasoning_effort": "none"} and merged["reasoning"] == {}
    with pytest.raises(ValueError):
        merge_extra_body({}, {"model": "other"})
    with pytest.raises(ValueError):
        parse_extra_body('[["reasoning", 1]]')


def test_int_param_rejects_float_but_float_param_accepts_int():
    fns = [{"name": "f", "parameters": {"properties": {"n": {"type": "integer"}, "x": {"type": "float"}}}}]
    truth = [{"f": {"n": [3], "x": [2.0]}}]
    assert bench.bfcl_check([("f", {"n": 3, "x": 2})], truth, {"f": "f"}, fns)[0]
    assert not bench.bfcl_check([("f", {"n": 3.0, "x": 2.0})], truth, {"f": "f"}, fns)[0]


def test_sanitized_name_collisions_get_unique_names():
    tools, back = bench.bfcl_tools([{"name": "math.sqrt"}, {"name": "math_sqrt"}])
    names = [t["function"]["name"] for t in tools]
    assert len(set(names)) == 2
    assert back[names[0]] == "math.sqrt" and back[names[1]] == "math_sqrt"


def test_inkling_text_and_call_extraction():
    from phoneref.chat import inkling_tool_calls, visible_inkling_text

    text = "<|message_model|><|content_text|>hello<|end_message|><|content_model_end_sampling|>"
    assert visible_inkling_text(text) == "hello" and inkling_tool_calls(text) == []
    thought = ('<|message_model|><|content_thinking|>maybe {"name": "f", "args": {}}<|end_message|>'
               "<|message_model|><|content_text|>no tool fits<|end_message|>")
    assert visible_inkling_text(thought) == "no tool fits" and inkling_tool_calls(thought) == []
    assert visible_inkling_text("<|message_model|><|content_thinking|>cut off") == ""
    call = '<|message_model|>f<|content_invoke_tool_json|>{"name": "f", "args": {"a": 1}}<|end_message|>'
    assert inkling_tool_calls(call) == [("f", {"a": 1})] and visible_inkling_text(call) == ""
    assert visible_inkling_text("plain") == "plain"
    assert visible_inkling_text("<|content_text|>Use <|placeholder|> here<|end_message|>") == "Use <|placeholder|> here"


def test_unoffered_malformed_and_parallel_calls_are_kept():
    from phoneref.chat import inkling_tool_calls

    two = ('<|message_model|>f<|content_invoke_tool_json|>{"name": "f", "args": {"a": 1}}<|end_message|>'
           '<|message_model|>done<|content_invoke_tool_json|>{"name": "done", "args": {}}<|end_message|>'
           '<|message_model|>g<|content_invoke_tool_json|>{"name": "g", "args": {bad<|end_message|>')
    calls = inkling_tool_calls(two)
    assert calls[0] == ("f", {"a": 1}) and calls[1] == ("done", {}) and calls[2][0] == "g"
    assert isinstance(calls[2][1], str)
    got = bench.extract_calls({"content": two}, {"f"})
    assert len(got) == 3 and "__unparseable__" in got[2][1]
    # an irrelevance item answered with an unoffered tool call is a failure, not a pass
    assert not bench.bfcl_check(got[1:2], None, {})[0]


def test_http_200_error_payload_is_a_transport_error(monkeypatch):
    import io

    import pytest

    from phoneref.chat import post_json
    from phoneref.runner import PolicyTransportError

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr("urllib.request.urlopen",
                        lambda *a, **k: Resp(b'{"error": {"code": 502, "message": "upstream"}}'))
    monkeypatch.setattr("time.sleep", lambda *_: None)
    with pytest.raises(PolicyTransportError):
        post_json("http://x", {}, {}, timeout=1, retries=1)


def test_raw_call_with_whitespace_after_brace():
    from phoneref.chat import parse_raw_inkling_call

    assert parse_raw_inkling_call('tap{ "name": "tap", "args": {"ref": "@e1"}}') == ("tap", {"ref": "@e1"})



def test_endpoint_errors_are_not_scored_as_model_failures():
    from phoneref.eval_runner import evaluate_tasks, load_eval_tasks, make_oracle_policy
    from phoneref.runner import PolicyTransportError

    tasks = load_eval_tasks(fresh_seed=5, eval_count=4, solve_oracle=True)
    calls = {"n": 0}

    def builder(task):
        if task is tasks[0]:
            def broken(*_a):
                raise PolicyTransportError("HTTP 404: no endpoints")
            return broken
        return make_oracle_policy(task)

    card = evaluate_tasks(tasks, builder)
    assert card["request_errors"] == 1 and card["count"] == len(tasks) - 1
    assert card["pass_rate"] == 1.0
