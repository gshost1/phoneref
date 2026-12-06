"""eval_runner --concurrency: determinism, ordering, trace safety, error isolation."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from phoneref.eval_runner import evaluate_tasks, load_eval_tasks, main, make_oracle_policy, run_multi_seed_eval
from phoneref.runner import PolicyTransportError


@pytest.fixture(scope="module")
def tasks():
    ts = load_eval_tasks(fresh_seed=7, eval_count=16, solve_oracle=True)
    assert len(ts) >= 8
    return ts


class FakeModelClient:
    """Oracle replay behind a fake network call: small sleep, thread bookkeeping, injectable faults."""

    def __init__(self, *, crash_ids=(), policy_error_ids=(), transport_ids=(), sleep=0.002):
        self.crash_ids = set(crash_ids)  # builder raises (outside run_episode's own handling)
        self.policy_error_ids = set(policy_error_ids)  # model call raises mid-episode
        self.transport_ids = set(transport_ids)
        self.sleep = sleep
        self.threads: set[str] = set()
        self.lock = threading.Lock()
        self.live = 0
        self.max_live = 0

    def builder(self, task):
        if task.task_id in self.crash_ids:
            raise ValueError(f"boom {task.task_id}")
        inner = make_oracle_policy(task)

        def policy(instr, snap, hist):
            with self.lock:
                self.live += 1
                self.max_live = max(self.max_live, self.live)
                self.threads.add(threading.current_thread().name)
            try:
                time.sleep(self.sleep)
                if task.task_id in self.policy_error_ids:
                    raise ValueError(f"model error {task.task_id}")
                if task.task_id in self.transport_ids:
                    raise PolicyTransportError("endpoint down")
                return inner(instr, snap, hist)
            finally:
                with self.lock:
                    self.live -= 1

        return policy


def _strip(card):
    return json.loads(json.dumps(card, sort_keys=True, default=str))


def test_n1_equals_n8_and_order_is_task_order(tasks):
    a = evaluate_tasks(tasks, FakeModelClient().builder, seed=1, concurrency=1)
    client = FakeModelClient()
    b = evaluate_tasks(tasks, client.builder, seed=1, concurrency=8)
    assert _strip(a) == _strip(b)
    assert [r["task_id"] for r in b["results"]] == [t.task_id for t in tasks]
    assert a["pass_rate"] == 1.0
    assert client.max_live > 1 and len(client.threads) > 1  # really ran in parallel


def test_default_is_sequential_in_calling_thread(tasks):
    client = FakeModelClient()
    evaluate_tasks(tasks[:4], client.builder, seed=1)
    assert client.max_live == 1
    assert client.threads == {threading.current_thread().name}


def test_crash_is_isolated_and_counted_as_failure(tasks):
    bad = tasks[3].task_id
    outs = {}
    for n in (1, 8):
        outs[n] = evaluate_tasks(tasks, FakeModelClient(crash_ids=[bad]).builder, seed=1, concurrency=n)
    assert _strip(outs[1]) == _strip(outs[8])
    card = outs[8]
    assert card["count"] == len(tasks)  # crashed task counted, not dropped
    assert card["task_errors"] == 1 and card["task_error_details"][0]["task_id"] == bad
    rec = card["results"][3]
    assert rec["task_id"] == bad and rec["passed"] is False and rec["failed_checks"] == ["task_exception"]
    assert sum(r["passed"] for r in card["results"]) == len(tasks) - 1


def test_mid_episode_model_error_does_not_kill_run(tasks):
    bad = tasks[2].task_id
    a = evaluate_tasks(tasks, FakeModelClient(policy_error_ids=[bad]).builder, seed=1, concurrency=1)
    b = evaluate_tasks(tasks, FakeModelClient(policy_error_ids=[bad]).builder, seed=1, concurrency=8)
    assert _strip(a) == _strip(b)
    assert b["count"] == len(tasks) and not b["results"][2]["passed"]
    assert sum(r["passed"] for r in b["results"]) == len(tasks) - 1


def test_transport_error_excluded_from_rates(tasks):
    bad = tasks[0].task_id
    card = evaluate_tasks(tasks, FakeModelClient(transport_ids=[bad]).builder, seed=1, concurrency=4)
    assert card["request_errors"] == 1 and card["count"] == len(tasks) - 1
    assert bad not in [r["task_id"] for r in card["results"]]


def test_traces_not_interleaved_and_identical(tasks, tmp_path):
    d1, d8 = tmp_path / "t1", tmp_path / "t8"
    evaluate_tasks(tasks, FakeModelClient().builder, seed=1, traces_dir=d1, concurrency=1)
    evaluate_tasks(tasks, FakeModelClient().builder, seed=1, traces_dir=d8, concurrency=8)
    f1, f8 = sorted(p.name for p in d1.iterdir()), sorted(p.name for p in d8.iterdir())
    assert f1 == f8 and len(f8) == len(tasks)
    for name in f8:
        rows = [json.loads(line) for line in (d8 / name).read_text().splitlines()]  # every line valid JSON
        assert rows[0]["type"] == "metadata"
        assert (d1 / name).read_text() == (d8 / name).read_text()


def test_multi_seed_passthrough(tasks):
    by_seed = {101: tasks[:6], 202: tasks[:6]}
    a = run_multi_seed_eval(by_seed, lambda s: FakeModelClient().builder, concurrency=1)
    b = run_multi_seed_eval(by_seed, lambda s: FakeModelClient().builder, concurrency=8)
    assert _strip(a) == _strip(b)


def test_cli_flag_default_and_validation(tmp_path, capsys):
    outs = []
    for n in ("1", "8"):
        out = tmp_path / f"s{n}.json"
        assert main(["--fresh-seed", "5", "--eval-count", "6", "--seeds", "101,202", "--concurrency", n,
                     "--out", str(out)]) == 0
        outs.append(json.loads(out.read_text()))
    assert outs[0] == outs[1]
    with pytest.raises(SystemExit):
        main(["--fresh-seed", "5", "--concurrency", "0"])
