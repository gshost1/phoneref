"""Inkling canary (Gate 2): task list, scoring logic, verdict thresholds, real v3-vs-base FAIL."""

from __future__ import annotations

import importlib.util
import json
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("score_inkling_canary", ROOT / "scripts" / "score_inkling_canary.py")
sc = importlib.util.module_from_spec(spec)
sys.modules["score_inkling_canary"] = sc
spec.loader.exec_module(sc)


def _run(passing=(), scores=None):
    """Build a task -> result map. Tasks in `passing` get success + 1.0 unless `scores` overrides."""
    scores = scores or {}
    out = {}
    for t in sc.CANARY:
        s = scores.get(t, 1.0 if t in passing else 0.0)
        out[t] = {"success": t in passing, "score": s, "shard_dir": ""}
    return out


BASE = _run(passing=sc.GUARDS + ["cinephile-001"],
            scores={"clouddocs-004": 0.67, "dinespot-001": 0.67, "splitpay-001": 0.71,
                    "clock-001": 0.5, "mail-002": 0.6, "teamchat-003": 0.14})


def test_canary_file_matches_constants():
    ids = (ROOT / "runs" / "iosworld-meta" / "inkling-canary-12.txt").read_text().split()
    assert ids == sc.CANARY
    assert len(set(ids)) == 12
    assert len(sc.GUARDS) == 5 and len(sc.NEAR_MISS) == 5 and len(sc.RECOVERY) == 2


def test_identical_run_fails_because_it_must_strictly_beat_base():
    r = sc.score(BASE, BASE)
    assert r["verdict"] == "FAIL"
    assert r["checks"]["guards_retained"][0] and not r["checks"]["beats_base_mean"][0]


def test_better_run_passes():
    cand = _run(passing=sc.GUARDS + sc.NEAR_MISS[:4] + sc.RECOVERY)
    r = sc.score(cand, BASE)
    assert r["verdict"] == "PASS"
    assert r["cand_pass"] == 11
    near = r["groups"][1]
    assert near["flips"] == ["clouddocs-004", "dinespot-001", "splitpay-001"] and near["delta"] > 0
    assert r["groups"][2]["flips"] == sc.RECOVERY


@pytest.mark.parametrize("dropped,verdict", [(1, "PASS"), (2, "FAIL")])
def test_guard_retention_threshold(dropped, verdict):
    lost = sc.GUARDS[:dropped]
    passing = [t for t in sc.GUARDS if t not in lost] + sc.NEAR_MISS + sc.RECOVERY
    r = sc.score(_run(passing=passing, scores={t: 0.9 for t in lost}), BASE)
    assert r["checks"]["guards_retained"][0] is (dropped == 1)
    assert r["checks"]["beats_base_mean"][0]  # gate failure is purely retention
    assert r["verdict"] == verdict


def test_missing_tasks_fail_the_gate():
    cand = _run(passing=sc.CANARY)
    del cand["mail-002"]
    r = sc.score(cand, BASE)
    assert r["missing"] == ["mail-002"]
    assert r["verdict"] == "FAIL" and not r["checks"]["complete"][0]


def test_swipe_collapse_check_only_with_behaviour():
    cand = _run(passing=sc.CANARY)
    assert "swipe_not_collapsed" not in sc.score(cand, BASE)["checks"]
    base_b = {"swipe_pct": 20.0}
    assert sc.score(cand, BASE, {"swipe_pct": 9.9}, base_b)["verdict"] == "FAIL"
    ok = sc.score(cand, BASE, {"swipe_pct": 10.0}, base_b)
    assert ok["checks"]["swipe_not_collapsed"][0] and ok["verdict"] == "PASS"


def _events(actions):
    rows = [{"event": "observation", "step": 1}]
    for i, a in enumerate(actions, 1):
        rows.append({"event": "summary", "step": i, "summary": a})
    return "\n".join(json.dumps(r) for r in rows) + "\n"


def test_behaviour_metrics_from_extracted_and_tarball(tmp_path):
    d = tmp_path / "ext" / "runs" / "clock-001" / "01-clock-001"
    d.mkdir(parents=True)
    (d / "events.jsonl").write_text(_events(['open_app {"app": "Clock"}', 'swipe {"direction": "up"}',
                                            'snapshot {}', 'done {"summary": "ok"}']))
    # tarball with a looping task (3 identical swipes, never calls done)
    src = tmp_path / "src" / "runs" / "mail-002" / "01-mail-002"
    src.mkdir(parents=True)
    (src / "events.jsonl").write_text(_events(['swipe {"direction": "up"}'] * 3
                                             + ["unusable model output: bad args"]))
    tb = tmp_path / "ext" / "traces-shard0.tar.gz"
    with tarfile.open(tb, "w:gz") as tf:
        tf.add(src / "events.jsonl", arcname="runs/mail-002/01-mail-002/events.jsonl")
    acts = sc.collect_actions(tmp_path / "ext")
    assert set(acts) == {"clock-001", "mail-002"}
    b = sc.behaviour(acts)
    assert b["tasks"] == 2 and b["actions"] == 8
    assert b["swipe_pct"] == pytest.approx(100 * 4 / 8)
    assert b["snapshot_pct"] == pytest.approx(100 * 1 / 8)
    assert b["done_pct"] == 50.0 and b["loops"] == 1


def _write(d, task, status, rubric, success):
    (d / f"{task}.json").write_text(json.dumps({"orig_status": status, "shard_dir": "",
                                                "evaluation": {"success": success, "score": 1.0,
                                                               "rubric_results": [{"satisfied": s} for s in rubric]}}))


def test_pass_needs_clean_run_and_every_rubric_criterion(tmp_path):
    _write(tmp_path, "clouddrive-001", "ok", [True, True], True)
    _write(tmp_path, "caltrack-001", "failed", [True, True], True)  # timed out but all criteria met: NOT a pass
    _write(tmp_path, "trailblaze-004", "ok", [True, False], True)  # a criterion missed, success flag set: not a pass
    _write(tmp_path, "megamart-001", "ok", [], True)  # no rubric results: not a pass
    r = sc.load_results(tmp_path, tasks=["clouddrive-001", "caltrack-001", "trailblaze-004", "megamart-001"])
    assert {t: v["success"] for t, v in r.items()} == {"clouddrive-001": True, "caltrack-001": False,
                                                       "trailblaze-004": False, "megamart-001": False}


def test_render_contains_verdict_line():
    text = sc.render(sc.score(BASE, BASE), "cand", "base")
    assert text.rstrip().endswith("GATE 2 VERDICT: FAIL")


# Real saved results: v3 must FAIL the canary (it collapsed retention on base-PASS tasks).
@pytest.mark.skipif(not (Path(sc.DEFAULT_BASELINE).is_dir() and Path(sc.DEFAULT_V3).is_dir()),
                    reason="saved iosworld judged results not on this machine")
def test_real_v3_fails_vs_base(capsys):
    rc = sc.main(["inkling-v3-nvfp4"])
    out = capsys.readouterr().out
    assert rc == 1 and "GATE 2 VERDICT: FAIL" in out
    r = sc.score(sc.load_results(Path(sc.DEFAULT_V3)), sc.load_results(Path(sc.DEFAULT_BASELINE)))
    assert r["cand_pass"] == 3 and r["base_pass"] == 5  # base cinephile-001 timed out: not a pass
    assert sum(sc.load_results(Path(sc.DEFAULT_V3))[t]["success"] for t in sc.GUARDS) == 1
    assert r["groups"][2]["flips"] == sc.RECOVERY
