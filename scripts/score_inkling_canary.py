#!/usr/bin/env python3
"""Score a judged iOSWorld results dir on the 12-task Inkling canary (Gate 2).

Usage:
  python3 scripts/score_inkling_canary.py inkling-v3-nvfp4 \
      [--baseline-dir DIR] [--v3-dir DIR] \
      [--artifacts DIR] [--baseline-artifacts DIR]

`results` is a judged results dir (``<task>.json`` files written by
``scripts/judge_iosworld_all.py``) or a model name that resolves to one under
``runs/iosworld-artifacts/.judge-run/results/<name>`` in this repo or any sibling
worktree.  Exit code: 0 = GATE 2 PASS, 1 = FAIL, 2 = usage / missing data.

Gate 2 = retain >= 4/5 base-PASS guards AND beat the baseline mean rubric on the
12 tasks AND (only when both artifact dirs are given) keep swipe share >= half of
base.  Behavioural metrics are read from ``events.jsonl`` files, either extracted
or inside ``traces-shard*.tar.gz`` (streamed, nothing is unpacked to disk).
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CANARY_FILE = REPO / "runs" / "iosworld-meta" / "inkling-canary-12.txt"

GUARDS = ["clouddrive-001", "caltrack-001", "trailblaze-004", "megamart-001", "cityride-001"]
NEAR_MISS = ["cinephile-001", "clouddocs-004", "dinespot-001", "splitpay-001", "clock-001"]
RECOVERY = ["mail-002", "teamchat-003"]
CANARY = GUARDS + NEAR_MISS + RECOVERY
GROUPS = [
    ("base-PASS guards (retention)", GUARDS),
    ("base-LOOP near-misses", NEAR_MISS),
    ("base-FAIL recovery targets", RECOVERY),
]

WORKTREES = "/home/george/.t3/worktrees/halo-hackathon"
DEFAULT_BASELINE = (
    f"{WORKTREES}/feat-iosworld-6model-ev-ba16d31475871d25/runs/iosworld-artifacts/"
    ".judge-run/results/inkling-base"
)
DEFAULT_V3 = (
    f"{WORKTREES}/feat-iosworld-v3-inklin-ea68a09819e1aca4/runs/iosworld-artifacts/"
    ".judge-run/results/inkling-v3-nvfp4"
)

MIN_GUARDS_RETAINED = 4
MIN_SWIPE_RATIO = 0.5
LOOP_REPEAT = 3  # consecutive identical actions that count as a loop


# --------------------------------------------------------------------------- loading
def resolve_results(spec: str) -> Path:
    p = Path(spec)
    if p.is_dir():
        return p
    pattern = f"runs/iosworld-artifacts/.judge-run/results/{spec}"
    for root in [str(REPO), *sorted(glob.glob(f"{WORKTREES}/*"))]:
        cand = Path(root) / pattern
        if cand.is_dir():
            return cand
    raise FileNotFoundError(f"no judged results dir for {spec!r}")


def load_results(d: Path, tasks=CANARY) -> dict:
    """task -> {success, score, shard_dir}; absent tasks are omitted. success = clean run + all rubric criteria."""
    out = {}
    for t in tasks:
        f = Path(d) / f"{t}.json"
        if not f.is_file():
            continue
        j = json.loads(f.read_text())
        ev = j.get("evaluation") or {}
        rr = ev.get("rubric_results") or []
        # A pass needs a clean run (orig_status "ok", not timed out / failed) AND every rubric criterion satisfied:
        # `evaluation.success` alone also credits timed-out runs (base cinephile-001: failed, all criteria met).
        passed = j.get("orig_status") == "ok" and bool(rr) and all(c.get("satisfied") for c in rr)
        out[t] = {
            "success": passed,
            "score": float(ev.get("score") or 0.0),
            "shard_dir": j.get("shard_dir") or "",
        }
    return out


# --------------------------------------------------------------------------- behaviour
_EVENTS_RE = re.compile(r"(?:^|/)runs/([^/]+)/\d+-\1/events\.jsonl$")


def _action_names(lines) -> list:
    acts = []
    for line in lines:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            j = json.loads(line)
        except ValueError:
            continue
        if j.get("event") != "summary":
            continue
        s = str(j.get("summary", ""))
        name = s.split(" ", 1)[0].strip()
        if s.startswith("unusable model output"):
            name = "unusable"
        acts.append((name, s))
    return acts


def collect_actions(art_dir: Path, tasks=CANARY, prefer: dict | None = None) -> dict:
    """task -> list[(action_name, raw_summary)] from extracted events.jsonl or traces tarballs."""
    prefer = prefer or {}
    found: dict = {}  # task -> (path_str, actions)

    def keep(task, path_str, acts):
        old = found.get(task)
        want = prefer.get(task)
        if old is None or (want and want in path_str and want not in old[0]):
            found[task] = (path_str, acts)
        elif not want:
            found[task] = (path_str, acts)

    wanted = set(tasks)
    art_dir = Path(art_dir)
    for f in sorted(art_dir.rglob("events.jsonl")):
        m = _EVENTS_RE.search(f.as_posix())
        if m and m.group(1) in wanted:
            keep(m.group(1), f.as_posix(), _action_names(f.read_text().splitlines()))
    for tb in sorted(art_dir.rglob("traces-shard*.tar.gz")):
        with tarfile.open(tb, "r|gz") as tf:
            for member in tf:
                m = _EVENTS_RE.search(member.name)
                if not (m and m.group(1) in wanted and member.isfile()):
                    continue
                data = tf.extractfile(member).read().decode("utf-8", "replace")
                keep(m.group(1), f"{tb.as_posix()}::{member.name}", _action_names(data.splitlines()))
    return {t: v[1] for t, v in found.items()}


def behaviour(actions_by_task: dict) -> dict | None:
    """swipe/snapshot share of all actions, done share of tasks, loop count."""
    if not actions_by_task:
        return None
    total = swipe = snap = done_tasks = loops = 0
    for acts in actions_by_task.values():
        names = [a[0] for a in acts]
        total += len(names)
        swipe += names.count("swipe")
        snap += names.count("snapshot")
        has_done = "done" in names
        done_tasks += has_done
        run = best = 0
        prev = None
        for _, raw in acts:
            run = run + 1 if raw == prev else 1
            best = max(best, run)
            prev = raw
        if (not has_done) or best >= LOOP_REPEAT:
            loops += 1
    n = len(actions_by_task)
    return {
        "tasks": n,
        "actions": total,
        "swipe_pct": 100.0 * swipe / total if total else 0.0,
        "snapshot_pct": 100.0 * snap / total if total else 0.0,
        "done_pct": 100.0 * done_tasks / n,
        "loops": loops,
    }


# --------------------------------------------------------------------------- scoring
def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def score(cand: dict, base: dict, cand_beh=None, base_beh=None) -> dict:
    """Pure scoring. cand/base: task -> {success, score}. Missing candidate task = fail, 0.0."""
    def row(t, d):
        r = d.get(t)
        return (r["success"], r["score"]) if r else (False, 0.0)

    missing = [t for t in CANARY if t not in cand]
    base_missing = [t for t in CANARY if t not in base]
    c_pass = sum(row(t, cand)[0] for t in CANARY)
    b_pass = sum(row(t, base)[0] for t in CANARY)
    c_mean = _mean(row(t, cand)[1] for t in CANARY)
    b_mean = _mean(row(t, base)[1] for t in CANARY)

    groups = []
    for name, ts in GROUPS:
        cp = sum(row(t, cand)[0] for t in ts)
        bp = sum(row(t, base)[0] for t in ts)
        cm = _mean(row(t, cand)[1] for t in ts)
        bm = _mean(row(t, base)[1] for t in ts)
        flips = [t for t in ts if row(t, cand)[0] and not row(t, base)[0]]
        regress = [t for t in ts if row(t, base)[0] and not row(t, cand)[0]]
        groups.append({
            "name": name, "n": len(ts), "cand_pass": cp, "base_pass": bp,
            "cand_mean": cm, "base_mean": bm, "delta": cm - bm,
            "flips": flips, "regressions": regress,
        })

    guards_kept = sum(row(t, cand)[0] for t in GUARDS)
    checks = {
        "guards_retained": (guards_kept >= MIN_GUARDS_RETAINED,
                            f"{guards_kept}/5 base-PASS guards retained (need >= {MIN_GUARDS_RETAINED})"),
        "beats_base_mean": (c_mean > b_mean,
                            f"mean rubric {c_mean:.4f} vs base {b_mean:.4f} (must be strictly higher)"),
    }
    if cand_beh and base_beh and base_beh["swipe_pct"] > 0:
        ratio = cand_beh["swipe_pct"] / base_beh["swipe_pct"]
        checks["swipe_not_collapsed"] = (
            ratio >= MIN_SWIPE_RATIO,
            f"swipe share {cand_beh['swipe_pct']:.1f}% vs base {base_beh['swipe_pct']:.1f}% "
            f"(ratio {ratio:.3f}, need >= {MIN_SWIPE_RATIO})",
        )
    if missing:
        checks["complete"] = (False, f"candidate is missing canary tasks: {', '.join(missing)}")
    verdict = "PASS" if all(ok for ok, _ in checks.values()) else "FAIL"
    return {
        "verdict": verdict, "checks": checks, "groups": groups,
        "cand_pass": c_pass, "base_pass": b_pass, "cand_mean": c_mean, "base_mean": b_mean,
        "missing": missing, "base_missing": base_missing,
        "per_task": {t: {"cand": row(t, cand), "base": row(t, base)} for t in CANARY},
    }


# --------------------------------------------------------------------------- report
def _beh_line(label, b):
    if not b:
        return f"  {label:<10} (no artifacts)"
    return (f"  {label:<10} swipe {b['swipe_pct']:5.1f}%  snapshot {b['snapshot_pct']:5.1f}%  "
            f"done {b['done_pct']:5.1f}%  loops {b['loops']}/{b['tasks']}  ({b['actions']} actions)")


def render(res: dict, cand_name: str, base_name: str, extra=None, cand_beh=None, base_beh=None,
           extra_name="v3") -> str:
    L = []
    L.append(f"CANARY 12 — {cand_name} vs {base_name}")
    L.append("")
    L.append(f"  {'task':<16} {'group':<9} {base_name[:12]:>12} {cand_name[:12]:>12}")
    gname = {**{t: "guard" for t in GUARDS}, **{t: "near-miss" for t in NEAR_MISS},
             **{t: "recovery" for t in RECOVERY}}
    for t in CANARY:
        (cs, csc), (bs, bsc) = res["per_task"][t]["cand"], res["per_task"][t]["base"]
        L.append(f"  {t:<16} {gname[t]:<9} {('PASS' if bs else 'fail'):>5} {bsc:6.3f} "
                 f"{('PASS' if cs else 'fail'):>5} {csc:6.3f}")
    L.append("")
    L.append(f"Overall: {res['cand_pass']}/12 pass, mean rubric {res['cand_mean']:.4f}  "
             f"(base {res['base_pass']}/12, {res['base_mean']:.4f}; delta {res['cand_mean'] - res['base_mean']:+.4f})")
    L.append("")
    for g in res["groups"]:
        L.append(f"{g['name']}: {g['cand_pass']}/{g['n']} pass (base {g['base_pass']}/{g['n']}), "
                 f"mean {g['cand_mean']:.4f} vs {g['base_mean']:.4f} (delta {g['delta']:+.4f})"
                 + (f"; flips {','.join(g['flips'])}" if g["flips"] else "")
                 + (f"; regressions {','.join(g['regressions'])}" if g["regressions"] else ""))
    if cand_beh or base_beh:
        L.append("")
        L.append("Behaviour on the 12 tasks (share of actions; done% = tasks that called done()):")
        L.append(_beh_line("base", base_beh))
        L.append(_beh_line("candidate", cand_beh))
    if extra:
        L.append("")
        L.append(f"Reference {extra_name}: {extra['cand_pass']}/12 pass, mean {extra['cand_mean']:.4f}")
    L.append("")
    for name, (ok, msg) in res["checks"].items():
        L.append(f"  [{'ok' if ok else 'XX'}] {name}: {msg}")
    L.append("")
    L.append(f"GATE 2 VERDICT: {res['verdict']}")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="judged results dir or model name")
    ap.add_argument("--baseline-dir", default=DEFAULT_BASELINE)
    ap.add_argument("--v3-dir", default=DEFAULT_V3, help="reference run printed for context")
    ap.add_argument("--artifacts", help="candidate artifact shard dir (behaviour metrics)")
    ap.add_argument("--baseline-artifacts", help="baseline artifact dir (needed for the swipe check)")
    ap.add_argument("--json", action="store_true", help="print JSON instead of the text report")
    a = ap.parse_args(argv)

    try:
        cdir, bdir = resolve_results(a.results), resolve_results(a.baseline_dir)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    cand, base = load_results(cdir), load_results(bdir)
    if not base:
        print(f"error: no canary tasks in baseline dir {bdir}", file=sys.stderr)
        return 2
    if not cand:
        print(f"error: no canary tasks in results dir {cdir}", file=sys.stderr)
        return 2

    cand_beh = base_beh = None
    if a.artifacts:
        cand_beh = behaviour(collect_actions(Path(a.artifacts), prefer={t: v["shard_dir"] for t, v in cand.items()}))
    if a.baseline_artifacts:
        base_beh = behaviour(collect_actions(Path(a.baseline_artifacts), prefer={t: v["shard_dir"] for t, v in base.items()}))

    res = score(cand, base, cand_beh, base_beh)
    extra = None
    if a.v3_dir and Path(a.v3_dir).resolve() != cdir.resolve():
        try:
            v3 = load_results(resolve_results(a.v3_dir))
            extra = score(v3, base) if v3 else None
        except FileNotFoundError:
            pass
    if a.json:
        print(json.dumps({k: v for k, v in res.items() if k != "checks"} |
                         {"checks": {k: {"ok": ok, "msg": m} for k, (ok, m) in res["checks"].items()},
                          "candidate_behaviour": cand_beh, "baseline_behaviour": base_beh}, indent=2))
    else:
        print(render(res, cdir.name, bdir.name, extra, cand_beh, base_beh))
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
