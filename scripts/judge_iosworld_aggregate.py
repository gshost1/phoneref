#!/usr/bin/env python3
"""Aggregate iOSWorld judge results into markdown tables (passes out of 133 per model).

usage: python3 -I scripts/judge_iosworld_aggregate.py [--results DIR] [--out FILE.md]
default DIR: runs/iosworld-artifacts/.judge-run/results

Pass = every rubric criterion satisfied AND the judge returned one result per rubric criterion
(n_satisfied == n_rubric, i.e. evaluate_trajectory score == 1.0). This is the paper's pass-rate
definition, made strict against a judge that returns fewer criteria than the rubric has.
Denominator is always the full task set (133): tasks with no result file (not judged / errored)
count as fail and score 0. Rubric score = mean of n_satisfied / n_rubric over all 133.
"""
import argparse
import json
import os
import pathlib

W = pathlib.Path(__file__).resolve().parent.parent
RUN = W / "runs" / "iosworld-artifacts" / ".judge-run"
MODELS = ["qwen35-4b-sft-bf16", "qwen35-4b-base", "inkling-v2-nvfp4", "inkling-base"]
CATS = ["single_app", "memory", "multi_app"]


def load(res_dir, m):
    rows = {}
    for tdir in sorted((RUN / m).iterdir()):
        tj = tdir / "task.json"
        if not tj.exists():
            continue
        t = json.loads(tj.read_text())
        rows[tdir.name] = {"category": t.get("category"), "orig_status": t.get("status"),
                           "timeout": bool(t.get("error") and "timeout" in str(t.get("error"))),
                           "n_rubric": len(t.get("rubric") or []), "res": None}
    for f in (res_dir / m).glob("*.json") if (res_dir / m).exists() else []:
        if ".error." in f.name or f.stem not in rows:
            continue
        rows[f.stem]["res"] = json.loads(f.read_text())
    return rows


def judge(row):
    r = row["res"]
    if not r or not r.get("evaluation"):
        return False, 0.0, None
    ev = r["evaluation"]
    rr = ev.get("rubric_results") or []
    n = row["n_rubric"]
    sat = sum(1 for x in rr if x.get("satisfied"))
    mismatch = n and len(rr) != n
    passed = bool(n) and sat >= n and len(rr) >= n
    score = min(sat, n) / n if n else float(bool(ev.get("success")))
    return passed, score, {"mismatch": bool(mismatch), "success_bool": bool(ev.get("success"))}


def pct(a, b):
    return f"{100.0 * a / b:.1f}%" if b else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(RUN / "results"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res_dir = pathlib.Path(args.results)
    stats = {}
    for m in MODELS:
        rows = load(res_dir, m)
        s = {"n": len(rows), "judged": 0, "pass": 0, "score": 0.0, "success_bool": 0, "mismatch": 0,
             "img_mismatch": 0, "cost": 0.0, "cat_n": {c: 0 for c in CATS}, "cat_pass": {c: 0 for c in CATS},
             "cat_score": {c: 0.0 for c in CATS}, "to_n": 0, "to_pass": 0, "ok_n": 0, "ok_pass": 0}
        for tid, row in rows.items():
            p, sc, info = judge(row)
            c = row["category"]
            s["cat_n"][c] = s["cat_n"].get(c, 0) + 1
            if info is not None:
                s["judged"] += 1
                s["success_bool"] += info["success_bool"]
                s["mismatch"] += info["mismatch"]
                s["img_mismatch"] += bool(row["res"].get("image_mismatch"))
                s["cost"] += row["res"].get("cost_usd") or 0
            s["pass"] += p
            s["score"] += sc
            s["cat_pass"][c] = s["cat_pass"].get(c, 0) + p
            s["cat_score"][c] = s["cat_score"].get(c, 0.0) + sc
            k = "to" if row["timeout"] else "ok"
            s[k + "_n"] += 1
            s[k + "_pass"] += p
        stats[m] = s
    labs = [m for m in MODELS if stats[m]["n"]]
    L = []
    L.append(f"Results dir: `{res_dir}`. Pass = all rubric criteria satisfied (strict). Denominator = all tasks; unjudged = fail.\n")
    L.append("| metric | " + " | ".join(labs) + " |")
    L.append("|---|" + "---|" * len(labs))

    def row(name, f):
        L.append(f"| {name} | " + " | ".join(f(stats[m]) for m in labs) + " |")

    row("tasks", lambda s: str(s["n"]))
    row("judged (result file)", lambda s: f'{s["judged"]}/{s["n"]}')
    row("**pass**", lambda s: f'**{s["pass"]}/{s["n"]} ({pct(s["pass"], s["n"])})**')
    for c in CATS:
        row(f"pass {c}", lambda s, c=c: f'{s["cat_pass"].get(c, 0)}/{s["cat_n"].get(c, 0)} ({pct(s["cat_pass"].get(c, 0), s["cat_n"].get(c, 0))})')
    row("mean rubric score (all tasks)", lambda s: f'{s["score"] / s["n"]:.3f}' if s["n"] else "-")
    for c in CATS:
        row(f"rubric score {c}", lambda s, c=c: f'{s["cat_score"].get(c, 0) / s["cat_n"][c]:.3f}' if s["cat_n"].get(c) else "-")
    row("pass among 420s timeouts", lambda s: f'{s["to_pass"]}/{s["to_n"]}')
    row("pass among non-timeouts", lambda s: f'{s["ok_pass"]}/{s["ok_n"]}')
    row("judge success=true (bool)", lambda s: f'{s["success_bool"]}/{s["n"]}')
    row("rubric-length mismatches", lambda s: str(s["mismatch"]))
    row("image-count mismatches", lambda s: str(s["img_mismatch"]))
    row("judge cost (USD)", lambda s: f'${s["cost"]:.2f}')
    txt = "\n".join(L) + "\n"
    print(txt)
    if args.out:
        pathlib.Path(args.out).write_text(txt)


if __name__ == "__main__":
    main()
