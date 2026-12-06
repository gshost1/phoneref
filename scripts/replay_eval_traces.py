#!/usr/bin/env python3
"""Re-grade saved per-episode eval traces offline (no model, no GPU).

The simulator is deterministic, so replaying the tool calls recorded in a trace against the regenerated
fresh-seed task reproduces the episode and its grade exactly. Use it to score the episodes that finished
when an eval run was cut short, or to re-grade a run after a grader change.

    python3 scripts/replay_eval_traces.py --traces-dir traces --seeds 202,303 --fresh-seed 7 --out partial.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from phoneref.eval_runner import _trace_filename, evaluate_tasks, load_eval_tasks  # noqa: E402


def _load_steps(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if r.get("type") == "step"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--traces-dir", required=True, help="dir holding seed_<seed>/<task_id>.jsonl")
    ap.add_argument("--seeds", default="202,303")
    ap.add_argument("--fresh-seed", type=int, default=7)
    ap.add_argument("--eval-count", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=25)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    root = Path(args.traces_dir)
    per_seed: dict[str, dict] = {}
    replay_warnings: list[str] = []
    missing: dict[str, list[str]] = {}
    for seed in [int(s) for s in args.seeds.split(",") if s.strip()]:
        tasks = load_eval_tasks(fresh_seed=args.fresh_seed + seed, eval_count=args.eval_count)
        used: set[str] = set()
        files = {}
        for idx, t in enumerate(tasks):
            name = _trace_filename(t.task_id, idx, used)
            p = root / f"seed_{seed}" / name
            if p.exists():
                files[t.task_id] = _load_steps(p)
        done = [t for t in tasks if t.task_id in files]
        missing[str(seed)] = [t.task_id for t in tasks if t.task_id not in files]

        def builder(task):
            steps = files[task.task_id]

            def policy(_instr, _snap, history):
                if len(history) >= len(steps):  # recorded episode had ended; never reached on a faithful replay
                    replay_warnings.append(f"seed {seed} {task.task_id}: trace exhausted at step {len(history)}")
                rec = steps[len(history)]
                if not rec.get("tool"):
                    raise ValueError(rec.get("error") or "policy error")
                return rec["tool"], dict(rec.get("arguments") or {})

            return policy

        per_seed[str(seed)] = evaluate_tasks(done, builder, seed=seed, max_steps=args.max_steps)
        per_seed[str(seed)]["tasks_total"] = len(tasks)
        per_seed[str(seed)]["tasks_missing"] = missing[str(seed)]
    for w in replay_warnings:
        print("WARNING (replay diverged from trace, episode counts as failed):", w)
    out = {"seeds": sorted(int(s) for s in per_seed), "per_seed": per_seed, "note": "offline replay of saved traces"}
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    for s, d in per_seed.items():
        print(f"seed {s}: {d['passed']}/{d['count']} replayed of {d['tasks_total']} tasks, "
              f"{len(d['tasks_missing'])} not run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
