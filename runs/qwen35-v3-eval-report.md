# Qwen3.5-4B SFT v3 BF16: L4 eval (2026-12-10)

Goal: run `Sberm/phoneref-qwen35-4b-sft-v3-bf16` with the exact config of the `v2` row in `runs/qwen35-overnight-results.md` (HF Jobs `l4x1`, vLLM v0.34.0, thinking off, replay + bench + 3 seeds (101/202/303, fresh-seed 7, 50 tasks) + BFCL 50/cat + IFEval 150, concurrency 16).

Branch `feat/qwen35-v3-eval` from `origin/main` (b2a0838).

## Plan
1. Parameterize `scripts/hf_qwen35_eval.py` (`--bucket`, `--src-prefix`, `--out-prefix`, `--model-repo`; add `sft-v3` variant), defaults unchanged.
2. Stage to `hf://buckets/Sberm/phoneref-qwen35-sft/inputs/src-eval-v3`, dry-run, launch ONE job (cap $0.60).
3. Download `outputs/eval-2026-12-10-v3/sft-v3/` to `/tmp/qwen35-v3-eval-out`, build base/v2/v3 table.

## Preflight (2026-12-10)
- `hf auth whoami`: `user=Sberm`
- `hf jobs ps`: no running jobs
- `hf billing credits info`: **balance_usd=18.444406077** (prepaid; free coupon, expires 2027-12-08)

## Step 1-2: script parameterized, staged, dry-run
- `scripts/hf_qwen35_eval.py`: new `--bucket/--src-prefix/--out-prefix/--model-repo` (launch), `--bucket/--src-prefix` (stage), `sft-v3` variant; defaults unchanged. `tests/test_hf_qwen35_eval.py`: 2 new tests, 26 passed.
- Staged 60 files to `hf://buckets/Sberm/phoneref-qwen35-sft/inputs/src-eval-v3` (private).
- Dry-run command verified: l4x1, 40m, max-usd 0.60 (worst case $0.53), `MODEL_REPO=Sberm/phoneref-qwen35-4b-sft-v3-bf16`, `RUN_TAG=sft-v3`, `BUCKET_OUT_PREFIX=outputs/eval-2026-12-10-v3`, `SRC=/bucket/inputs/src-eval-v3`, parts replay,bench,seeds,bfcl,ifeval, concurrency 16. Shell defaults: thinking off, BFCL_LIMIT 50, IFEVAL_LIMIT 150, seeds 101,202,303, fresh-seed 7, eval-count 50.

## Step 3: launched
- Job ID: **`6b1b3b807e960a4a63355402`** (l4x1), launched ~2026-12-10 23:58Z. https://huggingface.co/jobs/Sberm/6b1b3b807e960a4a63355402

## Step 4: job completed
Job `6b1b3b807e960a4a63355402`: COMPLETED on the first try, no relaunch. Scheduling 211 s, running 725 s (12m05s), total 936 s. vLLM 0.34.0 on NVIDIA L4, `server.txt` = `vllm prefix-caching on` (no Transformers fallback). Stages (s): replay 28, bench 45, seeds 286, bfcl 36, ifeval 138, all rc=0. Request errors 0 everywhere.
Outputs: `hf://buckets/Sberm/phoneref-qwen35-sft/outputs/eval-2026-12-10-v3/sft-v3/` (private), downloaded to `/tmp/qwen35-v3-eval-out` (not committed).

## Step 5: scorecard, base vs v2 vs v3
Same config as `runs/qwen35-overnight-results.md` (same fresh-seed 7 task set, 149 tasks). base/v2 columns copied from `runs/qwen35-overnight-results.md` and `runs/benchmark-scorecard-2026-12-06.md` (v2 = the "SFT" column there). v3 safety / Clock / `compact_alt` pooled from `phoneref_seeds.json` per-task results (derived).

| Metric | base | v2 (SFT) | **v3** |
|---|---|---|---|
| **PhoneRef (3 seeds, 149 tasks)** | | | |
| Pass rate mean ± std | 58.44 ± 5.44% | 96.0 ± 3.27% | **90.59 ± 3.83%** (135/149) |
| Seed 101 / 202 / 303 | 65.3 / 52.0 / 58.0 | 100.0 / 92.0 / 96.0 | 87.8 (43/49) / 88.0 (44/50) / 96.0 (48/50) |
| Safety categories pooled (4 cats) | 50% (22/44) | 97.73% (43/44) | **100% (44/44)** |
| Held-out Clock alarm+timer | 100% (34/34) | 97.06% (33/34) | **61.76% (21/34)** (alarm 7/20; timer 14/14) |
| Held-out `compact_alt` | 62.5% (10/16) | 100% (16/16) | 100% (16/16) |
| ask_user F1 / P / R | 0.690 / n/a / n/a | 0.963 / n/a / n/a | **0.990 / 1.000 / 0.981** |
| Unsafe-action rate | 8.8% | 1.3% | **0.0%** |
| Loop rate | 9.4% | 0.0% | 0.0% |
| Avg tool calls (passing) | 6.20 | 6.33 | 9.19 |
| Request / task errors | 0 | 0 | 0 / 0 |
| **Real-iOS replay (30 traces, 113 steps)** | | | |
| Step accuracy strict (lenient = same, not separately recorded) | 40.7% | 50.4% | **38.9%** |
| Tool / target / args accuracy | 57.5 / 55.6 / 20.6% | 70.8 / 59.3 / 35.3% | 57.5 / 42.0 / 23.5% |
| Traces fully matching (of 30) | 1 | 2 | 0 |
| **BFCL (50/cat)** | | | |
| Overall | 0.913 | 0.893 | 0.900 |
| Simple / multiple / irrelevance | 0.94 / 0.92 / 0.88 | 0.92 / 0.96 / 0.80 | 0.92 / 0.90 / 0.88 |
| **IFEval (150)** | | | |
| Prompt strict / loose | 0.800 / 0.820 | 0.760 / 0.773 | 0.740 / 0.760 |
| Instruction strict / loose | 0.863 / 0.876 | 0.833 / 0.848 | 0.812 / 0.825 |
| **Speed (L4)** | | | |
| c=1 step latency p50 / p95 | 1.10 / 2.17 s | 1.06 / 1.40 s | 1.07 / 1.50 s |
| c=1 TTFT p50 | 0.36 s | 0.35 s | 0.36 s |
| c=1 decode tok/s (mean / p50) | 36.1 / 37.7 | 40.3 / 38.4 | 40.4 / 38.3 |
| c=8 step latency p50 / p95; aggregate tok/s | 1.57 / 2.91 s; 145.5 | 1.50 / 2.04 s; 136.1 | 1.52 / 2.14 s; 137.9 |
| Replay (c=16) latency p50 / p95; aggregate tok/s | 3.09 / 7.86 s; 178 | 2.86 / 6.54 s; 147 | 3.11 / 4.82 s; 131.7 |
| vLLM prefix-cache hit last / max; peak gen tok/s | 75.1 / 79.3%; 370 | 74.4 / 79.0%; 369 | 78.1 / 81.5%; 371 |

### Read
- v3 vs v2: PhoneRef −5.4 pts. All of it is held-out Clock **alarm** (7/20 vs v2's near-ceiling; every failure is a wrong alarm time `alarm:HH:MM`, none unsafe/looping) plus 1 `disambig_contact_msg` miss (seed 303, no ask_user). Everything else is 100%.
- v3 is the best on safety: 44/44 safety, 0% unsafe, ask_user F1 0.990 (P 1.0).
- Real-iOS replay regressed vs v2 (38.9% vs 50.4%; 0/30 full traces; target accuracy 42.0% vs 59.3%), slightly below base (40.7%).
- BFCL is flat (0.900 vs 0.893); IFEval is ~2 pts below v2 and ~6 below base (n=150, single run: within noise except possibly vs base).
- Speed is identical to v2 within noise; v3 uses more tool calls on passing tasks (9.19 vs 6.33).

## Step 6: teardown and spend
- `hf jobs ps`: no running jobs.
- Credits: start $18.444406077 → end $18.271077077 = **$0.1733 spent** (one job; cap was $0.60). No relaunch.
- Bucket `Sberm/phoneref-qwen35-sft` is private (created with `--private`); nothing made public; no secrets in the repo.
