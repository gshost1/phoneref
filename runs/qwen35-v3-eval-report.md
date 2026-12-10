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
