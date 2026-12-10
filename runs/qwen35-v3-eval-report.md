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
