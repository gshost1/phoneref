# Inkling-2-Mini canary (Gate 2) + Offline GRPO readiness

Branch `feat/inkling-canary-grpo-prep` (from `origin/feat/sft-v3-data-fix`). $0 local work only.

## Checkpoint log
- [x] Branch created; verified `scripts/hf_iosworld_serve.py`, `scripts/judge_iosworld_all.py`, `phoneref/whitecircle_offline.py`, recipe, prep script, test all present.
- [x] `runs/iosworld-meta/inkling-canary-12.txt` (12 ids), `scripts/score_inkling_canary.py`, `tests/test_inkling_canary.py` written. v3-nvfp4 vs inkling-base: **FAIL** (3/12 vs 6/12; mean 0.530 vs 0.774; guards 1/5; swipe 12.3% vs 24.6%). Tests green.
