# Inkling-v3 Gate 1 scale diagnostic (1.0x vs 0.3x LoRA)

Branch: `feat/inkling-gate1-scale-diag` (from `origin/feat/sft-v3-data-fix`). Started 2026-12-10.
Hard budget cap $3.00 (HF Jobs + Modal). Every HF repo private.

## Log
- [ ] 1. header written (this file)
- [x] 1. header written
- [x] 2. `--scale-mult` added to `scripts/merge_inkling_nvfp4.py` (effective scale = cfg scale x mult; `base_scale`, `scale_mult`, `scale` recorded in report + index metadata `phoneref_lora_merge`); 8 new tests; `pytest tests/test_merge_inkling_nvfp4.py` -> 17 passed.
