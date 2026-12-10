# Inkling-v3 Gate 1 scale diagnostic (1.0x vs 0.3x LoRA)

Branch: `feat/inkling-gate1-scale-diag` (from `origin/feat/sft-v3-data-fix`). Started 2026-12-10.
Hard budget cap $3.00 (HF Jobs + Modal). Every HF repo private.

## Log
- [ ] 1. header written (this file)
- [x] 1. header written
- [x] 2. `--scale-mult` added to `scripts/merge_inkling_nvfp4.py` (effective scale = cfg scale x mult; `base_scale`, `scale_mult`, `scale` recorded in report + index metadata `phoneref_lora_merge`); 8 new tests; `pytest tests/test_merge_inkling_nvfp4.py` -> 17 passed.
- [x] 3. Modal CPU merge (`scripts/modal_inkling_scale_merge.py`, app `ap-4qN75h178e0X97kju4hAZR`, 4 CPU): base `thinkingmachines/Inkling-2-Mini` + v3 `checkpoint-235`, `--scale-mult 0.3` (effective scale 0.3 x alpha/r = 0.3 x 2.0 = 0.6), 120 tensors merged; dry-run mapping OK first. Uploaded to private `Sberm/phoneref-inkling-2-mini-v3-scale03-nvfp4`: 13 files, 20,188,257,364 B (v3 1.0x repo: 13 files, 20,188,257,314 B; +50 B = `scale_mult` in index metadata), sizes match volume copy. Temp Modal secret `tmp-sberm-hf` deleted (`modal secret list` shows 0 matches).
- [x] 4a. Gate 1 harness `scripts/run_inkling_gate1.py` (+ `tests/test_run_inkling_gate1.py`, 20 tests pass incl. merge). Source staged to a temporary PRIVATE dataset `Sberm/phoneref-gate1-src` (deleted after the jobs). Same vLLM flags as `scripts/serve_inkling_vllm.sh` (inkling reasoning+tool parsers, no DSpark, max-model-len 32768, gpu-util 0.90, `reasoning_effort=none`), c=16. Order: strict replay (`replay_real_ios_traces.py`) -> lenient replay (`hf_vllm_inkling.py replay`) -> PhoneRef seed 101 (fresh-seed 7, 50 tasks) -> BFCL n=150 -> BFCL n=600 (only if < 20 min elapsed).
- **Sberm balance BEFORE: $23.2110** (`hf billing credits info`; `hf jobs ps` empty). Plan: two parallel `rtx-pro-6000` jobs (1.0x and 0.3x), `--timeout 30m` each, worst case $1.375 each.
