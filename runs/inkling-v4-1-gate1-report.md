# Inkling-2-Mini SFT v4.1 — Gate 1 report (live log)

**Branch:** `feat/sft-v4-1-inkling` · **Date:** 2026-12-10 · Gate 2 / 133-task sweep NOT launched (out of scope).

## Step 1 — harness port (done)
- Copied from `origin/feat/inkling-v4-eval-canary` (`d6ad69f`): `scripts/run_inkling_gate1.py`, `scripts/merge_inkling_nvfp4.py` (adds `--in-place`), `tests/test_merge_inkling_nvfp4.py`, `tests/test_run_inkling_gate1.py`.
- Added variants `v4-1-ckpt{110,80,60,40}` -> `Sberm/phoneref-inkling-2-mini-v4-1-ckpt*-lora` (in-place merge vs `thinkingmachines/Inkling-2-Mini`, scale mult 1.0 default; no CLI change needed).
- `pytest tests/test_merge_inkling_nvfp4.py tests/test_run_inkling_gate1.py`: **21 passed**.
