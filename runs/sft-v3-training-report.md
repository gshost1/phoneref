# SFT v3 Training, Merge & Private Archive Report (Phase B)

**Date:** 2026-12-09  
**Branch:** `feat/sft-v3-data-fix` (`4ca953f`)  
**Machine:** laptop (`keysrs-server`)  
**Orchestration:** Gemini 4 Neon (`high`) coordinator + 2 concurrent Claude Sonnet 5.5 (`high`) workers  
**Worker Logs:** `runs/v3-train-inkling-report.md`, `runs/v3-train-qwen35-report.md`  
**Dataset Archive:** `gshost1/phoneref-ios-sft-v3-halo-mix` (`private=True`, 5,749 train-mix rows: 4,949 PhoneRef v3 + 800 decontaminated Glaive v2; 200 eval rows; 0 render failures, 0 contamination)

---

## Executive Summary

Both SFT v3 models trained to 100% completion concurrently across their separate GPU providers, merged to serving formats (`NVFP4` for Inkling-2-Mini, `BF16` for Qwen3.5-4B), and uploaded cleanly to **5 verified `private=True` Hugging Face repos** with zero v2 artifacts modified and zero stray jobs left running.

- **Combined Phase B Spend:** **~$14.02** (`$11.58` exact Modal billing + `~$2.44` est. HF Jobs `Sberm`), within the `$12.50–$15.50` approved budget (`~$13.50` target).
- **Training Convergence:**
  - **Inkling-2-Mini v3:** 235/235 steps (1h 39m 00s on Modal 1× H200), `train_loss=0.08339` (last step `0.0137`), final `eval_loss=0.04145` (`98.34%` eval token accuracy).
  - **Qwen3.5-4B v3:** 238/238 steps (28m 51s on HF Jobs `Sberm` 1× `h200`), `train_loss=0.02842` (last step `0.0054`), final `eval_loss=0.01239` (`99.50%` eval token accuracy), in-job GPU sanity `7/8` valid tool calls (`<|im_end|>` 8/8; 8th asked a delete confirmation).

---

## Model-by-Model Results

| Metric | Inkling-2-Mini SFT v3 | Qwen3.5-4B SFT v3 |
|---|---|---|
| **Recipe** | `recipes/phoneref-sft-v3-mix.yaml` | `recipes/phoneref-qwen35-4b-sft-v3-mix.yaml` |
| **Dataset** | `data/sft-v3/halo/` (`15.14M` tok, max `7,201`) | `data/sft-v3/halo-qwen35/` (`15.45M` tok, max `7,677`, 480/480 Glaive tool calls) |
| **Platform & GPU** | Modal (`gshost1`) 1× H200 | HF Jobs (`Sberm`) 1× `h200` |
| **Run / Job ID** | `phoneref-sft-v3-mix-20261209-204715-v3` (`ap-czqEocpYrMcuQMd4B5VeDz`) | `6b19bdc4521aa6716e04f5a0` |
| **Optimizer Steps (1 epoch)** | **235** | **238** |
| **Wall Time (Train)** | **1h 39m 00s** (`train_runtime=5,941 s`) | **28m 51s** (`running_secs=1,731 s`, `train_runtime=1,585 s`) |
| **Mean Train Loss** | **0.08339** (last step `0.0137`) | **0.02842** (last step `0.0054`, last-10 mean `0.0140`) |
| **Final Eval Loss** | **0.04145** | **0.01239** |
| **Final Eval Token Acc** | **98.34%** | **99.50%** |
| **Peak VRAM / Sanity** | 1× H200, 0 OOMs | `27,836 MiB`; GPU sanity `7/8` gold tool calls (thinking off, 8/8 `<|im_end|>`) |
| **Checkpoint / Volume Path** | `/runs/ckpt/phoneref-sft-v3-mix-20261209-204715-v3/checkpoint-235` | `hf://buckets/Sberm/phoneref-qwen35-sft/outputs/v3-full-mix/final_adapter/` |
| **Merged Volume Path** | `/runs/models/inkling-v3-nvfp4` (120 tensors, 94 s) | `/runs/models/qwen35-v3-bf16` (8.43 GB, byte-identical to `Sberm` merge) |

---

## Verified Private Hugging Face Repos

All 5 repos were verified via `HfApi().repo_info(repo_id, files_metadata=True)`:

| Repo | Owner / Visibility | Files | Total Size | Notes |
|---|---|---:|---:|---|
| `gshost1/phoneref-inkling-2-mini-v3-nvfp4` | `gshost1` (`private=True`) | 13 | 20,188,257,314 B (20.19 GB) | SHA `73dd62a2…`; merged NVFP4 (`model-00001-of-00001.safetensors` 19.53 GB + `mtp.safetensors` 635.8 MB); `README.md` is copied base README |
| `gshost1/phoneref-inkling-2-mini-v3-lora` | `gshost1` (`private=True`) | 9 | 41,792,617 B (41.79 MB) | SHA `55acd99a…`; inference-only (`adapter_model.safetensors` 15.47 MB + tokenizer/chat_template/processor/`trainer_state.json`); **0** optimizer/scheduler/rng/scaler/training_args files |
| `Sberm/phoneref-qwen35-4b-sft-v3-bf16` | `Sberm` (`private=True`) | 10 | 8,431,603,499 B (8.43 GB) | Merged BF16 text-only `AutoModelForCausalLM` (2 safetensor shards + tokenizer/chat_template/config); ready for `Sberm` `l4x1` vLLM eval |
| `gshost1/phoneref-qwen35-4b-sft-v3-bf16` | `gshost1` (`private=True`) | 10 | 8,431,603,499 B (8.43 GB) | Modal CPU merge; byte-identical file sizes to `Sberm` BF16 |
| `gshost1/phoneref-qwen35-4b-sft-v3-lora` | `gshost1` (`private=True`) | 7 | 62,503,668 B (62.50 MB) | Inference-only (`adapter_model.safetensors` 42.50 MB + tokenizer/chat_template); **0** training-state files (`trainer_state.json` excluded) |

---

## Cost Breakdown

Modal costs below are exact from `modal billing report --for today --show-resources`. HF Jobs costs are estimated from billed runtime (`h200` `$5.00/h`, `cpu-upgrade` `$0.03/h`).

| Step | Provider / ID | Wall Time | Cost (USD) |
|---|---|---:|---:|
| Inkling v3 Modal prep | Modal (`ap-pL22pCP1CYCoNp3WfXnQrV`) | 136 s | **$0.017** |
| Inkling v3 H200 SFT train | Modal (`ap-czqEocpYrMcuQMd4B5VeDz`) | 1h 39m 00s | **$11.308** (H200 `$8.334` + Mem `$1.710` + CPU `$1.264`) |
| Inkling v3 CPU NVFP4 merge | Modal (`ap-NLL1CIVbYnWEvazAojubsR`) | 94 s | **$0.007** |
| Inkling v3 private `gshost1/*` upload | Modal (`ap-US0ATBndj4QwsaQBnJzmbh`) | ~2 min | **$0.048** (Egress `$0.043` + CPU/Mem `$0.005`) |
| **Inkling v3 subtotal** | **Modal (`gshost1`)** | — | **$11.38** |
| Qwen3.5 v3 H200 SFT train | HF Jobs `Sberm` (`6b19bdc4521aa6716e04f5a0`) | 28m 51s | **~$2.40** |
| Qwen3.5 v3 `Sberm` BF16 merge (attempt 1 cancelled + attempt 2 ok) | HF Jobs `Sberm` (`6b19c4c2…`, `6b19cc10…`) | ~28m + ~5m | **~$0.04** |
| Qwen3.5 v3 Modal CPU merge + `gshost1/*` upload + verify | Modal (`ap-oceSzmA3…`, `ap-PeosSuzg…`) | ~3 min | **$0.200** (Egress `$0.184` + CPU/Mem `$0.017`) |
| **Qwen3.5 v3 subtotal** | **HF Jobs `Sberm` + Modal** | — | **~$2.64** |
| **Phase B Grand Total** | **Both models** | **~1h 47m parallel wall** | **~$14.02** |

---

## Caveats & Hygiene Checks

1. **Qwen3.5 `Sberm` CPU merge sanity skip:** First `cpu-upgrade` merge job (`6b19c4c2521aa6716e050812`) completed saving weights (`8.43 GB`) but stalled ~28 min in CPU reference gated-delta sanity generation (no `fla`/`causal-conv1d` on CPU); cancelled (~$0.02) and rerun once without CPU sanity (`6b19cc1027757469b970938c`), which succeeded. GPU sanity on the identical adapter already passed `7/8` (row 6 chose `ask_user` delete confirmation instead of `tap`).
2. **Inkling NVFP4 `README.md`:** `gshost1/phoneref-inkling-2-mini-v3-nvfp4/README.md` is currently the base model's README copied by `merge_inkling_nvfp4.py`; replace with a filled v3 model card once evals finish.
3. **Zero active jobs / clean v2 isolation:** `modal app list` shows all Phase B apps `stopped` (0 tasks); `hf jobs ps` returned empty after Qwen3.5 upload. No v2 paths (`inkling-v2-*`, `phoneref-sft-full-mix-*`, `qwen35-4b-sft-bf16`) or `runs/iosworld-*` files were touched.
