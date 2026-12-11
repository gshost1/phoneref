# Submission readiness audit (2026-12-10)

Branch: chore/submission-audit-and-hf-inventory (from origin/main b2a0838)

## Plan
1. HF inventory: Sberm (local auth), gshost1 (Modal CPU script w/ hf-token secret), Modal volume phoneref-runs.
2. Clean-room verification of scripts/eval_all.sh (pytest, bash invocation, fake mode, fresh venv).
3. Secrets/PII audit: working tree + all history (origin/main, feat/qwen35-v3-eval, feat/sft-v4-1-inkling).

## Status
- [ ] Section 1 HF inventory
- [ ] Section 2 eval_all.sh
- [ ] Section 3 secrets audit

---
## Section 1: HF + Modal inventory (done 2026-12-10, read-only)

Method: `Sberm` via local `huggingface_hub` (auth = Sberm, no orgs). `gshost1` (+ org `phoneref`) via a read-only Modal CPU function (cpu=1, 1 GiB, secret `hf-token` = whoami `gshost1`, orgs `[phoneref]`; token never printed). Modal volume via a second read-only CPU function. Afterwards `modal app list` shows only the pre-existing deployed app `lie-you-die` (0 tasks); no job running (`hf jobs ps` empty). All repos found are **private**. No training-state files (`optimizer*/scheduler*/rng*/scaler*`) in ANY HF repo (clean). Datasets: **Sberm has none**.

### Sberm (13 models, all private)
| repo | files | GB | README |
|---|---|---|---|
| phoneref-inkling-2-mini-v2-nvfp4 | 13 | 20.19 | yes |
| phoneref-inkling-2-mini-v2-gguf | 2 | 14.38 | **no** |
| phoneref-inkling-2-mini-v3-nvfp4 | 13 | 20.19 | yes |
| phoneref-inkling-2-mini-v3-scale03-nvfp4 | 13 | 20.19 | yes |
| phoneref-inkling-2-mini-v4-ckpt{40,60,72}-lora | 3 each | 0.015 | **no** |
| phoneref-inkling-2-mini-v4-1-ckpt{40,60,110}-lora | 3 each | 0.015 | **no** |
| phoneref-qwen35-4b-sft-bf16 | 10 | 8.43 | yes |
| phoneref-qwen35-4b-sft-gguf | 2 | 2.55 | **no** |
| phoneref-qwen35-4b-sft-v3-bf16 | 10 | 8.43 | yes |

### gshost1 (10 models + 4 datasets, all private) and org phoneref (1 model)
| repo | files | GB | README |
|---|---|---|---|
| phoneref-inkling-2-mini-v2-lora | 9 | 0.042 | yes |
| phoneref-inkling-2-mini-v2-nvfp4 | 13 | 20.19 | yes |
| phoneref-inkling-2-mini-v2-gguf | 3 (iq4_xs + imatrix) | 14.47 | **no** |
| phoneref-inkling-2-mini-v3-lora | 9 | 0.042 | yes |
| phoneref-inkling-2-mini-v3-nvfp4 | 13 | 20.19 | yes |
| phoneref-qwen35-4b-sft-bf16 | 10 | 8.43 | yes |
| phoneref-qwen35-4b-sft-gguf | 2 | 2.55 | **no** |
| phoneref-qwen35-4b-sft-v3-bf16 | 10 | 8.43 | yes |
| phoneref-qwen35-4b-sft-v3-lora | 7 | 0.063 | yes |
| tabref-agent-students (unrelated, tabref) | 67 | 9.34 | yes |
| ds phoneref-ios-sft (sha fb3407a9, v2) | 9 | 0.12 | yes |
| ds phoneref-ios-sft-v2-halo-mix | 16 | 0.16 | **no** |
| ds phoneref-ios-sft-v3-halo-mix | 16 | 0.17 | **no** |
| ds tabref-agent-sft (unrelated) | 5 | 0.14 | yes |
| phoneref/inkling-2-mini-phoneref-lora (org; = v2 LoRA, same adapter size 15471984 B) | 9 | 0.042 | yes |

### Modal volume `phoneref-runs` (138.0 GB total: models 134.9, data 1.6, ckpt 1.2)
- `/ckpt/phoneref-sft-full-mix-20261204-073844-v2/checkpoint-173`: Inkling v2 LoRA (adapter 15.47 MB) **+ optimizer.pt, rng_state.pth, scheduler.pt (do NOT upload those)**. Also ckpt 100/150. Other runs: smoke, v3-mix (150/200/235), v4-inkling-light (20/40/60/72), v4-1-inkling (20..110). All have optimizer/rng/scheduler.
- `/models`: inkling-v2-{nvfp4 (20.19 GB, 13 files), gguf (14.47 GB iq4_xs + imatrix)}, inkling-v3-nvfp4, inkling-v3-scale03-nvfp4, inkling-v4-ckpt{40,72}-nvfp4, qwen35-4b-sft-{bf16 8.43 GB, gguf 2.55 GB}, qwen35-v3-{bf16 8.43 GB, lora 62.5 MB}.
- **No `qwen35-4b-sft-lora` (v2) anywhere on the volume. No MLX build anywhere on the volume.** The v2 Qwen LoRA (`checkpoint-172`) and the MLX 4-bit (2.2 GB) exist only on the MacBook Air / locked `cioran123` (not reachable from here).
- No `/models/inkling-v2-lora`; it is just `ckpt/...v2/checkpoint-173` (adapter + tokenizer/templates only; strip training state).

### Shipping Asset Matrix (Y = present, N = MISSING)
| artifact | gshost1 | Sberm | on Modal | note |
|---|---|---|---|---|
| Inkling v2 lora | Y (+org phoneref copy) | **N** | Y (ckpt-173) | |
| Inkling v2 nvfp4 | Y | Y | Y | |
| Inkling v2 gguf | Y (README **N**) | Y (no imatrix, README **N**) | Y | |
| Qwen v2 lora (ckpt-172) | **N** | **N** | **N** | unrecoverable from Modal; Mac/cioran123 only. Merged bf16 present |
| Qwen v2 bf16 | Y | Y | Y | |
| Qwen v2 gguf | Y (README **N**) | Y (README **N**) | Y | |
| Qwen v2 mlx | **N** | **N** | **N** | Mac only. Re-creatable on Modal CPU from bf16 (needs mlx_lm Linux CPU, config model_type patch `qwen3_5`; ~10 min, ~$0.05) |
| Qwen v3 lora | Y | **N** | Y | |
| Qwen v3 bf16 | Y | Y | Y | |
| Inkling v3 lora | Y | **N** | ckpt v3-mix 235 | |
| Inkling v3 nvfp4 / scale03 | nvfp4 Y, **scale03 N** | both Y | Y | |
| Inkling v4 / v4-1 loras | **N** | Y (6 ckpts, no README) | Y | only if feat/sft-v4-1-inkling merged |
| Dataset phoneref-ios-sft (v2, fb3407a9) | Y | **N** | n/a | |
| Dataset v3-halo-mix | Y (README **N**) | **N** | /data has halo only | v2-halo-mix also README **N** |

### Gaps and upload estimates (Modal CPU -> HF, ~100-200 MB/s observed class; not performed)
- Missing in gshost1 and cheap: nothing structural except Qwen v2 lora and mlx (above). Optional: v3-scale03-nvfp4 20.19 GB (~4-6 min, ~$0.01), v4 loras 6 x 15 MB (seconds).
- Missing in Sberm (if Sberm must be the judged/accessible account): v2-lora, v3-lora, qwen-v3-lora (<0.1 GB each, seconds); datasets (0.12 + 0.16 + 0.17 GB, ~1 min). Total Modal CPU cost for all of this under ~$0.10; large weights already on both except where noted.
- README cards missing (create locally, upload tiny): gshost1 inkling-v2-gguf, qwen35-4b-sft-gguf, ios-sft-v2-halo-mix, ios-sft-v3-halo-mix; Sberm same two gguf + 6 v4 loras. Cards exist in `competition/cards/` for some; the new-account repo ids inside them still say `cioran123/` (SUBMISSION.md lines 14, 64 and cards reference dead `cioran123/` repos; owned by the parallel worker).
- Training-state hygiene: upload LoRA by explicit file allow-list (`adapter_*`, tokenizer, config, README, trainer_state.json). No state files are currently on HF.
- SUBMISSION.md lists `phoneref-qwen35-4b-sft-lora` and `-mlx` for judges: those two cannot be satisfied from Modal; drop them from the list or restore from Mac.
