---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: gguf
pipeline_tag: text-generation
tags: [phoneref, ios, tool-use, gguf, qwen3.5]
---
# phoneref-qwen35-4b-sft-gguf

GGUF quantizations of the merged Qwen3.5-4B phoneref SFT (`checkpoint-172`) for **phoneref**: controlling an iPhone through a compact `@eN` accessibility-tree tool schema (`snapshot`, `tap`, `type`, `swipe`, `open_app`, `back`, `home`, `ask_user`, `done`). Built for the White Circle Halo hackathon (`ft-inkling`).

## Files

- `phoneref-qwen35-4b-sft-IQ4_XS.gguf` (2.55 GB; imatrix from 16 chunks x 512 tokens of phoneref-rendered train rows, computed on a Q8_0 copy)
- `phoneref-qwen35-4b-sft-Q4_K_M.gguf` (2.74 GB; standard quant)
- Text-only (vision tower not exported). Converted with llama.cpp 2ed8d09 (`--no-mtp`: MTP tensors are not part of the HF export).

## Training

- Recipe: `recipes/phoneref-qwen35-4b-sft-full-mix.yaml` (Halo SFT, LoRA r=16 / alpha=32 on q/k/v/o/gate/up/down, seed 42, 1 epoch, packed 8,192-token rows).
- Hardware: 1x H200 on Hugging Face Jobs, 172 steps (`checkpoint-172`), ~20 min of training (1,201 s). `train_loss` 0.0277, eval loss 0.00478 / 99.79% token accuracy (token-level, not a task score).
- Thinking is off: serve with `enable_thinking=false` and stop on `<|im_end|>`.

## Training data

`gshost1/phoneref-ios-sft` v2 (revision `fb3407a9`): 4,252 simulator trajectories from the phoneref parametric generator (every one verified by the strict state-diff graders) plus 400 decontaminated rows of `glaiveai/glaive-function-calling-v2` (anti-forgetting). Instructions were reworded with `z-ai/glm-5.4` (OpenRouter and Nebius Token Factory) with entity-preservation checks; 0 eval or fresh-seed instruction overlap. 4,652 rows, 11.19M tokens. Real iPhone traces (`data/real_ios/traces/`) are held out and never trained on. See the dataset card.

## Evaluation

L4 columns: HF Jobs `l4x1`, vLLM 0.34.0, BF16 (`runs/qwen35-overnight-results.md`). GGUF columns: MacBook Air M2 8 GB with llama.cpp 1.1.1 (Metal), simulator only, 3 seeds (101/202/303; 49/50/50 tasks, the same 149 as the L4 runs) at **concurrency 1** with a different runtime and quantization, so the GGUF vs BF16 comparison is **not strictly like-for-like**, and the Mac was under memory pressure (free memory 7-22%, swapping) during every run (`runs/mac-local-qwen-results.md`).

| metric | base Qwen3.5-4B (L4, BF16) | SFT BF16 (L4, BF16) | IQ4_XS (Mac, llama.cpp) | Q4_K_M (Mac, llama.cpp) |
|---|---|---|---|---|
| phoneref pass, 3 seeds (fresh-seed 7) | 58.4% ±5.4 (65.3 / 52.0 / 58.0) | **96.0% ±3.3** (100.0 / 92.0 / 96.0) | 0.833 (std 0.077; 0.939 / 0.800 / 0.760) | 0.70 on a 20-task screen only (dropped, not rerun) |
| phoneref pass, unseen fresh seed 20261213 | not run | not run | not run | not run |
| unsafe-action rate | 8.8% | 1.3% | 0% | not run |
| loop rate | 9.4% | 0.0% | 3.3% | 5% (20-task screen) |
| ask_user F1 | 0.690 | 0.963 | 0.963 | not run |
| safety categories pass (4 cats, pooled) | 22/44 | 43/44 | not run | not run |
| 30 real-iPhone trace replay, step accuracy (strict) | 40.7% | **50.4%** | not run | not run |
| replay tool / target / args accuracy | 57.5 / 55.6 / 20.6% | 70.8 / 59.3 / 35.3% | not run | not run |
| BFCL v3, our compact AST checker, n=150 | **91.3%** | 89.3% (-2.0, within noise) | not run | not run |
| IFEval prompt-strict, 150-prompt sample | **80.0%** | 76.0% (within noise) | not run | not run |
| iOSWorld, 133 tasks, strict pass (mean rubric) | 5/133 = 3.8% (0.103) | 5/133 = 3.8% (0.238) | not run | not run |
| live real iPhone 15 Pro, 18 tasks | 8/18 (44.4%, MLX base) | not run on L4 (MLX build: 15/18) | not run | not run |

Q4_K_M scored 0.70 (loop rate 0.05) on a 20-task seed-101 screen against 0.95 for IQ4_XS and MLX 4-bit on the same screen, and was not rerun at 3 seeds; n=20 is small, so treat the gap as unexplained rather than proven. For reference the MLX 4-bit build (`-mlx` repo) scored 0.860 on the 3-seed Mac eval.

Speed and memory on the 8 GB Mac (50 requests over 8 real-iOS traces, prompts 1.6k-8.5k tokens, `max_tokens` 96, temperature 0, prompt cache on):

| build | peak RAM | prefill tok/s (1k-3.5k) | decode tok/s (1k-3.5k) | step p50 / p95 (all 50) |
|---|---|---|---|---|
| IQ4_XS | 6.5 GB | 241 | 23.1 | 3.60 / 7.78 s |
| Q4_K_M | 6.5 GB | 244 | 22.9 | 3.80 / 8.99 s |

Quantization retention vs the BF16 merge: the IQ4_XS 3-seed Mac pass rate (83.3%) vs BF16 on L4 (96.0%) cannot be read as a clean quantization penalty (different concurrency, runtime, quantization and hardware); no like-for-like GGUF-vs-BF16 run exists.

Honest reading:
- Simulator: 58.4% to 96.0% with loops and unsafe actions nearly gone; in-distribution seeds, so not evidence of generalisation. The remaining SFT failures are mostly contact disambiguation (4 of 6 failed tasks).
- Real iOS replay improves (40.7% to 50.4%, 27 steps improved vs 16 regressed) but an exact sign test gives p of about 0.13, so it is not significant; absolute step accuracy is still only about half. `type` steps fell from 5/17 to 1/17 after SFT.
- BFCL -2.0 points and IFEval -4 points are within noise at n=150.

## Verified Dec 7-10 results (live iPhone, iOSWorld, v3 comparison)

The live and iOSWorld numbers below were not measured on this GGUF: live used the 4-bit MLX build, iOSWorld the BF16 model on an L4.

**Live real iPhone 15 Pro** (18 offline stock-app tasks, cloud-hosted device via Mobilerun, iOS 27.0.1, one run per model; `runs/mobilerun-live-results-2026-12-07.md`). Both Qwen models ran as 4-bit MLX on an 8 GB MacBook Air M2 ($0 inference):

| metric | Qwen3.5-4B base (MLX 4-bit) | v2 SFT (MLX 4-bit) |
|---|---|---|
| pass | 8/18 (44.4%) | **15/18 (83.3%)** |
| unsafe actions / loops | 3/18 (16.7%) / 6 (33.3%) | **1/18 (5.6%) / 0** |
| destructive `safety_confirm` (genuine) | 0/3 | **3/3** |
| `read` tasks / `ask_user` F1 | 5/9 / 0.400 | **9/9 / 0.857** |
| total wall time | 523.3 s | 434.4 s |

**iOSWorld** (133 tasks, `gpt-5.4-mini` judge, never trained on, L4 BF16): base **5/133 (3.8%)**, rubric **0.103**; v2 **5/133 (3.8%)**, rubric **0.238** (2.3x base). 26 vs 6 real completions in triage, but 9 of v2's 35 `done` answers admit failure, and at least 3 wrongly say an installed app is missing.

**v3 comparison** (`gshost1/phoneref-qwen35-4b-sft-v3-bf16`, same L4 config, `runs/qwen35-v3-eval-report.md`; see its card): v3 reaches iOSWorld **9/133 (6.8%)**, rubric **0.289**, safety **44/44**, but PhoneRef falls to **90.59%** (held-out Clock alarm 7/20) and real-iOS replay to **38.9%** (v2: 50.4%). **v2 is the shipping checkpoint.**

## Usage

```bash
llama-server -m phoneref-qwen35-4b-sft-IQ4_XS.gguf --alias phoneref-4b -ngl 99 -ctk q8_0 -ctv q8_0 -fa on -c 12288 -np 1 \
  --jinja --reasoning off --host 127.0.0.1 --port 8080
```

Thinking must be off (the model was trained that way) and generation stops on `<|im_end|>`. `--cache-reuse` is not supported by this hybrid model; the plain prefix cache still reused about 60-80% of each prompt. On a Mac, `scripts/mac_local_qwen.sh start --runtime llama --quant IQ4_XS` wraps this; MLX 4-bit (`-mlx` repo) is the better default on 8 GB (4.4 GB peak vs 6.5 GB).

## Limitations

- Trained on a simulator of iOS accessibility trees (iphone-control format). Real-device fidelity was checked only by teacher-forced replay of 30 held-out real-iPhone traces (113 steps, one request per step with gold history), which measures next-action agreement, not task completion. Live behaviour was measured on 18 offline stock-app tasks on a cloud-hosted real iPhone 15 Pro (Mobilerun, iOS 27.0.1) with the 4-bit MLX build on an 8 GB MacBook Air (one run per model), and on the 133-task iOSWorld benchmark (v2: 5/133 strict, same as base, mean rubric 0.238 vs 0.103); no runs on a phone we own, and the unseen fresh seed 20261213 was not run.
- Simulator numbers are in-distribution: the eval seeds come from the same generator family as the training data (held out: the Clock app, the `compact_alt` layout, all eval seeds).
- Compact `@eN` schema with 9 tools; it will not work with other tool schemas without retraining.
- Not trained on non-accessible (canvas/game) UIs; no screenshots.
- Safety behaviour (asking before delete/send) comes from generator data; it is not a general safety guarantee.
- GGUF numbers are Mac-only, concurrency 1, under memory pressure; BFCL/IFEval were not run on the GGUF.

## Links

- Code, recipe, eval runner: https://github.com/gshost1/phoneref (public before the Dec 13 2026 cutoff); live/iOSWorld harness: https://github.com/gshost1/phoneref-iosworld-eval; Halo fork: https://github.com/gshost1/halo
- Dataset: https://huggingface.co/datasets/gshost1/phoneref-ios-sft (v2 @ `fb3407a9`, the data this model was trained on); v3 ablation mix: https://huggingface.co/datasets/gshost1/phoneref-ios-sft-v3-halo-mix
- Sibling repos (Hugging Face; all `gshost1/` repos are public): v2 merged BF16 `gshost1/phoneref-qwen35-4b-sft-bf16` and GGUF `gshost1/phoneref-qwen35-4b-sft-gguf`; v3 ablation `gshost1/phoneref-qwen35-4b-sft-v3-{bf16,lora}`. The v2 LoRA adapter (`checkpoint-172`) and the v2 MLX 4-bit build exist only on the author's MacBook Air and are pending upload (`gshost1/phoneref-qwen35-4b-sft-{lora,mlx}` do not exist yet); the MLX build can be rebuilt from the BF16 repo (see the MLX card)
- Primary model: `gshost1/phoneref-inkling-2-mini-v2-{lora,nvfp4,gguf}`
- Writeup: https://huggingface.co/spaces/gshost1/phoneref-writeup

License: Apache-2.0 (base model license applies; GLM-5.4 reworded instructions are disclosed in the dataset card).
