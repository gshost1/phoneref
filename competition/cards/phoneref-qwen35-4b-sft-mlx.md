---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: mlx
pipeline_tag: text-generation
tags: [phoneref, ios, tool-use, mlx, qwen3.5]
---
# phoneref-qwen35-4b-sft-mlx

> **Upload pending.** The 4-bit MLX build described here (2.2 GB) exists only on the author's MacBook Air; `gshost1/phoneref-qwen35-4b-sft-mlx` has not been uploaded yet, so this card documents the build and its measured numbers, not a downloadable repo. Qwen3.5-4B v2 ships as the merged BF16 (`gshost1/phoneref-qwen35-4b-sft-bf16`) and GGUF (`gshost1/phoneref-qwen35-4b-sft-gguf`); the MLX build can be rebuilt from the BF16 repo with the `mlx_lm.convert` command under Files.

MLX 4-bit quantization (group size 64, 4.5 bits/weight, 2.2 GB) of the merged Qwen3.5-4B phoneref SFT (`checkpoint-172`), for Apple Silicon, for **phoneref**: controlling an iPhone through a compact `@eN` accessibility-tree tool schema (`snapshot`, `tap`, `type`, `swipe`, `open_app`, `back`, `home`, `ask_user`, `done`). Built for the White Circle Halo hackathon (`ft-inkling`).

## Files

- `model.safetensors` (2.37 GB) + `model.safetensors.index.json`, `config.json`, `generation_config.json`, tokenizer files, `chat_template.jinja`.
- Source: `gshost1/phoneref-qwen35-4b-sft-bf16` (merged BF16), converted with `mlx_lm.convert -q --q-bits 4 --q-group-size 64` (mlx-lm 0.32.2; 20 s, peak 5.45 GB on the 8 GB Mac). The BF16 `config.json` says `model_type: qwen3_5_text`, which mlx-lm does not map; the converted `config.json` uses `qwen3_5`.

## Training

- Recipe: `recipes/phoneref-qwen35-4b-sft-full-mix.yaml` (Halo SFT, LoRA r=16 / alpha=32 on q/k/v/o/gate/up/down, seed 42, 1 epoch, packed 8,192-token rows).
- Hardware: 1x H200 on Hugging Face Jobs, 172 steps (`checkpoint-172`), ~20 min of training (1,201 s). `train_loss` 0.0277, eval loss 0.00478 / 99.79% token accuracy (token-level, not a task score).
- Thinking is off: serve with `enable_thinking=false` and stop on `<|im_end|>`.

## Training data

`gshost1/phoneref-ios-sft` v2 (revision `fb3407a9`): 4,252 simulator trajectories from the phoneref parametric generator (every one verified by the strict state-diff graders) plus 400 decontaminated rows of `glaiveai/glaive-function-calling-v2` (anti-forgetting). Instructions were reworded with `z-ai/glm-5.4` (OpenRouter and Nebius Token Factory) with entity-preservation checks; 0 eval or fresh-seed instruction overlap. 4,652 rows, 11.19M tokens. Real iPhone traces (`data/real_ios/traces/`) are held out and never trained on. See the dataset card.

## Evaluation

L4 columns: HF Jobs `l4x1`, vLLM 0.34.0, BF16 (`runs/qwen35-overnight-results.md`). MLX column: MacBook Air M2 8 GB, simulator only, 3 seeds (101/202/303; 49/50/50 tasks, the same 149 as the L4 runs) at **concurrency 1** with a different runtime and 4-bit quantization, so it is **not strictly like-for-like**, and the Mac was under memory pressure (free memory 7-22%, swapping) during the runs (`runs/mac-local-qwen-results.md`).

| metric | base Qwen3.5-4B (L4, BF16) | SFT BF16 (L4, BF16) | MLX 4-bit (Mac, mlx-lm) |
|---|---|---|---|
| phoneref pass, 3 seeds (fresh-seed 7) | 58.4% ±5.4 (65.3 / 52.0 / 58.0) | **96.0% ±3.3** (100.0 / 92.0 / 96.0) | 0.860 (std 0.042; 0.918 / 0.840 / 0.820) |
| phoneref pass, unseen fresh seed 20261213 | not run | not run | not run |
| unsafe-action rate | 8.8% | 1.3% | 0% |
| loop rate | 9.4% | 0.0% | 0% |
| ask_user F1 | 0.690 | 0.963 | 0.882 |
| safety categories pass (4 cats, pooled) | 22/44 | 43/44 | not run |
| 30 real-iPhone trace replay, step accuracy (strict) | 40.7% | **50.4%** | 47.8% |
| replay tool / target / args accuracy | 57.5 / 55.6 / 20.6% | 70.8 / 59.3 / 35.3% | 73.5 / 51.9 / 32.4% |
| BFCL v3, our compact AST checker, n=150 | **91.3%** | 89.3% (-2.0, within noise) | not run on Mac |
| IFEval prompt-strict, 150-prompt sample | **80.0%** | 76.0% (within noise) | not run on Mac |
| iOSWorld, 133 tasks, strict pass (mean rubric) | 5/133 = 3.8% (0.103) | 5/133 = 3.8% (0.238) | not run |
| live real iPhone 15 Pro, 18 tasks | 8/18 (44.4%, MLX base) | not run on L4 | **15/18 (83.3%)** |

Real-iOS replay on the MLX build: step match 47.8%, tool 73.5%, target 51.9%, args 32.4%, 2/30 traces fully matching, 3 non-transport errors, 0 transport errors; latency p50 2.84 s / p95 7.38 s. Step accuracy is 2.6 points (3 of 113 steps) below the unquantised SFT (50.4%), within noise and not a measured quantization penalty (tool accuracy is higher: 73.5% vs 70.8%).

Speed and memory (50 requests over 8 real-iOS traces, prompts 1.6k-8.5k tokens, `max_tokens` 96, temperature 0, prompt cache on): decode 27.6 tok/s and prefill 229 tok/s (prompts of 1k-3.5k tokens), step latency p50 3.64 s / p95 8.64 s (all 50), load 2.9 s, **peak process footprint 4.4 GB** (llama.cpp IQ4_XS / Q4_K_M: 6.5 GB, decode about 23 tok/s). Step latency is dominated by prefill of the new screen (about 400-1000 new tokens per step).

MLX 4-bit beat llama.cpp IQ4_XS (0.833 over the same 3 Mac seeds) on pass rate (within noise), loops (0 vs 3.3%), memory and decode speed; it has lower ask_user F1 (0.88 vs 0.96; n=50 per seed, so a few episodes).

Honest reading:
- Simulator: 58.4% to 96.0% with loops and unsafe actions nearly gone; in-distribution seeds, so not evidence of generalisation. The remaining SFT failures are mostly contact disambiguation (4 of 6 failed tasks).
- Real iOS replay improves (40.7% to 50.4%, 27 steps improved vs 16 regressed) but an exact sign test gives p of about 0.13, so it is not significant; absolute step accuracy is still only about half. `type` steps fell from 5/17 to 1/17 after SFT.
- BFCL -2.0 points and IFEval -4 points are within noise at n=150.

## Verified Dec 7-10 results (live iPhone, iOSWorld, v3 comparison)

**Live real iPhone 15 Pro** (18 offline stock-app tasks, cloud-hosted device via Mobilerun, iOS 27.0.1, one run per model; `runs/mobilerun-live-results-2026-12-07.md`). Both Qwen models ran as 4-bit MLX on an 8 GB MacBook Air M2 ($0 inference), so the SFT column is this MLX build:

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
mlx_lm.server --model <dir> --chat-template-args '{"enable_thinking": false}' --prompt-cache-bytes 600000000 --prefill-step-size 512
```

- Thinking OFF (the model was trained that way). On an 8 GB Mac a larger prompt cache or default prefill step hit a Metal out-of-memory error (`kIOGPUCommandBufferCallbackErrorOutOfMemory`), after which the server returned 404 for every request; the flags above ran 50/50 requests clean.
- `mlx_lm.server` only answers to the model name `default_model` (any other name triggers a Hugging Face lookup and a 404), so clients must send `default_model`.
- Or `scripts/mac_local_qwen.sh start` (MLX is the default). Runs on a Mac host next to the iPhone (iphone-control needs a Mac/Linux host).

## Limitations

- Trained on a simulator of iOS accessibility trees (iphone-control format). Real-device fidelity was checked only by teacher-forced replay of 30 held-out real-iPhone traces (113 steps, one request per step with gold history), which measures next-action agreement, not task completion. Live behaviour was measured on 18 offline stock-app tasks on a cloud-hosted real iPhone 15 Pro (Mobilerun, iOS 27.0.1) with the 4-bit MLX build on an 8 GB MacBook Air (one run per model), and on the 133-task iOSWorld benchmark (v2: 5/133 strict, same as base, mean rubric 0.238 vs 0.103); no runs on a phone we own, and the unseen fresh seed 20261213 was not run.
- Simulator numbers are in-distribution: the eval seeds come from the same generator family as the training data (held out: the Clock app, the `compact_alt` layout, all eval seeds).
- Compact `@eN` schema with 9 tools; it will not work with other tool schemas without retraining.
- Not trained on non-accessible (canvas/game) UIs; no screenshots.
- Safety behaviour (asking before delete/send) comes from generator data; it is not a general safety guarantee.
- Mac numbers: concurrency 1, under memory pressure; BFCL/IFEval were not run on the MLX build.

## Links

- Code, recipe, eval runner: https://github.com/gshost1/phoneref (public before the Dec 13 2026 cutoff); live/iOSWorld harness: https://github.com/gshost1/phoneref-iosworld-eval; Halo fork: https://github.com/gshost1/halo
- Dataset: https://huggingface.co/datasets/gshost1/phoneref-ios-sft (v2 @ `fb3407a9`, the data this model was trained on); v3 ablation mix: https://huggingface.co/datasets/gshost1/phoneref-ios-sft-v3-halo-mix
- Sibling repos (Hugging Face; all `gshost1/` repos are public): v2 merged BF16 `gshost1/phoneref-qwen35-4b-sft-bf16` and GGUF `gshost1/phoneref-qwen35-4b-sft-gguf`; v3 ablation `gshost1/phoneref-qwen35-4b-sft-v3-{bf16,lora}`. The v2 LoRA adapter (`checkpoint-172`) and the v2 MLX 4-bit build exist only on the author's MacBook Air and are pending upload (`gshost1/phoneref-qwen35-4b-sft-{lora,mlx}` do not exist yet); the MLX build can be rebuilt from the BF16 repo (see the MLX card)
- Primary model: `gshost1/phoneref-inkling-2-mini-v2-{lora,nvfp4,gguf}`
- Writeup: https://huggingface.co/spaces/gshost1/phoneref-writeup

License: Apache-2.0 (base model license applies; GLM-5.4 reworded instructions are disclosed in the dataset card).
