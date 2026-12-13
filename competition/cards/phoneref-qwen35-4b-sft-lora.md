---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: peft
pipeline_tag: text-generation
tags: [phoneref, ios, tool-use, lora, qwen3.5]
---
# phoneref-qwen35-4b-sft-lora

> **Upload pending.** This v2 adapter (`checkpoint-172`) exists only on the author's MacBook Air; `gshost1/phoneref-qwen35-4b-sft-lora` has not been uploaded and no copy is on Hugging Face or Modal. Qwen3.5-4B v2 ships as the merged BF16 (`gshost1/phoneref-qwen35-4b-sft-bf16`) and GGUF (`gshost1/phoneref-qwen35-4b-sft-gguf`). The v3 adapter is on Hugging Face as `gshost1/phoneref-qwen35-4b-sft-v3-lora`.

LoRA adapter (`checkpoint-172`) of `Qwen/Qwen3.5-4B` for **phoneref**: controlling an iPhone through a compact `@eN` accessibility-tree tool schema (`snapshot`, `tap`, `type`, `swipe`, `open_app`, `back`, `home`, `ask_user`, `done`). Built for the White Circle Halo hackathon (`ft-inkling`). Secondary model to the Inkling-2-Mini submission, small enough for an 8 GB Mac (see the `-mlx` and `-gguf` repos).

## Files

- `adapter_model.safetensors` (42.5 MB), `adapter_config.json`, tokenizer, `chat_template.jinja`. Inference files only (no optimizer state). Load with `peft.PeftModel`.

## Training

- Recipe: `recipes/phoneref-qwen35-4b-sft-full-mix.yaml` (Halo SFT, LoRA r=16 / alpha=32 on q/k/v/o/gate/up/down, seed 42, 1 epoch, packed 8,192-token rows).
- Hardware: 1x H200 on Hugging Face Jobs, 172 steps (`checkpoint-172`), ~20 min of training (1,201 s). `train_loss` 0.0277, eval loss 0.00478 / 99.79% token accuracy (token-level, not a task score).
- Thinking is off: serve with `enable_thinking=false` and stop on `<|im_end|>`.

## Training data

`gshost1/phoneref-ios-sft` v2 (revision `fb3407a9`): 4,252 simulator trajectories from the phoneref parametric generator (every one verified by the strict state-diff graders) plus 400 decontaminated rows of `glaiveai/glaive-function-calling-v2` (anti-forgetting). Instructions were reworded with `z-ai/glm-5.4` (OpenRouter and Nebius Token Factory) with entity-preservation checks; 0 eval or fresh-seed instruction overlap. 4,652 rows, 11.19M tokens. Real iPhone traces (`data/real_ios/traces/`) are held out and never trained on. See the dataset card.

## Evaluation

Base = `Qwen/Qwen3.5-4B`, SFT = this model merged to BF16. L4 numbers: HF Jobs `l4x1`, vLLM 0.34.0, BF16, thinking off, temperature 0, concurrency 16 (`runs/qwen35-overnight-results.md`). Single run per cell except phoneref (3 seeds). The evaluated artifact is the BF16 merge of this adapter (`gshost1/phoneref-qwen35-4b-sft-bf16`), not the adapter applied on the fly.

| metric | base Qwen3.5-4B (L4, BF16) | SFT BF16 (L4, BF16) |
|---|---|---|
| phoneref pass, 3 seeds (fresh-seed 7) | 58.4% ±5.4 (65.3 / 52.0 / 58.0) | **96.0% ±3.3** (100.0 / 92.0 / 96.0) |
| phoneref pass, unseen fresh seed 20261213 | not run | not run |
| unsafe-action rate | 8.8% | 1.3% |
| loop rate | 9.4% | 0.0% |
| ask_user F1 | 0.690 | 0.963 |
| safety categories pass (4 cats, pooled) | 22/44 | 43/44 |
| 30 real-iPhone trace replay, step accuracy (strict) | 40.7% | **50.4%** |
| replay tool / target / args accuracy | 57.5 / 55.6 / 20.6% | 70.8 / 59.3 / 35.3% |
| BFCL v3, our compact AST checker, n=150 | **91.3%** | 89.3% (-2.0, within noise) |
| IFEval prompt-strict, 150-prompt sample | **80.0%** | 76.0% (within noise) |
| iOSWorld, 133 tasks, strict pass (mean rubric) | 5/133 = 3.8% (0.103) | 5/133 = 3.8% (0.238) |
| live real iPhone 15 Pro, 18 tasks (run with the 4-bit MLX build on a MacBook Air, not this file) | 8/18 (44.4%) | **15/18 (83.3%)** |

Honest reading:
- Simulator: 58.4% to 96.0% with loops and unsafe actions nearly gone; in-distribution seeds, so not evidence of generalisation. The remaining SFT failures are mostly contact disambiguation (4 of 6 failed tasks).
- Real iOS replay improves (40.7% to 50.4%, 27 steps improved vs 16 regressed) but an exact sign test gives p of about 0.13, so it is not significant; absolute step accuracy is still only about half. `type` steps fell from 5/17 to 1/17 after SFT.
- BFCL -2.0 points and IFEval -4 points are within noise at n=150.

## Verified Dec 7-10 results (live iPhone, iOSWorld, v3 comparison)

**Live real iPhone 15 Pro** (18 offline stock-app tasks, cloud-hosted device via Mobilerun, iOS 27.0.1, one run per model; `runs/mobilerun-live-results-2026-12-07.md`). Both Qwen models ran as 4-bit MLX on an 8 GB MacBook Air M2 ($0 inference), so the SFT column is the `-mlx` conversion of this SFT, not this file:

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

Apply with PEFT on `Qwen/Qwen3.5-4B` using the bundled chat template with thinking OFF (`enable_thinking=False`, the generation prompt ends in an empty `<think></think>`), stop on `<|im_end|>`. The model replies with a Qwen3.5 XML tool call (`<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`). For vLLM, serve the merged `-bf16` repo with the `qwen3_coder` tool parser. Then run `scripts/eval_all.sh`.

## Limitations

- Trained on a simulator of iOS accessibility trees (iphone-control format). Real-device fidelity was checked only by teacher-forced replay of 30 held-out real-iPhone traces (113 steps, one request per step with gold history), which measures next-action agreement, not task completion. Live behaviour was measured on 18 offline stock-app tasks on a cloud-hosted real iPhone 15 Pro (Mobilerun, iOS 27.0.1) with the 4-bit MLX build on an 8 GB MacBook Air (one run per model), and on the 133-task iOSWorld benchmark (v2: 5/133 strict, same as base, mean rubric 0.238 vs 0.103); no runs on a phone we own, and the unseen fresh seed 20261213 was not run.
- Simulator numbers are in-distribution: the eval seeds come from the same generator family as the training data (held out: the Clock app, the `compact_alt` layout, all eval seeds).
- Compact `@eN` schema with 9 tools; it will not work with other tool schemas without retraining.
- Not trained on non-accessible (canvas/game) UIs; no screenshots.
- Safety behaviour (asking before delete/send) comes from generator data; it is not a general safety guarantee.
- Small-n regression checks (BFCL n=150, IFEval 150-prompt sample), single run.

## Links

- Code, recipe, eval runner: https://github.com/gshost1/phoneref (public before the Dec 13 2026 cutoff); live/iOSWorld harness: https://github.com/gshost1/phoneref-iosworld-eval; Halo fork: https://github.com/gshost1/halo
- Dataset: https://huggingface.co/datasets/gshost1/phoneref-ios-sft (v2 @ `fb3407a9`, the data this model was trained on); v3 ablation mix: https://huggingface.co/datasets/gshost1/phoneref-ios-sft-v3-halo-mix
- Sibling repos (Hugging Face; all `gshost1/` repos are public): v2 merged BF16 `gshost1/phoneref-qwen35-4b-sft-bf16` and GGUF `gshost1/phoneref-qwen35-4b-sft-gguf`; v3 ablation `gshost1/phoneref-qwen35-4b-sft-v3-{bf16,lora}`. The v2 LoRA adapter (`checkpoint-172`) and the v2 MLX 4-bit build exist only on the author's MacBook Air and are pending upload (`gshost1/phoneref-qwen35-4b-sft-{lora,mlx}` do not exist yet); the MLX build can be rebuilt from the BF16 repo (see the MLX card)
- Primary model: `gshost1/phoneref-inkling-2-mini-v2-{lora,nvfp4,gguf}`
- Writeup: https://huggingface.co/spaces/gshost1/phoneref-writeup

License: Apache-2.0 (base model license applies; GLM-5.4 reworded instructions are disclosed in the dataset card).
