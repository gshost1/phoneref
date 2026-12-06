---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: transformers
pipeline_tag: text-generation
tags: [phoneref, ios, tool-use, qwen3.5]
---
# phoneref-qwen35-4b-sft-bf16

`Qwen/Qwen3.5-4B` with the phoneref SFT LoRA (`checkpoint-172`) merged in (PEFT `merge_and_unload`), BF16 safetensors for **phoneref**: controlling an iPhone through a compact `@eN` accessibility-tree tool schema (`snapshot`, `tap`, `type`, `swipe`, `open_app`, `back`, `home`, `ask_user`, `done`). Built for the White Circle Halo hackathon (`ft-inkling`). This is the artifact the L4 numbers below were measured on, and the source for the `-mlx` and `-gguf` conversions.

## Files

- `model-00001-of-00002.safetensors` (4.97 GB), `model-00002-of-00002.safetensors` (3.44 GB), `model.safetensors.index.json`, `config.json`, `generation_config.json`, tokenizer files, `chat_template.jinja`.
- Note: `config.json` has `model_type: qwen3_5_text`; mlx-lm 0.32.2 does not map it, so MLX conversion needs a config that says `qwen3_5`.

## Training

- Recipe: `recipes/phoneref-qwen35-4b-sft-full-mix.yaml` (Halo SFT, LoRA r=16 / alpha=32 on q/k/v/o/gate/up/down, seed 42, 1 epoch, packed 8,192-token rows).
- Hardware: 1x H200 on Hugging Face Jobs, 172 steps (`checkpoint-172`), ~20 min of training (1,201 s). `train_loss` 0.0277, eval loss 0.00478 / 99.79% token accuracy (token-level, not a task score).
- Thinking is off: serve with `enable_thinking=false` and stop on `<|im_end|>`.

## Training data

`gshost1/phoneref-ios-sft` v2 (revision `fb3407a9`): 4,252 simulator trajectories from the phoneref parametric generator (every one verified by the strict state-diff graders) plus 400 decontaminated rows of `glaiveai/glaive-function-calling-v2` (anti-forgetting). Instructions were reworded with `z-ai/glm-5.4` (OpenRouter and Nebius Token Factory) with entity-preservation checks; 0 eval or fresh-seed instruction overlap. 4,652 rows, 11.19M tokens. Real iPhone traces (`data/real_ios/traces/`) are held out and never trained on. See the dataset card.

## Evaluation

Base = `Qwen/Qwen3.5-4B`, SFT = this model merged to BF16. L4 numbers: HF Jobs `l4x1`, vLLM 0.34.0, BF16, thinking off, temperature 0, concurrency 16 (`runs/qwen35-overnight-results.md`). Single run per cell except phoneref (3 seeds).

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
| iOSWorld | not run | not run |

Honest reading:
- Simulator: 58.4% to 96.0% with loops and unsafe actions nearly gone; in-distribution seeds, so not evidence of generalisation. The remaining SFT failures are mostly contact disambiguation (4 of 6 failed tasks).
- Real iOS replay improves (40.7% to 50.4%, 27 steps improved vs 16 regressed) but an exact sign test gives p of about 0.13, so it is not significant; absolute step accuracy is still only about half. `type` steps fell from 5/17 to 1/17 after SFT.
- BFCL -2.0 points and IFEval -4 points are within noise at n=150.

Speed on the L4 (vLLM, 16 real-iOS prompts of 1-3k tokens, cache-warm): c=1 step latency p50 1.06 s / p95 1.40 s (base 1.10 / 2.17 s), decode about 38-40 tok/s per stream, replay (c=16) request latency p50 2.86 s / p95 6.54 s.

## Usage

```bash
vllm serve cioran123/phoneref-qwen35-4b-sft-bf16 --served-model-name phoneref-4b --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser qwen3_coder
```

Send `chat_template_kwargs: {"enable_thinking": false}` and stop on `<|im_end|>`. Then run `scripts/eval_all.sh`.

## Limitations

- Trained on a simulator of iOS accessibility trees (iphone-control format). Real-device fidelity was checked only by teacher-forced replay of 30 held-out real-iPhone traces (113 steps, one request per step with gold history), which measures next-action agreement, not task completion. Live iPhone 14 Pro runs (30-50 tasks) and the iOSWorld benchmark have not been run yet.
- Simulator numbers are in-distribution: the eval seeds come from the same generator family as the training data (held out: the Clock app, the `compact_alt` layout, all eval seeds).
- Compact `@eN` schema with 9 tools; it will not work with other tool schemas without retraining.
- Not trained on non-accessible (canvas/game) UIs; no screenshots.
- Safety behaviour (asking before delete/send) comes from generator data; it is not a general safety guarantee.
- Small-n regression checks (BFCL n=150, IFEval 150-prompt sample), single run.

## Links

- Code, recipe, eval runner: https://github.com/gshost1/phoneref (private until publication; George: make public before Dec 13)
- Dataset: https://huggingface.co/datasets/gshost1/phoneref-ios-sft (private until publication; George: make public before Dec 13)
- Writeup: not published yet (George: add the Lovable / HF Space link)

License: Apache-2.0 (base model license applies; GLM-5.4 reworded instructions are disclosed in the dataset card).
