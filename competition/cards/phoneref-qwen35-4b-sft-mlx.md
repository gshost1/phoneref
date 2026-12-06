---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: mlx
pipeline_tag: text-generation
tags: [phoneref, ios, tool-use, mlx, qwen3.5]
---
<!-- DRAFT: not uploaded. TODO markers are filled from the final scorecard, then upload as README.md of cioran123/phoneref-qwen35-4b-sft-mlx. -->
# phoneref-qwen35-4b-sft-mlx

MLX merge of the Qwen3.5-4B LoRA (Apple silicon, Mac host) of `Qwen/Qwen3.5-4B` for **phoneref**: controlling an iPhone through a compact `@eN` accessibility-tree tool schema (`snapshot`, `tap`, `type`, `swipe`, `open_app`, `back`, `home`, `ask_user`, `done`). Built for the White Circle Halo hackathon (`ft-inkling`).

## Files

- TODO: MLX weights, config, tokenizer.

## Training

- Recipe: `recipes/phoneref-qwen35-4b-sft-full-mix.yaml` (Halo SFT, LoRA r=16 / alpha=32 on q/k/v/o/gate/up/down, seed 42, 1 epoch, packed 8,192-token rows).
- Hardware: 1x H200 on Hugging Face Jobs, 172 steps, ~20 min. `train_loss` 0.0277, eval loss 0.00478 / 99.79% token accuracy (token-level, not a task score).
- Thinking is off: serve with `enable_thinking=false` and stop on `<|im_end|>`.
- Export: TODO (`scripts/hf_qwen35_export.*`), MLX bit width TODO.

## Training data

`gshost1/phoneref-ios-sft` v2 (revision `fb3407a9`): 4,252 simulator trajectories from the phoneref parametric generator (every one verified by the strict state-diff graders) plus 400 decontaminated rows of `glaiveai/glaive-function-calling-v2` (anti-forgetting). Instructions were reworded with `z-ai/glm-5.4` (OpenRouter and Nebius Token Factory) with entity-preservation checks; 0 eval or fresh-seed instruction overlap. 4,652 rows, 11.19M tokens. Real iPhone traces (`data/real_ios/traces/`) are held out and never trained on. See the dataset card.

## Evaluation

All numbers come from `scripts/eval_all.sh` (one-command Linux runner, see the repo). TODO fill from the final scorecard.

| metric | base | this model |
|---|---|---|
| phoneref pass, 3 seeds (fresh-seed 7) | TODO | TODO |
| phoneref pass, unseen fresh seed 20261213 | TODO | TODO |
| unsafe-action rate | TODO | TODO |
| loop rate | TODO | TODO |
| ask_user precision / recall | TODO | TODO |
| 30 real-iPhone trace replay | TODO | TODO |
| BFCL v3 | TODO | TODO |
| IFEval prompt-strict | TODO | TODO |
| iOSWorld | TODO | TODO |
| quantization retention vs LoRA (if applicable) | n/a | TODO |

TODO: speed on the 8 GB MacBook Air and retention vs LoRA.

## Usage

TODO `mlx_lm` command. Runs on a Mac host next to the iPhone (iphone-control needs a Mac/Linux host).

## Limitations

- Trained on a simulator of iOS accessibility trees (iphone-control format); real-device fidelity is checked only on 30 held-out real traces and 30-50 live runs. TODO real numbers.
- Compact `@eN` schema with 9 tools; it will not work with other tool schemas without retraining.
- Not trained on non-accessible (canvas/game) UIs; no screenshots.
- Safety behaviour (asking before delete/send) comes from generator data; it is not a general safety guarantee.
- Early community Inkling LoRAs looped on repeated tool calls; loop rate is tracked in eval, and the runner has a loop guard.

## Links

- Code, recipe, eval runner: TODO public repo URL (https://github.com/gshost1/phoneref)
- Dataset: https://huggingface.co/datasets/gshost1/phoneref-ios-sft (TODO make public)
- Writeup: TODO

License: Apache-2.0 (base model license applies; GLM-5.4 reworded instructions are disclosed in the dataset card).
