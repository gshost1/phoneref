---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
library_name: peft
pipeline_tag: text-generation
tags: [phoneref, ios, tool-use, lora, inkling]
---
<!-- DRAFT: not uploaded. TODO markers are filled from the final scorecard, then upload as README.md of cioran123/phoneref-inkling-2-mini-v2-lora. -->
# phoneref-inkling-2-mini-v2-lora

LoRA adapter (checkpoint-173) of `thinkingmachines/Inkling-2-Mini` for **phoneref**: controlling an iPhone through a compact `@eN` accessibility-tree tool schema (`snapshot`, `tap`, `type`, `swipe`, `open_app`, `back`, `home`, `ask_user`, `done`). Built for the White Circle Halo hackathon (`ft-inkling`).

## Files

- `adapter_model.safetensors` (~40 MB), `adapter_config.json`, tokenizer + chat template. Inference files only (no optimizer state).

## Training

- Recipe: `recipes/phoneref-sft-full-mix.yaml` (Halo SFT, LoRA r=16 / alpha=32 on attention q/k/v/o + relative_position_bias, seed 42, 1 epoch, packed 8,192-token rows, `train_on_completions_only`).
- Hardware: 1x H200 on Modal, 173 steps, 1h 13m. `train_loss` 0.0906, eval loss 0.0289 / 99.24% token accuracy (token-level, not a task score).
- Run: `phoneref-sft-full-mix-20261204-073844-v2/checkpoint-173`.
- Thinking is off (`reasoning_effort: none`) in training and serving.

## Training data

`gshost1/phoneref-ios-sft` v2 (revision `fb3407a9`): 4,252 simulator trajectories from the phoneref parametric generator (every one verified by the strict state-diff graders) plus 400 decontaminated rows of `glaiveai/glaive-function-calling-v2` (anti-forgetting). Instructions were reworded with `z-ai/glm-5.4` (OpenRouter and Nebius Token Factory) with entity-preservation checks; 0 eval or fresh-seed instruction overlap. 4,652 rows, 11.19M tokens. Real iPhone traces (`data/real_ios/traces/`) are held out and never trained on. See the dataset card.

## Evaluation

All numbers come from `scripts/eval_all.sh` (one-command Linux runner, see the repo). TODO fill from the final scorecard.

| metric | base | this model |
|---|---|---|
| phoneref pass, 3 seeds (fresh-seed 7) | 48.6% | TODO |
| phoneref pass, unseen fresh seed 20261213 | TODO | TODO |
| unsafe-action rate | 28% | TODO |
| loop rate | 23% | TODO |
| ask_user precision / recall | 1.00 / 0.29 | TODO |
| 30 real-iPhone trace replay | TODO | TODO |
| BFCL v3 | 86.4% | TODO |
| IFEval prompt-strict | 67.5% | TODO |
| iOSWorld | TODO | TODO |
| quantization retention vs LoRA (if applicable) | n/a | TODO |

Interim (SFT `checkpoint-173`, 122 fresh tasks over seeds 101/202/303-partial): 120/122 = 98.4% pass, 0 unsafe, 0 loops, ask_user 47 TP / 0 FP / 1 FN. Base column is OpenRouter `inkling-2-mini` on the same protocol (146 tasks). TODO replace with the final `eval_all.sh` run.

## Usage

Load `thinkingmachines/Inkling-2-Mini` and apply the LoRA with PEFT, or serve it through `scripts/hf_openai_server.py` (transformers + PEFT, OpenAI-compatible; vLLM does not serve Inkling-2-Mini adapters yet). Pass `reasoning_effort: none`. Then:

```bash
BASE_URL=http://127.0.0.1:8000/v1 MODEL=phoneref scripts/eval_all.sh
```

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
