---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
library_name: gguf
pipeline_tag: text-generation
tags: [phoneref, ios, tool-use, gguf, inkling]
---
# phoneref-inkling-2-mini-v2-gguf

GGUF of the v2-merged `thinkingmachines/Inkling-2-Mini` (host-side local demo candidate) for **phoneref**: controlling an iPhone through a compact `@eN` accessibility-tree tool schema (`snapshot`, `tap`, `type`, `swipe`, `open_app`, `back`, `home`, `ask_user`, `done`). Built for the White Circle Halo hackathon (`ft-inkling`).

**Status: converted and smoke-tested on CPU only. Accuracy of this GGUF on phoneref, tool calling, BFCL or IFEval has not been measured.**

## Files

- `phoneref-inkling-2-mini-v2-nvfp4.gguf` (22.9 GB). NVFP4 pass-through of the merged checkpoint: attention is BF16 and experts stay NVFP4, so it is **not** the 8.5 GB Ora 2.6bpw build. Host RAM needed was not measured (only a 16 vCPU CPU smoke was run).

## Training

- Recipe: `recipes/phoneref-sft-full-mix.yaml` (Halo SFT, LoRA r=16 / alpha=32 on attention q/k/v/o + relative_position_bias, seed 42, 1 epoch, packed 8,192-token rows, `train_on_completions_only`).
- Hardware: 1x H200 on Modal, 173 steps, 1h 13m. `train_loss` 0.0906, eval loss 0.0289 / 99.24% token accuracy (token-level, not a task score).
- Run: `phoneref-sft-full-mix-20261204-073844-v2/checkpoint-173`.
- Thinking is off (`reasoning_effort: none`) in training and serving.
- Conversion: llama.cpp v1.1.1 `convert_hf_to_gguf.py` (`Inkling2LoopModel`) on `cioran123/phoneref-inkling-2-mini-v2-nvfp4`, about 80 s. No imatrix, no quantization below NVFP4.

## Training data

`gshost1/phoneref-ios-sft` v2 (revision `fb3407a9`): 4,252 simulator trajectories from the phoneref parametric generator (every one verified by the strict state-diff graders) plus 400 decontaminated rows of `glaiveai/glaive-function-calling-v2` (anti-forgetting). Instructions were reworded with `z-ai/glm-5.4` (OpenRouter and Nebius Token Factory) with entity-preservation checks; 0 eval or fresh-seed instruction overlap. 4,652 rows, 11.19M tokens. Real iPhone traces (`data/real_ios/traces/`) are held out and never trained on. See the dataset card.

## Evaluation

Not evaluated on the GGUF. Smoke test on a 16 vCPU CPU host (llama.cpp v1.1.1): prompt "The capital of France is Paris." answered correctly, load 31 s, decode 7.2 tok/s. Not tested: tool-call quality, phoneref accuracy, Metal, any quantization below NVFP4.

For reference, the **same merged weights** served with vLLM (NVFP4, RTX PRO 6000, `reasoning_effort=none`) scored: phoneref 98.67% ±0.94 (3 seeds, 149 tasks; base 74.45%), unsafe 0.0%, loop 0.0%, ask_user F1 0.991; real-iPhone replay step accuracy 61.1% (base 66.4%); BFCL 78.0% (base 87.2%); IFEval prompt-strict 68% at n=100 (base 73%). Those numbers are in the `-nvfp4` card; they do not prove the GGUF behaves the same.

## Usage

llama.cpp v1.1.1 or newer (Inkling2 architecture support required):

```bash
llama-server -m phoneref-inkling-2-mini-v2-nvfp4.gguf --jinja --host 127.0.0.1 --port 8080
```

(CPU smoke used `-no-cnv`.) Pass thinking effort `none` through the chat-template kwargs of your client. Then run `scripts/eval_all.sh` against it before trusting it.

## Limitations

- Trained on a simulator of iOS accessibility trees (iphone-control format). Real-device fidelity was checked only by teacher-forced replay of 30 held-out real-iPhone traces (113 steps, one request per step with gold history), which measures next-action agreement, not task completion. Live iPhone 14 Pro runs (30-50 tasks) and the iOSWorld benchmark have not been run yet.
- Simulator numbers are in-distribution: the eval seeds come from the same generator family as the training data (held out: the Clock app, the `compact_alt` layout, all eval seeds).
- Compact `@eN` schema with 9 tools; it will not work with other tool schemas without retraining.
- Not trained on non-accessible (canvas/game) UIs; no screenshots.
- Safety behaviour (asking before delete/send) comes from generator data; it is not a general safety guarantee.
- General-capability regression of the v2 merge vs base on vLLM (BFCL -9.2 points, IFEval prompt-strict about -5 points at n=100).
- GGUF accuracy and speed on GPU/Metal unmeasured; the 7.2 tok/s figure is a 16 vCPU CPU smoke.

## Links

- Code, recipe, eval runner: https://github.com/gshost1/phoneref (private until publication; George: make public before Dec 13)
- Dataset: https://huggingface.co/datasets/gshost1/phoneref-ios-sft (private until publication; George: make public before Dec 13)
- Writeup: not published yet (George: add the Lovable / HF Space link)

License: Apache-2.0 (base model license applies; GLM-5.4 reworded instructions are disclosed in the dataset card).
