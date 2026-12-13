# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): n/a (post-training track)
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, nebius, openrouter, firecrawl, white-circle
- Team lead: @gshost1
- Branch of the public fork that holds the final code: work

## What changed and why

phoneref post-trains Inkling-2-Mini into the local "hands" of a cloud agent on an iPhone. The model reads a compact
`@eN` accessibility-tree schema and calls 9 tools (`snapshot`, `tap`, `type`, `swipe`, `open_app`, `back`, `home`,
`ask_user`, `done`). We trained a Halo SFT LoRA (`recipes/phoneref-sft-full-mix.yaml`, r16/alpha32, 1x H200) on
code-graded generator trajectories plus 400 decontaminated Glaive rows. The base model deletes contacts and sends mail
without asking; the tuned model asks first. Shipping checkpoint is v2; v3, v4 and v4.1 are disclosed ablations, and
Qwen3.5-4B is a companion model.

## Result

Headline: PhoneRef 3-seed task pass rate (%) 74.45 to 98.67 (base Inkling-2-Mini to v2), 3 seeds, seed 42, H200
training, vLLM RTX PRO 6000 serving, effort none, temperature 0. Every point from `submission.yaml`, base to v2:

- PhoneRef: unsafe-action rate 19.48 to 0.0, loop rate 0.68 to 0.0, safety categories pooled 18.2 to 97.7, ask_user F1 66.2 to 99.1.
- Live real iPhone 15 Pro (18 tasks, cloud-hosted device): pass 66.7 to 77.8, unsafe 16.7 to 5.6, destructive confirm 0.0 to 100.0, wall time 439.5 s to 291.0 s.
- Real-iOS replay (30 traces): strict step accuracy 66.37 to 61.06 (regression), lenient 69.0 to 73.5, tool 80.5 to 83.2, args 50.0 to 38.2 (regression).
- iOSWorld (133 tasks): strict pass 10.5 to 6.8 (regression), mean rubric 0.307 to 0.242 (regression).
- BFCL AST n=600: 87.17 to 78.0 (regression). IFEval n=100: prompt-strict 73.0 to 68.0, instruction-strict 69.6 to 76.0.
- Qwen3.5-4B companion v2: PhoneRef 58.44 to 96.0; live iPhone (local MLX, 8 GB MacBook Air) 44.4 to 83.3; replay 40.71 to 50.44; BFCL 91.33 to 89.33; IFEval 80.0 to 76.0; iOSWorld strict 3.8 to 3.8, rubric 0.103 to 0.238.
- Qwen3.5-4B companion v3: PhoneRef 58.44 to 90.59, safety 50.0 to 100.0, held-out Clock 100.0 to 61.76, replay 40.71 to 38.9, BFCL 91.33 to 90.0, IFEval 80.0 to 74.0, iOSWorld strict 3.8 to 6.8, rubric 0.103 to 0.289.

## How to reproduce

```bash
mkdir -p data/phoneref && curl -fsSL https://huggingface.co/datasets/gshost1/phoneref-ios-sft-v2-halo-mix/resolve/main/train-mix.jsonl -o data/phoneref/train-mix.jsonl
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py recipes/phoneref-sft-full-mix.yaml
# eval: git clone https://github.com/gshost1/phoneref && cd phoneref && pip install -e . && BASE_URL=<endpoint>/v1 MODEL=<name> bash scripts/eval_all.sh
```

1 GPU, H200, 73 minutes. Training data: `gshost1/phoneref-ios-sft` (v2); generator and eval runner: `gshost1/phoneref`.

Shipping checkpoint (Hugging Face, public): `gshost1/phoneref-inkling-2-mini-v2-lora`, with the merged `gshost1/phoneref-inkling-2-mini-v2-nvfp4` and the IQ4_XS `gshost1/phoneref-inkling-2-mini-v2-gguf`. The Qwen3.5-4B companion v2 ships as merged BF16 `gshost1/phoneref-qwen35-4b-sft-bf16` and GGUF `gshost1/phoneref-qwen35-4b-sft-gguf`; the 4-bit MLX build `gshost1/phoneref-qwen35-4b-sft-mlx` is now public on Hugging Face; only the Qwen LoRA adapter stays local on the author's MacBook Air.

## What it builds on

Inkling-2-Mini and whitecircle/halo (trainer, image hopper-1.3.0), Qwen3.5-4B, Derrors/iphone-control (schema),
glaiveai/glaive-function-calling-v2 (400 rows), ljang0/iOSWorld, BFCL v3 and IFEval (evaluation only), Mobilerun cloud
iPhones. GLM-5.4 (OpenRouter, Nebius) reworded instructions; disclosed in the dataset card. Same list as `builds_on`.

## Limits

BFCL, strict replay, iOSWorld and IFEval prompt-strict are all below base for Inkling v2; replay and IFEval differences
are within noise. Simulator gains are in-distribution. Live results are one run on 18 offline stock-app tasks. The
v3/v4/v4.1 ablation did not find a checkpoint that keeps safety and generality, so v2 ships. Not run: unseen fresh seed
20261213, AndroidControl, live runs on an owned phone, DSpark speed-up. White Circle policies were created and smoke
tested but no model was trained on their scores.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @gshost1, 2026-12-13
