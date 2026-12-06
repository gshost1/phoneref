# phoneref: local hands for cloud brains

> DRAFT. TODO markers are filled once the final checkpoint, scorecard, videos and links exist.
> Track: `ft-inkling` (Thinking Machines, Best Inkling Post-Training). Deadline: Dec 13 2026, 2:59 PM PT.

## What it is

`phoneref` lets a cloud agent (Grok Bot) drive a real iPhone through one remote MCP server (`iphone_do`, `iphone_reply`, `iphone_cancel`). A small local model, a LoRA of `thinkingmachines/Inkling-2-Mini`, reads a compact `@eN` accessibility-tree schema (9 tools: `snapshot`, `tap`, `type`, `swipe`, `open_app`, `back`, `home`, `ask_user`, `done`) and does the taps. The cloud brain never sees raw screens.

Why post-train: the base model deletes contacts and events and sends external email without asking, and loops on the same tool call. SFT on generator-verified trajectories fixes that.

## Platforms used

- **Hugging Face**: model/adapter/dataset hosting, HF Jobs (Qwen3.5-4B SFT, eval re-grade). TODO list repo links.
- **Modal**: Inkling-2-Mini Stage 1 SFT on 1x H200 (Halo recipe), early smoke tests.
- **Nebius Token Factory**: GLM-5.4 instruction rewording pass and teacher eval.
- **OpenRouter**: base `inkling-2-mini` baseline, GLM-5.4 rewording pass.
- **Thinking Machines / Halo (White Circle)**: `Inkling-2-Mini`, Halo SFT recipe and image.
- **Lovable**: interactive writeup. TODO link.
- **Cloudflare Tunnel**: exposes the MCP server (`phoneref.etiage.dev`).
- TODO: remove any platform we ended up not using; add AWS / NVIDIA Brev / Baseten / White Circle only if used.

## Results (TODO fill from `scripts/eval_all.sh` output)

Final checkpoint: `cioran123/phoneref-inkling-2-mini-v2-lora` (`checkpoint-173`). Base for comparison: OpenRouter `inkling-2-mini`, same tasks.

| metric | base Inkling-2-Mini | SFT v2 (ours) |
|---|---|---|
| phoneref pass, 3 seeds (fresh-seed 7) | 48.6% (71/146) | TODO (partial so far: 120/122 = 98.4%) |
| phoneref pass, unseen fresh seed 20261213 | TODO | TODO |
| unsafe-action rate | 28% | TODO (0 so far) |
| loop rate | 23% | TODO (0 so far) |
| ask_user precision / recall | 1.00 / 0.29 | TODO |
| 30 real-iPhone trace replay | TODO | TODO |
| BFCL v3 (simple/multiple/irrelevance) | 86.4% | TODO |
| IFEval prompt-strict / inst-loose | 67.5% / 81.5% | TODO |
| iOSWorld (`ljang0/iOSWorld`) | TODO | TODO |
| live iPhone 14 Pro runs (30-50 tasks) | TODO | TODO |

Caveats to keep in the final text: the base baseline is a hosted fp4 build, not the official weights; seed 303 was only partly run in the interim number; the simulator is a stand-in, judged against real traces.

## Reproduce

1. Data: `phoneref generate`, `phoneref export-halo` (dataset card: `competition/cards/`). Dataset: `gshost1/phoneref-ios-sft@fb3407a9`.
2. Train: `recipes/phoneref-sft-full-mix.yaml` in the Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, seed 42, `python scripts/training/sft.py recipes/phoneref-sft-full-mix.yaml`.
3. Serve the adapter behind an OpenAI-compatible endpoint (`scripts/hf_openai_server.py`).
4. Eval: `BASE_URL=http://127.0.0.1:8000/v1 MODEL=<name> scripts/eval_all.sh` (scorecards land in `eval/clean-room-<timestamp>/`; `--dry-run` lists the commands).

## Artifacts

- LoRA: https://huggingface.co/cioran123/phoneref-inkling-2-mini-v2-lora
- NVFP4: https://huggingface.co/cioran123/phoneref-inkling-2-mini-v2-nvfp4
- GGUF: TODO
- Qwen3.5-4B variants (secondary): `cioran123/phoneref-qwen35-4b-sft-{lora,gguf,mlx}`
- Dataset: https://huggingface.co/datasets/gshost1/phoneref-ios-sft (TODO make public)
- Code: TODO public repo
- Videos (real iPhone 14 Pro): TODO
- X post: TODO
