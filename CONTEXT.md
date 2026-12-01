# White Circle Halo Hackathon — Project Context

**Created:** 2026-12-01 (3:20 PM PT)  
**Deadline:** Dec 10, 2026, 2:59 PM PT / 11:59 PM CET  
**Workspace:** Mirrored locally on `keysrs` (`/home/george/Projects/halo-hackathon`) and `MacBook Air` (`/Users/Shost2/Projects/halo-hackathon`). No GitHub repo yet.

## Goal & Direction
- **Competition:** White Circle Halo competition (accepted).
- **Track:** Post-training track — post-train a model with Halo so it is measurably better at something useful (prefer post-training over making Halo faster).
- **Idea / Focus:** Phone-use agents, ideally via the **accessibility tree with no vision**.
- **Guide hint:** A small model for local use, e.g. trained to use fewer or lighter tool calls.
- **Hardware constraint:** Halo needs H100/B200-class GPUs (won't run on the 8GB M2 Mac). Current local/Colab workflow is tiny models.

## Models & Training Options
- Participant chooses task, data, and evals (SFT, DPO, GRPO, KTO, etc.).
- Models under 30B are recommended so credits last.
- **Inkling-2-Mini (26B, looped, multimodal):** Supported in Halo with a ready single-GPU LoRA example on one H200; also counts for the Inkling track.
- **Inkling-2-Small (594B):** Credit-burner.

## Phone-Use Research Notes
- Small open GUI models: AutoGLM-Phone 9B, MobileRL-9B, GUI-Owl-1.5-8B, UI-Venus-1.5-8B.
- Fine-tuning **Qwen3.5-9B** on ~3.3K graded trajectories took AndroidWorld from 36% to 64%.
- **PhoneBench-Hard** (178 multi-app tasks) is still around ~10% for every model, Inkling-2-Small included.
- **Inkling-2-Mini** runs on an iPhone 16 Pro at ~3 tok/s with a 1-bit quant, and nobody has used it for phone control yet.

## Submission Requirements (All Public by Cutoff)
1. Checkpoint or adapter on Hugging Face
2. Recipe: Halo config, seed, exact command
3. Full training dataset and the code that generated it
4. Eval: code, data, one-command runner, base vs post-trained numbers
5. Writeup on a HF Space or Lovable, plus an X post
6. Model and dataset cards
7. Final push to the public fork with `competition/submission.yaml` and `SUBMISSION.md`

### Evaluation & Judging
- Organizers rerun the eval over 3 seeds, test on fresh unseen items, check contamination and general-capability regressions, and retrain the top 5 per track.
- Judged on: **usefulness, reproducibility, data quality, and writeup**.

## Team & Credits (as of Dec 1, 2026, 3:20 PM PT)
- **Teams:** 1–4 people, each individually accepted. Credits are per person and can be pooled (e.g. Modal credits in one shared workspace — user's workspace is `gshost1`).
- **In:**
  - OpenRouter: $15
  - Firecrawl: 11,000 credits
  - Meta: 100
  - OpenAI: 100
- **Redeem soon:**
  - Mistral: $100 credits + 2 months Vibe (codes emailed, **redeem by Dec 3**)
- **Waiting on partner:**
  - Modal: $200 (codes emailed in batches)
  - Baseten: amount not stated (accounts under review)
  - Nebius: $100 (second batch Dec 2)
  - Hugging Face: automatic
- **Bugged / Open issues:**
  - White Circle: $500 (promo refuses accounts that already made a project; support post up in Discord)
  - Lovable: 100 credits (code is EUR-only; staff fixing)
- **Not open yet:**
  - NVIDIA Brev (opens Dec 3)
