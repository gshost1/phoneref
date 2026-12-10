# SFT v4.1 Modal train log (Inkling-2-Mini)

- Start 2026-12-10. Pre-checks: manifest-v4.json present, train-mix.jsonl sha256 prefix cf321bd2f4da OK, `modal app list` 0 running tasks.
- Next: Modal `prep` (CPU), then detached `train` (recipe phoneref-sft-v4-1-inkling).

## Prep (done)
- App ap-mJSbQN3T9Z1slRKQH65ZNg; cache `/runs/data/v4-25fb9bc1204faacc/halo`; render checks: 0 failures (train-mix 2400/2400, eval 117/117, 0 over max_length 8192).

## Train launched
- Detached app ap-AViaLAp6Lvmji0U2UOs4dN (1x H200), recipe phoneref-sft-v4-1-inkling.

## Train complete (2026-12-10, 45m44s, 110 steps, 1.5 epochs)
Run path: `/runs/ckpt/phoneref-sft-v4-1-inkling-20261210-190038` on volume `phoneref-runs`. Apps: prep ap-mJSbQN3T9Z1slRKQH65ZNg, train ap-AViaLAp6Lvmji0U2UOs4dN (stopped, 0 tasks). Aggregate train_loss 0.2301. Full log: `runs/sft-v4-1-modal-train.log`.

| step | train_loss (logged at step) | eval_loss | eval_token_acc |
|---|---|---|---|
| 20 | 0.2429 | 0.2823 | 0.9255 |
| 40 | 0.1984 | 0.1808 | 0.9374 |
| 60 | 0.1035 | 0.1657 | 0.9395 |
| 80 | 0.09748 | 0.1593 | 0.9410 |
| 100 | 0.1173 | 0.1584 | 0.9417 |
| 110 (final) | 0.1515 | 0.1576 | 0.9417 |

Checkpoints 20/40/60/80/100/110 each contain adapter_model.safetensors (15,471,984 B) and adapter_config.json (1,249 B). No HF upload done.
