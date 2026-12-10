# SFT v4.1 Modal train log (Inkling-2-Mini)

- Start 2026-12-10. Pre-checks: manifest-v4.json present, train-mix.jsonl sha256 prefix cf321bd2f4da OK, `modal app list` 0 running tasks.
- Next: Modal `prep` (CPU), then detached `train` (recipe phoneref-sft-v4-1-inkling).

## Prep (done)
- App ap-mJSbQN3T9Z1slRKQH65ZNg; cache `/runs/data/v4-25fb9bc1204faacc/halo`; render checks: 0 failures (train-mix 2400/2400, eval 117/117, 0 over max_length 8192).

## Train launched
- Detached app ap-AViaLAp6Lvmji0U2UOs4dN (1x H200), recipe phoneref-sft-v4-1-inkling.
