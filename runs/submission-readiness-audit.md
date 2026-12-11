# Submission readiness audit (2026-12-10)

Branch: chore/submission-audit-and-hf-inventory (from origin/main b2a0838)

## Plan
1. HF inventory: Sberm (local auth), gshost1 (Modal CPU script w/ hf-token secret), Modal volume phoneref-runs.
2. Clean-room verification of scripts/eval_all.sh (pytest, bash invocation, fake mode, fresh venv).
3. Secrets/PII audit: working tree + all history (origin/main, feat/qwen35-v3-eval, feat/sft-v4-1-inkling).

## Status
- [ ] Section 1 HF inventory
- [ ] Section 2 eval_all.sh
- [ ] Section 3 secrets audit
