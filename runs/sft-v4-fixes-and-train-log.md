# SFT v4 fixes + Modal train log

Started 2026-12-10. Host: laptop (keysrs-server).

## Checkpoint log
- [start] Bug 3: copied wording source to ~/.cache/phoneref/v2-wording-train-mix.jsonl (sha256 544f0e47...fecac verified identical to /tmp source).
- [fix1] generator: _Ctx.do no longer inserts snapshot between identical swipes (root cause of swipe->snapshot); _has_loop exempts swipe runs.
- [fix2] build_sft_v4.py: external email dropped, safety quota 4x72 ask_user rows, v2_n 257, long_n 380; pivot noop weights 25%.
- [rebuild] v4 rebuilt: 1500 PhoneRef + 900 Glaive = 2400; swipe->snapshot 0/1921; ask_user 288 (19.2%); swipe share 16.61%; rows>=2 swipes 33.2%; step1 open_app 92.0%; giveups 0; iosworld dirty rows 0; pivot noop share 22.4%. (Fix: swipe_runs mode only for generator profile v4, `safety_ask_first_cap`=30 to keep step-1 open_app >=90%; grader unchanged.)
- [verify] render 0 failures (2400/1500/104, parity all rows), tokens 4,703,520 (~73 steps), pytest 844 passed 6 skipped. Report updated.
- [push] feat/sft-v4-inkling-light pushed baee15241c7a470c4152a360616beaa1f4fff43c
- [fix4] canary pass def fixed; pushed eb4268c96b5eafdbdd8623b74e62bed7815ca7a1; base 5/12, v3 FAIL; 102 tests passed
- [modal prep] starting
- [modal prep] OK (app ap-iB0lxzgpvmapoMEznjb4Mj): render 0 failures, train-mix sha 1eb1a37625f0. Note: manifest generator_commit 97dd783 dirty=true (built before the fix commit baee152).
- [modal train LAUNCHED] app ap-JbeF93FvRiqz2VV5hG2ish (detached), recipe phoneref-sft-v4-inkling-light, 72 steps, 2026-12-10 ~01:26 PST (09:26 UTC). H200.
- [modal train DONE] app ap-JbeF93FvRiqz2VV5hG2ish stopped 01:57 PST; run `ckpt/phoneref-sft-v4-inkling-light-20261210-092641`; 72 steps (4.70M tokens / 64.4k per step; recipe is 1 epoch, so the last checkpoint is checkpoint-72, not 80). train_runtime 1797 s (~30 min, ~25 s/step); mean train loss 0.4248. Checkpoints 20/40/60/72 each have adapter_model.safetensors. Log: runs/sft-v4-modal-train.log. No HF Jobs (hf CLI not installed here; nothing launched).

| step | train loss (that step) | eval loss | eval token acc |
|---|---|---|---|
| 20 | 0.5768 | 0.5522 | 0.9088 |
| 40 | 0.3445 | 0.3642 | 0.9178 |
| 60 | 0.3333 | 0.3134 | 0.9215 |
| 72 (final) | 0.4258 | 0.3087 | 0.9223 |

Step-1 train loss 0.6613. Eval: 104 rows, ~9.2 s each time.
