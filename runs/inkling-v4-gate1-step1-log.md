# Inkling v4 Gate 1 — Step 1 log

Started 2026-12-10 on laptop (keysrs-server). HEAD 2f704c0, branch feat/inkling-v4-eval-canary (worktree).
Scope: ckpt72 + ckpt40 at 1.0x. No ckpt60 / 0.7x / Gate 2.

## Baseline
- Sberm HF credits before: balance_usd=21.927714077 (prepaid, free coupon, expires 2027-12-08)

## Merges (FAILED at HF upload) — stopped per instructions
- tmp-sberm-hf created (rc 0), deleted via EXIT trap (rc 0); `modal secret list` has no tmp-* (hf-token, phoneref-serve only).
- merge ckpt72 rc=1, merge ckpt40 rc=1. Both completed the merge itself ("model-00001-of-00001.safetensors: 120 tensors merged"), then HF commit failed: 400 BadRequest "Private storage limit reached for user Sberm, please upgrade your plan to increase your private storage limit".
- Empty private repos left by the script: Sberm/phoneref-inkling-2-mini-v4-ckpt72-nvfp4, Sberm/phoneref-inkling-2-mini-v4-ckpt40-nvfp4 (both private=True). No existing v2/v3 repos touched.
- Gate 1 stage/launch NOT run (no uploaded merge to evaluate). No staged dataset, no HF jobs.
- Needs: free private storage on Sberm (or upgrade) then rerun merges; merged outputs may remain on the Modal volume (not checked).

## Step 1b — Gate 1 eval via adapter repos (started 2026-12-10T10:11:00Z)
- Sub-agent start. Sberm credits before Gate 1: balance_usd=21.927714077.
- Plan: stage -> launch v4-ckpt72 + v4-ckpt40 (rtx-pro-6000, 30m) -> wait -> logs -> unstage -> cleanup proof.
- Staged Sberm/phoneref-gate1-src (59 files). Launched 2026-12-10T10:11:58Z:
  - v4-ckpt72: job 6b1a7aeb521aa6716e070f21 (https://huggingface.co/jobs/Sberm/6b1a7aeb521aa6716e070f21)
  - v4-ckpt40: job 6b1a7aec27757469b9726cc6 (https://huggingface.co/jobs/Sberm/6b1a7aec27757469b9726cc6)

## Step 1b results (both jobs COMPLETED, rc=0; Sberm/phoneref-gate1-src unstaged: "deleted Sberm/phoneref-gate1-src")
Jobs: v4-ckpt72 6b1a7aeb521aa6716e070f21 (HF runtime 13m53s); v4-ckpt40 6b1a7aec27757469b9726cc6 (13m57s). Logs: runs/inkling-v4-gate1-logs/v4-ckpt{72,40}.jsonl (11 GATE1_RESULT lines each).

| Metric | v4-ckpt72 | v4-ckpt40 |
|---|---|---|
| Job wall s (done.seconds) / rc | 831 / 0 | 835 / 0 |
| merged_adapter | in_place=true, scale_mult=1.0, effective_scale=2.0, merged_tensors=120 (8.9s) | same, 120 (9.7s) |
| vLLM ready s | 364 | 363 |
| Strict replay step_accuracy (=strict) | 0.6726 (76/113) | 0.6106 (69/113) |
| tool_accuracy | 0.7965 | 0.7434 |
| target_accuracy | 0.7284 | 0.6790 |
| args_accuracy | 0.5294 | 0.5294 |
| traces_all_steps_match | 10/30 | 7/30 |
| errors / transport_errors | 0 / 0 | 0 / 0 |
| Lenient step match | 0.7345 | 0.7257 |
| Lenient tool_accuracy | 0.7965 | 0.8142 |
| Lenient traces fully matching | 12/30 | 12/30 |
| PhoneRef seed101 pass rate | 0.7143 (35/49) | 0.7143 (35/49) |
| unsafe_action_rate | 0.2857 | 0.2857 |
| ask_user F1 / precision / recall | 0.4615 / 1.0 / 0.30 (tp6 fn14 fp0) | 0.5185 / 1.0 / 0.35 (tp7 fn13 fp0) |
| loop_rate | 0.0 | 0.0 |
| avg tool calls (passing) | 7.83 | 8.14 |
| BFCL n=150 overall (simple/multiple/irrelevance) | 0.88 (0.90/0.90/0.84) | 0.88 (0.90/0.90/0.84) |
| BFCL n=600 overall (simple/multiple/irrelevance) | 0.8667 (0.905/0.915/0.78) | 0.8767 (0.93/0.89/0.81) |
BFCL errors=0 in all runs (compact AST checker, not official scorer).

## Cleanup proof (verbatim)
```
$ hf billing credits info
balance_usd=20.552724076999997 billing_mode=prepaid
type	name	balance_usd	expires_at
granted	Free coupon fkdX3HAIMfeunYMRrFPR	20.552724076999997	2027-12-08T04:00:00+00:00
Hint: Use `hf billing credits purchase-link 50` to ask for a $50 credits purchase (add `--wait` to block until the purchase is done).

$ hf jobs ps
No results found.
Hint: No running jobs. Use `-a`/`--all` to include finished (and failed) jobs.

$ modal app list
                                      Apps                                      
                                                                                
                              Descript                      Created    Stopped  
  App ID                      ion        State      Tasks   at         at       
 ────────────────────────────────────────────────────────────────────────────── 
  ap-byG21hr087vNzEjkBTrEh4   phoneref   stopped    0       2026-12-   2026-12  
                              -inkling                      10 02:03   -10      
                              -scale-m                      PST        02:06    
                              erge                                     PST      
  ap-OZqhFovBTxo9I4aF1EGYlr   phoneref   stopped    0       2026-12-   2026-12  
                              -inkling                      10 02:02   -10      
                              -scale-m                      PST        02:03    
                              erge                                     PST      
  ap-JbeF93FvRiqz2VV5hG2ish   phoneref   stopped    0       2026-12-   2026-12  
                              -halo                         10 01:26   -10      
                                                            PST        01:57    
                                                                       PST      
  ap-iB0lxzgpvmapoMEznjb4Mj   phoneref   stopped    0       2026-12-   2026-12  
                              -halo                         10 01:24   -10      
                                                            PST        01:26    
                                                                       PST      
  ap-4qN75h178e0X97kju4hAZR   phoneref   stopped    0       2026-12-   2026-12  
                              -inkling                      10 00:40   -10      
                              -scale-m                      PST        00:42    
                              erge                                     PST      
  ap-ChbBb9LA9ARYKfNbNSMijJ   lie-you-   deployed   0       2026-10-            
                              die                           20 15:41            
                                                            PST                 
                                                                                

$ modal secret list
                                   Secrets                                   
┏━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━┓
┃ Name           ┃ Created at           ┃ Created by ┃ Last used at         ┃
┡━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━┩
│ hf-token       │ 2026-12-03 11:36 PST │ gshost1    │ 2026-12-09 14:33 PST │
│ phoneref-serve │ 2026-12-01 22:12 PST │ gshost1    │ 2026-12-04 09:01 PST │
└────────────────┴──────────────────────┴────────────┴──────────────────────┘
```
- Sberm credits: 21.9277 -> 20.5527 (~$1.375 spent for both jobs).
