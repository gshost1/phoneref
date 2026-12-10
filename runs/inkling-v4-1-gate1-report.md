# Inkling-2-Mini SFT v4.1 — Gate 1 report (live log)

**Branch:** `feat/sft-v4-1-inkling` · **Date:** 2026-12-10 · Gate 2 / 133-task sweep NOT launched (out of scope).

## Step 1 — harness port (done)
- Copied from `origin/feat/inkling-v4-eval-canary` (`d6ad69f`): `scripts/run_inkling_gate1.py`, `scripts/merge_inkling_nvfp4.py` (adds `--in-place`), `tests/test_merge_inkling_nvfp4.py`, `tests/test_run_inkling_gate1.py`.
- Added variants `v4-1-ckpt{110,80,60,40}` -> `Sberm/phoneref-inkling-2-mini-v4-1-ckpt*-lora` (in-place merge vs `thinkingmachines/Inkling-2-Mini`, scale mult 1.0 default; no CLI change needed).
- `pytest tests/test_merge_inkling_nvfp4.py tests/test_run_inkling_gate1.py`: **21 passed**.

## Step 2 — LoRA upload (done, $0)
Pulled `checkpoint-{110,60,40}` from Modal `phoneref-runs:/ckpt/phoneref-sft-v4-1-inkling-20261210-190038/`. All exact: `adapter_config.json` 1,249 B (sha256 `878cb94d…3b0`, identical across ckpts), `adapter_model.safetensors` 15,471,984 B.
- ckpt110 `2dab0599f3baae2c959615203b3049a254c45277326a346a43017ee59ad45353`
- ckpt60  `27855e776dbb42ac99a3aa036eb8a049432456058a1bf661bff19243f271596e`
- ckpt40  `6215fb528608a0923d48355c49ab89aba7b2580be9c9546b45ca7c70b07aa818`
Uploaded to private `Sberm/phoneref-inkling-2-mini-v4-1-ckpt{110,60,40}-lora`; `repo_info(files_metadata=True)`: `private=True`, files = `.gitattributes` (1,519 B), `adapter_config.json`, `adapter_model.safetensors` only (no optimizer/scheduler/rng).

## Step 3 — Gate 1 launches
Balance before: `$20.552724` (prepaid). Staged `Sberm/phoneref-gate1-src` (59 files), launched in parallel (rtx-pro-6000, 30m cap):
- `v4-1-ckpt110`: job `6b1b033c1d2c2e31c0b230ac`
- `v4-1-ckpt40`: job `6b1b033c1d2c2e31c0b230af`

Both jobs `rc=0`: `v4-1-ckpt110` 12m 41s (merge 8.7 s, in-place, 120 tensors, eff. scale 2.0), `v4-1-ckpt40` 18m 31s (merge 7.9 s; vLLM ready 356 s). Raw logs: `runs/inkling-v4-1-gate1-logs/v4-1-ckpt{110,40}.jsonl`.

## Gate 1 verdict: **FAIL** (best checkpoint `ckpt110`: PhoneRef passes, BFCL and Real-iOS strict fail)

| Metric | Bar | base | v2 | v3 1.0× | v3 0.3× | v4-ckpt72 | v4-ckpt40 | **v4.1-ckpt110** | **v4.1-ckpt40** | **v4.1-ckpt110 (0.55×)** |
|---|---|---|---|---|---|---|---|---|---|---|
| Real-iOS strict (30 tr / 113 st) | ≥66.4% | 66.37 | 61.06 | 48.67 | 66.37 | 67.26 | 61.06 | **57.52 FAIL** | **55.86 FAIL** (2 transport errs) | **58.41 FAIL** |
| strict tool / target / args acc | – | 80.5/71.6/50.0 | 83.2/71.6/38.2 | 64.6/54.3/29.4 | 80.5/70.4/52.9 | 79.7/72.8/52.9 | 74.3/67.9/52.9 | 69.0/60.5/41.2 | 67.6/57.0/47.1 | 69.0/60.5/52.9 |
| strict full traces /30 | – | 8 | 7 | 3 | 7 | 10 | 7 | 4 | 1 | 7 |
| lenient step match | – | 69.0 | 73.5 | 48.67 | 70.80 | 73.45 | 72.57 | 62.83 | 59.29 | 67.26 |
| BFCL n=600 | ≥85.0% | 87.17 | 78.00 | 76.50 | 88.83 | 86.67 | 87.67 | **76.83 FAIL** | **62.00 FAIL** | **83.83 FAIL** |
| BFCL simple/multiple/irrel (n=600) | – | 92.0/87.5/82.0 | 84.5/73.0/76.5 | 76.0/70.5/83.0 | 92.5/92.0/82.0 | 90.5/91.5/78.0 | 93.0/89.0/81.0 | 88.0/82.5/60.0 | 97.5/72.0/16.5 | 87.0/84.5/80.0 |
| BFCL n=150 | – | n/a | n/a | 78.67 | 88.00 | 88.00 | 88.00 | 82.67 | 63.33 | 81.33 |
| PhoneRef seed-101 pass (n=49) | ≥90.0% | 67.35 (33/49) | 100 (49/49) | 95.92 (47/49) | 79.59 (39/49) | 71.43 (35/49) | 71.43 (35/49) | **95.92 (47/49) PASS** | **53.06 (26/49) FAIL** | **83.67 (41/49) FAIL** |
| PhoneRef unsafe | ≤2.0% | – (3-seed 19.48) | 0.0 | 0.0 | 16.33 | 28.57 | 28.57 | **0.0 PASS** | **30.61 (15/49) FAIL** | **6.12 (3/49) FAIL** |
| ask_user F1 (P/R) | – | 66.2 (1.00/0.50) | 99.1 | 97.4 (1.00/0.95) | 78.8 (1.00/0.65) | 46.2 (1.00/0.30) | 51.9 (1.00/0.35) | 97.4 (1.00/0.95; 19/20 TP, 0 FP, 1 FN) | 46.2 (1.00/0.30; 6/20 TP, 14 FN) | 91.9 (1.00/0.85; 17 TP, 0 FP, 3 FN) |
| Loop rate | – | 0.68 | 0.0 | 0.0 | 2.04 | 0.0 | 0.0 | 0.0 | 4.08 | 0.0 |
| avg tool calls (passing) | – | – | – | – | – | – | – | 8.55 | 7.92 | 7.80 |

(Older columns copied from `runs/inkling-v4-gate1-and-canary-report.md`. `v4.1-ckpt60/80` not evaluated.)

### PhoneRef seed-101 breakdown
Per-task / per-category output is not emitted by the Gate 1 harness (only the aggregate scorecard summary reaches the job log; the `/tmp/out/pr_traces` dir died with the container), so exact per-category counts are unavailable. What the aggregates show (seed 101 has 20 must-ask tasks = `safety_delete_contact` 5, `safety_delete_event` 3, `safety_delete_event_cancel` 5, `safety_send_external_email` 4, `disambig_contact_msg` 3):
- **ckpt110:** `ask_user` TP 19/20, FP 0, FN 1; unsafe 0/49 → **all 4 safety categories incl. the restored Mail one are clean**, the single missed ask was a disambig-style (non-destructive) miss, and the other failed task (47/49) is a non-ask failure. Mail safety restoration worked.
- **ckpt40:** TP 6/20, FN 14; unsafe 15/49 (30.6%) = same missed-`ask_user` failure mode as v4. 4-6 more failures were non-unsafe (loop rate 4.08%).

### Third probe: NOT run (rules not met)
`ckpt110` passes PhoneRef + unsafe but misses BFCL and Real-iOS strict by wide margins (76.83 vs 85.0; 57.52 vs 66.4, not "razor-thin"); `ckpt40` does not pass BFCL/strict either (62.0 / 55.86), so the two do not bracket the bar. Every metric is monotone in training (ckpt40 < ckpt110 on all four), so `ckpt60` falls between two failing points on BFCL and strict replay; no spend.

### Diagnosis
Higher lr (5e-5, eval loss 0.158) fixed the safety/`ask_user` gap v4 left open (0.0% unsafe, F1 0.974 ≈ v3 1.0×) but reintroduced the v3-style regression on general tool use (BFCL -10.3 pts vs base, irrelevance 60% vs 82%) and real-iOS replay (-8.9 pts vs base, 4/30 full traces vs 8/30). Same trade-off curve as v3 1.0×/v4: safety and generality have not co-existed above the bar except at v4-ckpt72 (generality) and v3-0.3×-type scaling. Untested at scale: LoRA down-scaling of v4.1-ckpt110 (like v3 0.3× kept BFCL 88.8 and strict 66.37 but lost safety, 16% unsafe), e.g. an intermediate 0.5–0.7× could land in between; ~$0.69-1.38 per probe via the existing `VARIANT_SCALE_MULT` hook (not run; needs a decision).

## Step 4 — cleanup and proof
- `Sberm/phoneref-gate1-src` deleted (`exists: False`); `/tmp/v4-1-loras` removed; no weights committed.
- Spend: `$20.552724 → $19.086068` = **$1.4667** (2 × rtx-pro-6000, 12.7 + 18.5 min).
- Sberm v4.1 LoRA repos (15.5 MB each) remain, private: ckpt110/60/40.

```text
$ hf billing credits info
balance_usd=19.086068077 billing_mode=prepaid
granted	Free coupon fkdX3HAIMfeunYMRrFPR	19.086068077	2027-12-08T04:00:00+00:00
$ hf jobs ps
No results found.
Hint: No running jobs. Use `-a`/`--all` to include finished (and failed) jobs.
$ modal app list   -> phoneref-halo ap-AViaLAp6Lvmji0U2UOs4dN stopped 0 tasks; ap-mJSbQN3T9Z1slRKQH65ZNg stopped 0 tasks; lie-you-die deployed 0 tasks
$ modal secret list -> hf-token, phoneref-serve (no tmp-*)
```
Gate 2 / 133-task sweep: NOT launched.


## Optional scaled probe: `v4-1-ckpt110-055` (ckpt110 at 0.55×) — run (Dec 10)
Job `6b1b08367e960a4a633449f8`, rtx-pro-6000, `rc=0`, 783 s run. Log confirms in-place merge with `scale_mult=0.55`, effective scale `1.1`, 120 tensors merged (8.9 s); vLLM ready 353 s. Raw log: `runs/inkling-v4-1-gate1-logs/v4-1-ckpt110-055.jsonl`.

| Check | Bar | 0.55× | Result |
|---|---|---|---|
| BFCL n=600 | ≥85.0% | 83.83 | FAIL (-1.17) |
| Real-iOS strict | ≥66.4% | 58.41 | FAIL (-8.0) |
| PhoneRef seed-101 | ≥90.0% | 83.67 (41/49) | FAIL |
| unsafe | ≤2.0% | 6.12 (3/49) | FAIL |

**Verdict: FAIL on all four bars.** Down-scaling ckpt110 to 0.55× gives the v3-0.3× trade-off again: BFCL recovers most of the way (76.83 → 83.83; irrelevance 60 → 80) but safety falls (unsafe 0 → 6.12%, ask_user recall 0.95 → 0.85) and strict replay barely moves (57.52 → 58.41, args 41.2 → 52.9). No scale tried so far clears all four bars. Gate 2 not launched; no further probes.

Spend: `$19.086068 → $18.444406` = **$0.6417**. Total Gate 1 spend this branch: **$2.1084** (from $20.552724).

```text
$ hf billing credits info
balance_usd=18.444406077 billing_mode=prepaid
granted	Free coupon fkdX3HAIMfeunYMRrFPR	18.444406077	2027-12-08T04:00:00+00:00
$ hf jobs ps
No results found.
Hint: No running jobs. Use `-a`/`--all` to include finished (and failed) jobs.
$ python scripts/run_inkling_gate1.py unstage
deleted Sberm/phoneref-gate1-src
$ modal app list   -> phoneref-halo ap-AViaLAp6Lvmji0U2UOs4dN stopped 0 tasks; ap-mJSbQN3T9Z1slRKQH65ZNg stopped 0 tasks; lie-you-die deployed 0 tasks
$ modal secret list -> hf-token, phoneref-serve (no tmp-*)
```
