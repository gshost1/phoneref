# Submission readiness audit (2026-12-10)

Branch: chore/submission-audit-and-hf-inventory (from origin/main b2a0838)

## Plan
1. HF inventory: Sberm (local auth), gshost1 (Modal CPU script w/ hf-token secret), Modal volume phoneref-runs.
2. Clean-room verification of scripts/eval_all.sh (pytest, bash invocation, fake mode, fresh venv).
3. Secrets/PII audit: working tree + all history (origin/main, feat/qwen35-v3-eval, feat/sft-v4-1-inkling).

## Status
- [x] Section 1 HF inventory
- [x] Section 2 eval_all.sh
- [x] Section 3 secrets audit

---
## Section 1: HF + Modal inventory (done 2026-12-10, read-only)

Method: `Sberm` via local `huggingface_hub` (auth = Sberm, no orgs). `gshost1` (+ org `phoneref`) via a read-only Modal CPU function (cpu=1, 1 GiB, secret `hf-token` = whoami `gshost1`, orgs `[phoneref]`; token never printed). Modal volume via a second read-only CPU function. Afterwards `modal app list` shows only the pre-existing deployed app `lie-you-die` (0 tasks); no job running (`hf jobs ps` empty). All repos found are **private**. No training-state files (`optimizer*/scheduler*/rng*/scaler*`) in ANY HF repo (clean). Datasets: **Sberm has none**.

### Sberm (13 models, all private)
| repo | files | GB | README |
|---|---|---|---|
| phoneref-inkling-2-mini-v2-nvfp4 | 13 | 20.19 | yes |
| phoneref-inkling-2-mini-v2-gguf | 2 | 14.38 | **no** |
| phoneref-inkling-2-mini-v3-nvfp4 | 13 | 20.19 | yes |
| phoneref-inkling-2-mini-v3-scale03-nvfp4 | 13 | 20.19 | yes |
| phoneref-inkling-2-mini-v4-ckpt{40,60,72}-lora | 3 each | 0.015 | **no** |
| phoneref-inkling-2-mini-v4-1-ckpt{40,60,110}-lora | 3 each | 0.015 | **no** |
| phoneref-qwen35-4b-sft-bf16 | 10 | 8.43 | yes |
| phoneref-qwen35-4b-sft-gguf | 2 | 2.55 | **no** |
| phoneref-qwen35-4b-sft-v3-bf16 | 10 | 8.43 | yes |

### gshost1 (10 models + 4 datasets, all private) and org phoneref (1 model)
| repo | files | GB | README |
|---|---|---|---|
| phoneref-inkling-2-mini-v2-lora | 9 | 0.042 | yes |
| phoneref-inkling-2-mini-v2-nvfp4 | 13 | 20.19 | yes |
| phoneref-inkling-2-mini-v2-gguf | 3 (iq4_xs + imatrix) | 14.47 | **no** |
| phoneref-inkling-2-mini-v3-lora | 9 | 0.042 | yes |
| phoneref-inkling-2-mini-v3-nvfp4 | 13 | 20.19 | yes |
| phoneref-qwen35-4b-sft-bf16 | 10 | 8.43 | yes |
| phoneref-qwen35-4b-sft-gguf | 2 | 2.55 | **no** |
| phoneref-qwen35-4b-sft-v3-bf16 | 10 | 8.43 | yes |
| phoneref-qwen35-4b-sft-v3-lora | 7 | 0.063 | yes |
| tabref-agent-students (unrelated, tabref) | 67 | 9.34 | yes |
| ds phoneref-ios-sft (sha fb3407a9, v2) | 9 | 0.12 | yes |
| ds phoneref-ios-sft-v2-halo-mix | 16 | 0.16 | **no** |
| ds phoneref-ios-sft-v3-halo-mix | 16 | 0.17 | **no** |
| ds tabref-agent-sft (unrelated) | 5 | 0.14 | yes |
| phoneref/inkling-2-mini-phoneref-lora (org; = v2 LoRA, same adapter size 15471984 B) | 9 | 0.042 | yes |

### Modal volume `phoneref-runs` (138.0 GB total: models 134.9, data 1.6, ckpt 1.2)
- `/ckpt/phoneref-sft-full-mix-20261204-073844-v2/checkpoint-173`: Inkling v2 LoRA (adapter 15.47 MB) **+ optimizer.pt, rng_state.pth, scheduler.pt (do NOT upload those)**. Also ckpt 100/150. Other runs: smoke, v3-mix (150/200/235), v4-inkling-light (20/40/60/72), v4-1-inkling (20..110). All have optimizer/rng/scheduler.
- `/models`: inkling-v2-{nvfp4 (20.19 GB, 13 files), gguf (14.47 GB iq4_xs + imatrix)}, inkling-v3-nvfp4, inkling-v3-scale03-nvfp4, inkling-v4-ckpt{40,72}-nvfp4, qwen35-4b-sft-{bf16 8.43 GB, gguf 2.55 GB}, qwen35-v3-{bf16 8.43 GB, lora 62.5 MB}.
- **No `qwen35-4b-sft-lora` (v2) anywhere on the volume. No MLX build anywhere on the volume.** The v2 Qwen LoRA (`checkpoint-172`) and the MLX 4-bit (2.2 GB) exist only on the MacBook Air / locked `cioran123` (not reachable from here).
- No `/models/inkling-v2-lora`; it is just `ckpt/...v2/checkpoint-173` (adapter + tokenizer/templates only; strip training state).

### Shipping Asset Matrix (Y = present, N = MISSING)
| artifact | gshost1 | Sberm | on Modal | note |
|---|---|---|---|---|
| Inkling v2 lora | Y (+org phoneref copy) | **N** | Y (ckpt-173) | |
| Inkling v2 nvfp4 | Y | Y | Y | |
| Inkling v2 gguf | Y (README **N**) | Y (no imatrix, README **N**) | Y | |
| Qwen v2 lora (ckpt-172) | **N** | **N** | **N** | unrecoverable from Modal; Mac/cioran123 only. Merged bf16 present |
| Qwen v2 bf16 | Y | Y | Y | |
| Qwen v2 gguf | Y (README **N**) | Y (README **N**) | Y | |
| Qwen v2 mlx | **N** | **N** | **N** | Mac only. Re-creatable on Modal CPU from bf16 (needs mlx_lm Linux CPU, config model_type patch `qwen3_5`; ~10 min, ~$0.05) |
| Qwen v3 lora | Y | **N** | Y | |
| Qwen v3 bf16 | Y | Y | Y | |
| Inkling v3 lora | Y | **N** | ckpt v3-mix 235 | |
| Inkling v3 nvfp4 / scale03 | nvfp4 Y, **scale03 N** | both Y | Y | |
| Inkling v4 / v4-1 loras | **N** | Y (6 ckpts, no README) | Y | only if feat/sft-v4-1-inkling merged |
| Dataset phoneref-ios-sft (v2, fb3407a9) | Y | **N** | n/a | |
| Dataset v3-halo-mix | Y (README **N**) | **N** | /data has halo only | v2-halo-mix also README **N** |

### Gaps and upload estimates (Modal CPU -> HF, ~100-200 MB/s observed class; not performed)
- Missing in gshost1 and cheap: nothing structural except Qwen v2 lora and mlx (above). Optional: v3-scale03-nvfp4 20.19 GB (~4-6 min, ~$0.01), v4 loras 6 x 15 MB (seconds).
- Missing in Sberm (if Sberm must be the judged/accessible account): v2-lora, v3-lora, qwen-v3-lora (<0.1 GB each, seconds); datasets (0.12 + 0.16 + 0.17 GB, ~1 min). Total Modal CPU cost for all of this under ~$0.10; large weights already on both except where noted.
- README cards missing (create locally, upload tiny): gshost1 inkling-v2-gguf, qwen35-4b-sft-gguf, ios-sft-v2-halo-mix, ios-sft-v3-halo-mix; Sberm same two gguf + 6 v4 loras. Cards exist in `competition/cards/` for some; the new-account repo ids inside them still say `cioran123/` (SUBMISSION.md lines 14, 64 and cards reference dead `cioran123/` repos; owned by the parallel worker).
- Training-state hygiene: upload LoRA by explicit file allow-list (`adapter_*`, tokenizer, config, README, trainer_state.json). No state files are currently on HF.
- SUBMISSION.md lists `phoneref-qwen35-4b-sft-lora` and `-mlx` for judges: those two cannot be satisfied from Modal; drop them from the list or restore from Mac.

---
## Section 2: `scripts/eval_all.sh` clean-room verification (done)

Verdict: **works as shipped; no bug found, no code change made** (`scripts/eval_all.sh`, `tests/test_eval_all.py` untouched).
- `uvx --from pytest --with pyyaml --with-editable . pytest tests/test_eval_all.py -q` -> `7 passed`. (Without pyyaml the `SubmissionDraft` yaml test is skipped via `importorskip`, not failed.)
- No `cioran123` in `scripts/eval_all.sh` or `tests/test_eval_all.py` (grep rc=1). `phoneref` has `dependencies = []` (stdlib only).
- Exec bit: git mode is 100755, but with `chmod -x` it still runs via `bash scripts/eval_all.sh` (script resolves ROOT from `BASH_SOURCE`, sets PYTHONPATH itself).
- Real end-to-end, fresh empty venv (only pip, nothing installed) in a fresh `git clone` of this branch, `env -i` with only HOME/PATH/BASE_URL/MODEL/OPENAI_API_KEY/PY/OUT_DIR, against `scripts/hf_qwen35_eval.py fake-server` on 127.0.0.1 (no GPU, no network, no tokens), `SKIP=ifeval EVAL_COUNT=5 SEEDS=101,202 BENCH_LIMIT=3`: steps `bfcl phoneref_seeds phoneref_unseen regrade regrade_check real_ios` all ran, `failed: []`, rc=0, `regrade_check: re-grade matches the live run`, real-iOS replay read all 30 traces / 113 steps with 0 errors. (Pass rates ~0 are expected: the fake server always answers `done(ok)`.)
- **Caveat for Halo "no pip installs / no network" reruns:** the `ifeval` step shells out to `uv run --python 3.12 --with lm-eval[ifeval]==0.4.13` (downloads on first use, `phoneref/bench.py:38,304`). Everything else is stdlib-only. Use `SKIP=ifeval` offline, or pre-warm uv cache. This is documented in the script header; not a bug.
- **Dead `cioran123/` refs outside the files I own** (not changed; report for the owner): `scripts/serve_inkling_vllm.sh:37-39`, `scripts/mac_local_qwen.sh:23,25,38,40`, `scripts/hf_qwen35_export.py:8,25`, `scripts/hf_halo_sft.py:30`, `scripts/hf_vllm_inkling.py`, `SUBMISSION.md:14,64`, `competition/cards/phoneref-qwen35-4b-sft-mlx.md:15`, `recipes/phoneref-grpo-scaffold.yaml`, several tests. These are defaults for model download in the serve/mac scripts: a judge running them will hit a 404/403.
- Hygiene: `phoneref.egg-info/` is tracked in git (build rewrites `SOURCES.txt` on every editable install).

---
## Section 3: Secrets and PII audit (done)

Scope: every object reachable from `git rev-list --objects --remotes` (all 18 remote branches, 775 commits, 764 unique blobs; this includes `origin/main`, `origin/feat/qwen35-v3-eval`, `origin/feat/sft-v4-1-inkling`) plus the `origin/main` tree. `trufflehog` and `gitleaks` are **not installed**; used a custom Python regex scanner over every text blob (89 binary blobs scanned separately for token/key/path strings). Repo is currently PRIVATE (`gh repo view`: PRIVATE). No secret value is printed here.

### Verdict: **no BLOCKER secrets. No history scrub required for secrets.** Two non-blocking PII/hygiene items need a decision before going public.

**Secrets (all CLEAN):**
- Token patterns, zero hits across all history: `hf_`, `wcus-`, `sk-`, `sk-or-`, `ghp_/gho_/ghs_`, `github_pat_`, `AKIA/ASIA`, `AIza`, `xox*`, JWT `eyJ...`, private-key PEM headers, Modal `ak-`/`as-`, Cloudflare `TunnelSecret`/`AccountTag`/`--token`, mobilerun key assignments. Binary blobs (pyc/png) also 0 for `hf_`, `sk-`, AKIA, private-key headers.
- Sensitive filenames ever committed (dotenv files, PEM/key files, `mobilerun.key`, `credentials*`, `auth.json`, cookies, `id_rsa*`, tfstate, `.netrc/.npmrc/.pypirc`): **0** in any ref. (Tree has `scripts/new_serve_token.sh`, a generator that writes the token to `~/.config/phoneref/serve_token`, mode 600, never printed: fine.)
- Generic/Bearer assignment hits (9, all reviewed, all NON-BLOCKER test fixtures with obvious dummy values): `tests/test_brev_halo.py:618,622` (commit 4950e13), `tests/test_mobilerun_backend.py:21` (c9503ec, dummy `dr_sk_TEST...`, 37 chars), `tests/test_eval_mobilerun_live.py:416` (c9503ec, `Bearer supersecret...`), `tests/test_hf_iosworld_serve.py:143,171,172,176` (7446bc5, 77c32f5, 0901901; `Bearer hf-upstream...` fixture).
- Cloudflare: `phoneref.etiage.dev` hostname and `abc-def.trycloudflare.com` placeholder only (`scripts/mcp_tunnel.sh`, `runs/mcp/tunnel-cloudflared.log` = 2 fake lines). Public hostname is intentional (SUBMISSION.md). `TASKS.md:65` mentions a token in prose only (no value found).

**PII / personal data:**
- `data/real_ios/` (136 files): snapshots and traces use fictional identities (`Alex Rivera`, `Taylor Chen`, `Alex Morgan`), reserved fictional phone numbers `(555) 010-01xx`, `example.com` emails, Wi-Fi names `HomeWiFi-5G`, `Example-WiFi`, `NeighborWiFi-2G`, `CafeGuest`, `Apartment-5G`, `StudioWiFi`. No real numbers, real emails, Tailscale/LAN IPs (0 private-range IPv4 hits). All 305 email matches are `@example.com`-style (`alex@example.com`, `maya.lin@example.com`, ...); 21 phone-shaped hits are the 555-010x set, `1-800-222-1222` (Poison Control, IFEval prompt text) and `631-481-4867` (IFEval prompt dataset text in `eval/openrouter/*.json`). NON-BLOCKER.
- `/home/george` and `/Users/Shost2` paths (39 text hits): `AGENTS.md:5`, `CLAUDE.md:5`, `CONTEXT.md:6` (+ older CONTEXT versions), `runs/mobilerun-live-results-2026-12-07.md:96,134`, `runs/neon-v3-dataset-audit.md`, `runs/sft-v4-inkling-design-report.md:135`, `runs/team-comparison-*.md:69/73`, `scripts/score_inkling_canary.py:42`. Username/machine names only, no credentials: NON-BLOCKER (cosmetic; CLAUDE.md/AGENTS.md also describe the private machine layout).
- NON-BLOCKER, **decision needed**: 41 compiled `.pyc` files are tracked on `origin/main` (`scripts/__pycache__/`, `tests/__pycache__/`) plus `phoneref.egg-info/`, although `.gitignore` lists `__pycache__/`. 71 pyc blobs across history embed the absolute path `/home/george/...`. Fix: `git rm -r --cached scripts/__pycache__ tests/__pycache__ phoneref.egg-info` in a normal commit (history cleanup optional; paths are not sensitive).
- NON-BLOCKER, **decision needed (owner)**: commit metadata exposes a personal Gmail address: author `flash2do <georgeshostakovich@gmail.com>` on 14 commits (1 reachable from `origin/main`, `v3-eval` and `v4-1`: `2cf1fae`; the other 13 are only on other remote branches), plus a third-party contributor email (`Howard Chu <howardchu95@gmail.com>`, 2 commits, both on main, merged via GitHub) and a throwaway `r <r@x>` (6 commits). Other authors use `106793646+gshost1@users.noreply.github.com` (fine) and a `Cioran123` noreply. Removing needs a history rewrite (`git filter-repo --mailmap`), which I did not do (force-push needs your OK). If you accept the email being public, no action is needed.

### Recommendation before flipping public
1. No secret scrub needed. 2. Decide on author-email exposure (rewrite vs accept). 3. `git rm --cached` the pyc/egg-info files. 4. Dead `cioran123/` repo-id references (Section 2) and the missing Qwen v2 lora / MLX (Section 1) are submission-correctness issues, not security issues.
